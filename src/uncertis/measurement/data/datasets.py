"""Versioned measurement datasets with channel metadata and covariance sidecars.

A :class:`MeasurementDataset` keeps the raw values of several channels
together with what is needed to interpret them: for every
:class:`ChannelSpec` a registered unit, a scale type, the time scale and
epoch of its timestamps and the identifiers of the uncertainty sources it
depends on. Nothing is guessed: units, scales and clocks are declared, a
missing value is ``None`` (never zero), and a non-finite number is refused.
The JSON form carries a schema version and refuses a version it does not
know instead of migrating silently [EQ-MEAS-QC-007].

A :class:`CovarianceSidecar` stores the covariance of the channel values of
one record keyed by channel identifier, either as a dense matrix or as
``F F^T + diag(d)`` with a few factors; it is validated for symmetry and
positive semidefiniteness and can be restricted and reordered exactly
[EQ-MEAS-QC-009].

References:
    [REF-JCGM-100-2008], [REF-JCGM-200-2012], [REF-W3C-PROV-2013].
    Equations [EQ-MEAS-QC-007], [EQ-MEAS-QC-009].

"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any, BinaryIO

from uncertis._scimeta import equation as _equation
from uncertis.core import ScaleType, require_finite_real
from uncertis.core.timescales import TimeScale, TimeStamp, elapsed_seconds
from uncertis.core.units import unit as lookup_unit
from uncertis.measurement.data.limits import ResourceLimits, load_json_limited
from uncertis.measurement.data.quality import (
    CovarianceCheck,
    check_covariance,
    content_digest,
)

__all__ = [
    "DATASET_SCHEMA_VERSION",
    "ChannelSpec",
    "CovarianceSidecar",
    "MeasurementDataset",
]

DATASET_SCHEMA_VERSION = 1
"""Schema version written to and required from dataset JSON."""


@_equation("EQ-MEAS-QC-007")
def _nonempty(value: object, name: str) -> str:
    """Return a stripped non-empty string.

    Args:
        value: Candidate identifier.
        name: Field name for messages.

    Returns:
        The identifier.

    Raises:
        ValueError: If it is not text or is blank.

    References:
        [EQ-MEAS-QC-007]. No mathematical equation is evaluated.

    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


@dataclass(frozen=True)
class ChannelSpec:
    """Declared meaning of one channel.

    Attributes:
        channel_id: Unique identifier of the channel.
        unit: Registered unit symbol of the values.
        scale_type: Scale type of the values.
        time_scale: Time scale of the channel's timestamps, ``None`` if the
            channel has none.
        epoch: Epoch identifier of the timestamps; required with a time
            scale.
        source_ids: Identifiers of the uncertainty sources of the channel.
        description: Free text.

    References:
        [EQ-MEAS-QC-007]. No mathematical equation is evaluated.

    """

    channel_id: str
    unit: str
    scale_type: ScaleType
    time_scale: TimeScale | None = None
    epoch: str = ""
    source_ids: tuple[str, ...] = ()
    description: str = ""

    @_equation("EQ-MEAS-QC-007")
    def __post_init__(self) -> None:
        """Validate identifiers, unit, scale and clock declaration.

        References:
            [EQ-MEAS-QC-007]. No mathematical equation is evaluated.

        """
        _nonempty(self.channel_id, "channel_id")
        try:
            lookup_unit(self.unit)
        except KeyError as error:
            raise ValueError(error.args[0]) from None
        object.__setattr__(self, "scale_type", ScaleType(self.scale_type))
        if self.time_scale is not None:
            object.__setattr__(self, "time_scale", TimeScale(self.time_scale))
            _nonempty(self.epoch, "epoch")
        elif self.epoch:
            raise ValueError("an epoch needs a time scale")
        ids = tuple(self.source_ids)
        if any(not isinstance(s, str) or not s.strip() for s in ids):
            raise ValueError("source_ids must be non-empty strings")
        if len(set(ids)) != len(ids):
            raise ValueError("source_ids must not repeat")
        object.__setattr__(self, "source_ids", ids)

    @_equation("EQ-MEAS-QC-007")
    def as_dict(self) -> dict[str, Any]:
        """Return the channel as plain JSON data.

        References:
            [EQ-MEAS-QC-007]. No mathematical equation is evaluated.

        """
        return {
            "channel_id": self.channel_id,
            "unit": self.unit,
            "scale_type": self.scale_type.value,
            "time_scale": None if self.time_scale is None else self.time_scale.value,
            "epoch": self.epoch,
            "source_ids": list(self.source_ids),
            "description": self.description,
        }

    @classmethod
    @_equation("EQ-MEAS-QC-007")
    def from_dict(cls, data: Mapping[str, Any]) -> ChannelSpec:
        """Rebuild a channel from :meth:`as_dict` data.

        Args:
            data: Mapping with the keys written by :meth:`as_dict`.

        Returns:
            The validated channel.

        Raises:
            ValueError: If a key is missing or a value is invalid.

        References:
            [EQ-MEAS-QC-007]. No mathematical equation is evaluated.

        """
        try:
            scale = data["time_scale"]
            return cls(
                data["channel_id"],
                data["unit"],
                ScaleType(data["scale_type"]),
                None if scale is None else TimeScale(scale),
                data["epoch"],
                tuple(data["source_ids"]),
                data["description"],
            )
        except KeyError as error:
            raise ValueError(f"channel is missing {error.args[0]!r}") from None


@_equation("EQ-MEAS-QC-009")
def _matrix(
    rows: Sequence[Sequence[float]], name: str
) -> tuple[tuple[float, ...], ...]:
    """Return a rectangular finite matrix as nested tuples.

    Args:
        rows: Candidate rows.
        name: Field name for messages.

    Returns:
        The immutable matrix.

    Raises:
        ValueError: If rows differ in length or a value is not finite.

    References:
        [EQ-MEAS-QC-009]. No mathematical equation is evaluated.

    """
    out = tuple(tuple(require_finite_real(v, name=name) for v in row) for row in rows)
    if any(len(r) != len(out[0]) for r in out):
        raise ValueError(f"{name} rows must have equal length")
    return out


@dataclass(frozen=True)
class CovarianceSidecar:
    """Covariance of channel values keyed by channel identifier.

    Build with :meth:`dense` or :meth:`low_rank_diagonal`. The dense form
    stores ``Sigma``; the low-rank form stores ``F`` (``n x r``) and the
    diagonal ``d`` with ``Sigma = F F^T + diag(d)``, positive semidefinite
    whenever ``d >= 0``.

    Attributes:
        keys: Channel identifiers indexing rows and columns.
        matrix: Dense covariance, or ``None`` in the low-rank form.
        factor: Loadings ``F``, or ``None`` in the dense form.
        diagonal: Diagonal ``d``, or ``None`` in the dense form.

    References:
        [EQ-MEAS-QC-009].

    """

    keys: tuple[str, ...]
    matrix: tuple[tuple[float, ...], ...] | None = None
    factor: tuple[tuple[float, ...], ...] | None = None
    diagonal: tuple[float, ...] | None = None

    @_equation("EQ-MEAS-QC-009")
    def __post_init__(self) -> None:
        """Validate shape, symmetry and positive semidefiniteness.

        References:
            [EQ-MEAS-QC-009]. No mathematical equation is evaluated.

        """
        keys = tuple(_nonempty(k, "key") for k in self.keys)
        n = len(keys)
        if n == 0 or len(set(keys)) != n:
            raise ValueError("keys must be non-empty and unique")
        object.__setattr__(self, "keys", keys)
        if self.matrix is not None:
            if self.factor is not None or self.diagonal is not None:
                raise ValueError("give either a dense matrix or a low-rank form")
            m = _matrix(self.matrix, "matrix")
            if len(m) != n or len(m[0]) != n:
                raise ValueError("matrix must be square with one row per key")
            object.__setattr__(self, "matrix", m)
            verdict = check_covariance(m)
            if not verdict.positive_semidefinite:
                raise ValueError(verdict.message)
        else:
            if self.factor is None or self.diagonal is None:
                raise ValueError("a low-rank sidecar needs factor and diagonal")
            f = _matrix(self.factor, "factor")
            d = tuple(require_finite_real(v, name="diagonal") for v in self.diagonal)
            if len(f) != n or len(f[0]) == 0 or len(d) != n:
                raise ValueError("factor and diagonal need one row per key")
            if any(v < 0.0 for v in d):
                raise ValueError("the diagonal must be nonnegative")
            object.__setattr__(self, "factor", f)
            object.__setattr__(self, "diagonal", d)

    @classmethod
    @_equation("EQ-MEAS-QC-009")
    def dense(
        cls, keys: Sequence[str], matrix: Sequence[Sequence[float]]
    ) -> CovarianceSidecar:
        """Build a dense sidecar.

        Args:
            keys: Channel identifiers.
            matrix: Symmetric positive semidefinite matrix.

        Returns:
            The validated sidecar.

        Raises:
            ValueError: If the matrix is not square, symmetric or positive
                semidefinite.

        References:
            [EQ-MEAS-QC-009]. No mathematical equation is evaluated.

        """
        return cls(tuple(keys), _matrix(matrix, "matrix"))

    @classmethod
    @_equation("EQ-MEAS-QC-009")
    def low_rank_diagonal(
        cls,
        keys: Sequence[str],
        factor: Sequence[Sequence[float]],
        diagonal: Sequence[float],
    ) -> CovarianceSidecar:
        """Build a sidecar ``F F^T + diag(d)``.

        Args:
            keys: Channel identifiers.
            factor: ``n x r`` loadings.
            diagonal: Nonnegative diagonal of length ``n``.

        Returns:
            The validated sidecar.

        Raises:
            ValueError: If shapes disagree or ``d`` has a negative entry.

        References:
            [EQ-MEAS-QC-009]. No mathematical equation is evaluated.

        """
        return cls(
            tuple(keys),
            None,
            _matrix(factor, "factor"),
            tuple(float(v) for v in diagonal),
        )

    @_equation("EQ-MEAS-QC-009")
    def to_dense(self) -> tuple[tuple[float, ...], ...]:
        """Return the covariance as a dense matrix.

        Returns:
            ``Sigma`` as stored, or ``F F^T + diag(d)`` assembled.

        References:
            [EQ-MEAS-QC-009].

        """
        if self.matrix is not None:
            return self.matrix
        assert self.factor is not None and self.diagonal is not None
        n = len(self.keys)
        rows = []
        for i in range(n):
            row = []
            for j in range(n):
                value = math.fsum(
                    a * b for a, b in zip(self.factor[i], self.factor[j], strict=True)
                )
                row.append(value + (self.diagonal[i] if i == j else 0.0))
            rows.append(tuple(row))
        return tuple(rows)

    @_equation("EQ-MEAS-QC-009")
    def covariance(self, first: str, second: str) -> float:
        """Return one covariance entry.

        Args:
            first: Channel identifier.
            second: Channel identifier.

        Returns:
            ``Sigma[first, second]``.

        Raises:
            KeyError: If an identifier is not a key.

        References:
            [EQ-MEAS-QC-009].

        """
        i = self.keys.index(first)
        j = self.keys.index(second)
        if self.matrix is not None:
            return self.matrix[i][j]
        assert self.factor is not None and self.diagonal is not None
        value = math.fsum(
            a * b for a, b in zip(self.factor[i], self.factor[j], strict=True)
        )
        return value + (self.diagonal[i] if i == j else 0.0)

    @_equation("EQ-MEAS-QC-009")
    def variance(self, key: str) -> float:
        """Return the variance of one channel.

        Args:
            key: Channel identifier.

        Returns:
            ``Sigma[key, key]``.

        References:
            [EQ-MEAS-QC-009].

        """
        return self.covariance(key, key)

    @_equation("EQ-MEAS-QC-009")
    def restrict(self, keys: Sequence[str]) -> CovarianceSidecar:
        """Select and reorder keys; the entries are those of the original.

        Args:
            keys: Distinct keys of this sidecar, in the order wanted.

        Returns:
            A sidecar of the same form with ``Sigma[keys, keys]``.

        Raises:
            KeyError: If a key is unknown.

        References:
            [EQ-MEAS-QC-009].

        """
        index = [self.keys.index(k) for k in keys]
        if self.matrix is not None:
            sub = tuple(tuple(self.matrix[i][j] for j in index) for i in index)
            return CovarianceSidecar(tuple(keys), sub)
        assert self.factor is not None and self.diagonal is not None
        return CovarianceSidecar(
            tuple(keys),
            None,
            tuple(self.factor[i] for i in index),
            tuple(self.diagonal[i] for i in index),
        )

    @_equation("EQ-MEAS-QC-005")
    @_equation("EQ-MEAS-QC-009")
    def check(self) -> CovarianceCheck:
        """Return the eigenvalue check of the dense covariance.

        Returns:
            The :class:`~uncertis.measurement.data.quality.CovarianceCheck`.

        References:
            [EQ-MEAS-QC-005], [EQ-MEAS-QC-009].

        """
        return check_covariance(self.to_dense())

    @_equation("EQ-MEAS-QC-009")
    def as_dict(self) -> dict[str, Any]:
        """Return the sidecar as plain JSON data.

        References:
            [EQ-MEAS-QC-009]. No mathematical equation is evaluated.

        """
        if self.matrix is not None:
            return {
                "keys": list(self.keys),
                "kind": "dense",
                "matrix": [list(r) for r in self.matrix],
            }
        assert self.factor is not None and self.diagonal is not None
        return {
            "keys": list(self.keys),
            "kind": "low_rank_diagonal",
            "factor": [list(r) for r in self.factor],
            "diagonal": list(self.diagonal),
        }

    @classmethod
    @_equation("EQ-MEAS-QC-009")
    def from_dict(cls, data: Mapping[str, Any]) -> CovarianceSidecar:
        """Rebuild a sidecar from :meth:`as_dict` data.

        Args:
            data: Mapping with ``keys``, ``kind`` and the matching arrays.

        Returns:
            The validated sidecar.

        Raises:
            ValueError: If the kind is unknown or a key is missing.

        References:
            [EQ-MEAS-QC-009]. No mathematical equation is evaluated.

        """
        try:
            kind = data["kind"]
            if kind == "dense":
                return cls.dense(data["keys"], data["matrix"])
            if kind == "low_rank_diagonal":
                return cls.low_rank_diagonal(
                    data["keys"], data["factor"], data["diagonal"]
                )
        except KeyError as error:
            raise ValueError(f"sidecar is missing {error.args[0]!r}") from None
        raise ValueError(f"unknown sidecar kind {kind!r}")


@_equation("EQ-MEAS-QC-007")
def _values(raw: Sequence[float | None], name: str) -> tuple[float | None, ...]:
    """Return channel values with ``None`` for missing, refusing non-finite.

    Args:
        raw: Candidate values.
        name: Channel identifier for messages.

    Returns:
        The immutable values.

    Raises:
        ValueError: If a value is not a finite real or ``None``.

    References:
        [EQ-MEAS-QC-007]. No mathematical equation is evaluated.

    """
    return tuple(
        None if v is None else require_finite_real(v, name=f"value of {name}")
        for v in raw
    )


@dataclass(frozen=True)
class MeasurementDataset:
    """Immutable multichannel dataset with declared metadata.

    Attributes:
        dataset_id: Identifier of the dataset.
        channels: Channel declarations; identifiers are unique.
        record_ids: Unique record identifiers, one per row.
        values: Raw values per channel identifier; ``None`` marks a missing
            value and is never replaced by zero.
        times: Optional timestamps (seconds since the channel epoch) per
            channel identifier, non-decreasing; a channel with times needs
            a declared time scale.
        covariance: Optional covariance sidecar keyed to channel identifiers.
        source_digest: Digest of the raw file the values were read from, or
            empty text.

    References:
        [EQ-MEAS-QC-007].

    """

    dataset_id: str
    channels: tuple[ChannelSpec, ...]
    record_ids: tuple[str, ...]
    values: Mapping[str, tuple[float | None, ...]]
    times: Mapping[str, tuple[float, ...]] = field(default_factory=dict)
    covariance: CovarianceSidecar | None = None
    source_digest: str = ""

    @_equation("EQ-MEAS-QC-007")
    def __post_init__(self) -> None:
        """Validate identifiers, lengths, finiteness, clocks and covariance.

        References:
            [EQ-MEAS-QC-007]. No mathematical equation is evaluated.

        """
        _nonempty(self.dataset_id, "dataset_id")
        channels = tuple(self.channels)
        ids = [c.channel_id for c in channels]
        if not channels or len(set(ids)) != len(ids):
            raise ValueError("channels must be non-empty with unique identifiers")
        records = tuple(_nonempty(r, "record id") for r in self.record_ids)
        if len(set(records)) != len(records):
            raise ValueError("record_ids must not repeat")
        n = len(records)
        if set(self.values) != set(ids):
            raise ValueError("values must have exactly one column per channel")
        cols = {c: _values(self.values[c], c) for c in ids}
        for name, col in cols.items():
            if len(col) != n:
                raise ValueError(f"channel {name!r} has {len(col)} values, not {n}")
        spec = {c.channel_id: c for c in channels}
        stamps: dict[str, tuple[float, ...]] = {}
        for name, seq in self.times.items():
            if name not in spec:
                raise ValueError(f"times for unknown channel {name!r}")
            if spec[name].time_scale is None:
                raise ValueError(f"channel {name!r} has times but no time scale")
            t = tuple(require_finite_real(v, name=f"time of {name}") for v in seq)
            if len(t) != n:
                raise ValueError(f"channel {name!r} has {len(t)} times, not {n}")
            if any(b < a for a, b in pairwise(t)):
                raise ValueError(f"times of {name!r} must not decrease")
            stamps[name] = t
        if self.covariance is not None:
            unknown = [k for k in self.covariance.keys if k not in spec]
            if unknown:
                raise ValueError(f"covariance keys are not channels: {unknown}")
        object.__setattr__(self, "channels", channels)
        object.__setattr__(self, "record_ids", records)
        object.__setattr__(self, "values", cols)
        object.__setattr__(self, "times", stamps)

    @_equation("EQ-MEAS-QC-007")
    def channel(self, channel_id: str) -> ChannelSpec:
        """Return the declaration of one channel.

        Args:
            channel_id: Channel identifier.

        Returns:
            The channel specification.

        Raises:
            KeyError: If the channel is unknown.

        References:
            [EQ-MEAS-QC-007]. No mathematical equation is evaluated.

        """
        for spec in self.channels:
            if spec.channel_id == channel_id:
                return spec
        raise KeyError(f"unknown channel {channel_id!r}")

    @_equation("EQ-MEAS-QC-007")
    def timestamp(self, channel_id: str, index: int) -> TimeStamp:
        """Return one timestamp with its scale and epoch.

        Args:
            channel_id: Channel with times.
            index: Row index.

        Returns:
            The :class:`~uncertis.core.timescales.TimeStamp`.

        Raises:
            KeyError: If the channel has no times.

        References:
            [EQ-MEAS-QC-007]. No mathematical equation is evaluated.

        """
        spec = self.channel(channel_id)
        if channel_id not in self.times or spec.time_scale is None:
            raise KeyError(f"channel {channel_id!r} has no timestamps")
        return TimeStamp(self.times[channel_id][index], spec.time_scale, spec.epoch)

    @_equation("EQ-MEAS-QC-007")
    def elapsed(self, later: tuple[str, int], earlier: tuple[str, int]) -> float:
        """Return the seconds between two timestamps of compatible clocks.

        Args:
            later: ``(channel identifier, row index)`` of the later stamp.
            earlier: Same for the earlier stamp.

        Returns:
            ``later - earlier`` in seconds.

        Raises:
            ValueError: If the time scales or epochs differ; no conversion
                is attempted.

        References:
            [EQ-MEAS-QC-007]. No mathematical equation is evaluated.

        """
        return elapsed_seconds(self.timestamp(*later), self.timestamp(*earlier))

    @_equation("EQ-MEAS-QC-007")
    def canonical_dict(self) -> dict[str, Any]:
        """Return the dataset as plain JSON data with the schema version.

        References:
            [EQ-MEAS-QC-007]. No mathematical equation is evaluated.

        """
        return {
            "schema_version": DATASET_SCHEMA_VERSION,
            "dataset_id": self.dataset_id,
            "channels": [c.as_dict() for c in self.channels],
            "record_ids": list(self.record_ids),
            "values": {c: list(v) for c, v in sorted(self.values.items())},
            "times": {c: list(v) for c, v in sorted(self.times.items())},
            "covariance": None
            if self.covariance is None
            else self.covariance.as_dict(),
            "source_digest": self.source_digest,
        }

    @_equation("EQ-MEAS-QC-007")
    def to_json(self) -> str:
        """Return the deterministic JSON text (sorted keys, no whitespace).

        References:
            [EQ-MEAS-QC-007]. No mathematical equation is evaluated.

        """
        return json.dumps(
            self.canonical_dict(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    @_equation("EQ-MEAS-QC-007")
    def digest(self) -> str:
        """Return the SHA-256 digest of :meth:`to_json`.

        References:
            [EQ-MEAS-QC-007]. No mathematical equation is evaluated.

        """
        return content_digest(self.to_json())

    @classmethod
    @_equation("EQ-MEAS-QC-007")
    def from_json(
        cls,
        source: str | bytes | Path | BinaryIO,
        limits: ResourceLimits | None = None,
    ) -> MeasurementDataset:
        """Read a dataset from JSON under resource limits.

        Args:
            source: Path, binary stream, bytes or JSON text.
            limits: Resource limits; the defaults of
                :class:`~uncertis.measurement.data.limits.ResourceLimits` if
                omitted.

        Returns:
            The validated dataset.

        Raises:
            ResourceLimitError: If a limit is exceeded.
            ValueError: If the schema version is unknown (no migration is
                defined), a key is missing, or any validation fails.

        References:
            [EQ-MEAS-QC-007]. No mathematical equation is evaluated.

        """
        doc = load_json_limited(source, limits or ResourceLimits())
        if not isinstance(doc, dict):
            raise ValueError("a dataset document must be a JSON object")
        version = doc.get("schema_version")
        if version != DATASET_SCHEMA_VERSION:
            raise ValueError(
                f"unknown dataset schema version {version!r}; no migration is defined"
            )
        try:
            side = doc["covariance"]
            return cls(
                doc["dataset_id"],
                tuple(ChannelSpec.from_dict(c) for c in doc["channels"]),
                tuple(doc["record_ids"]),
                {k: tuple(v) for k, v in doc["values"].items()},
                {k: tuple(v) for k, v in doc["times"].items()},
                None if side is None else CovarianceSidecar.from_dict(side),
                doc["source_digest"],
            )
        except KeyError as error:
            raise ValueError(f"dataset is missing {error.args[0]!r}") from None
