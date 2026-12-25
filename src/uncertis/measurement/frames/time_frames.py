"""Time-scale conversions and reference frames for measured quantities.

:mod:`uncertis.core.timescales` already carries a declared scale and
an epoch on every timestamp and refuses to subtract timestamps of different
scales or epochs [EQ-MEAS-TIME-001]. This module extends it with the
conversions that are defensible and refuses the rest:

- Conversions between TAI, GPS and TT are fixed offsets by definition
  (``GPS = TAI - 19 s``, ``TT = TAI + 32.184 s``). The two offsets are
  documented parameters of :class:`ScaleOffsets` with those defaults; the
  roadmap files and the reference list of this repository do not state them,
  so they were not re-read from a source in this repository
  [EQ-MEAS-TIME-002].
- UTC is related to TAI only by leap seconds. The library ships no leap-second
  table: the caller supplies a :class:`LeapSecondTable` and a conversion
  without one, outside its validity, inside an inserted second, or between a
  relative experiment clock and an absolute scale, raises ``ValueError``
  [EQ-MEAS-TIME-003].
- A :class:`FramedVector` carries a declared reference-frame label, an
  optional covariance and a unit. Adding two vectors requires the same frame;
  a change of frame goes only through a caller-supplied
  :class:`FrameRotation` whose orthonormality is checked, and the covariance
  becomes ``R S R^T`` [EQ-MEAS-TIME-004].

References:
    [REF-BIPM-TIME-METROLOGY], [REF-JCGM-100-2008]. Equations
    [EQ-MEAS-TIME-001], [EQ-MEAS-TIME-002], [EQ-MEAS-TIME-003],
    [EQ-MEAS-TIME-004].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import finite_real
from uncertis.core.timescales import TimeScale, TimeStamp, elapsed_seconds
from uncertis.numerics.linalg import determinant, matmul, transpose

__all__ = [
    "DEFAULT_SCALE_OFFSETS",
    "FrameRotation",
    "FramedVector",
    "LeapSecondTable",
    "ScaleOffsets",
    "add_framed",
    "convert_scale",
    "elapsed_converted",
    "subtract_framed",
]

_MATRIX_TOLERANCE: Final[float] = 1e-12
"""Default numerical tolerance for symmetry and orthonormality checks."""


@dataclass(frozen=True)
class ScaleOffsets:
    """Fixed offsets of GPS and TT relative to TAI, in seconds.

    The readings of the clocks satisfy ``GPS = TAI + gps_minus_tai`` and
    ``TT = TAI + tt_minus_tai``. The defaults are the definitional values
    ``-19`` and ``+32.184``; they are parameters so that the caller states
    them, and they were not re-read from a source in this repository.

    Attributes:
        gps_minus_tai: ``GPS - TAI`` in seconds.
        tt_minus_tai: ``TT - TAI`` in seconds.

    References:
        [EQ-MEAS-TIME-002], [REF-BIPM-TIME-METROLOGY]. No mathematical
        equation is evaluated.

    """

    gps_minus_tai: float = -19.0
    tt_minus_tai: float = 32.184

    @_equation("EQ-MEAS-TIME-002")
    def __post_init__(self) -> None:
        """Validate that both offsets are finite.

        References:
            [EQ-MEAS-TIME-002]. No mathematical equation is evaluated.

        """
        object.__setattr__(
            self,
            "gps_minus_tai",
            require_finite_real(self.gps_minus_tai, name="gps_minus_tai"),
        )
        object.__setattr__(
            self,
            "tt_minus_tai",
            require_finite_real(self.tt_minus_tai, name="tt_minus_tai"),
        )

    @_equation("EQ-MEAS-TIME-002")
    def minus_tai(self, scale: TimeScale) -> float:
        """Return ``scale - TAI`` in seconds for TAI, GPS or TT.

        Args:
            scale: One of TAI, GPS or TT.

        Returns:
            The offset of the scale relative to TAI.

        Raises:
            ValueError: For UTC or a relative clock, which have no fixed
                offset.

        References:
            [EQ-MEAS-TIME-002]. No mathematical equation is evaluated.

        """
        if scale == TimeScale.TAI:
            return 0.0
        if scale == TimeScale.GPS:
            return self.gps_minus_tai
        if scale == TimeScale.TT:
            return self.tt_minus_tai
        raise ValueError(f"scale {scale} has no fixed offset to TAI")


DEFAULT_SCALE_OFFSETS: Final[ScaleOffsets] = ScaleOffsets()
"""The definitional offsets ``GPS = TAI - 19 s`` and ``TT = TAI + 32.184 s``."""


@dataclass(frozen=True)
class LeapSecondTable:
    """A caller-supplied table of ``TAI - UTC`` as a step function of UTC.

    Entry ``k`` is ``(t_k, d_k)``: from the UTC reading ``t_k`` (seconds
    since ``epoch``, with an inserted second not counted) the difference
    ``TAI - UTC`` is ``d_k``. Thresholds strictly increase. The offsets do
    not decrease unless ``allow_negative`` is true; a decrease is a negative
    leap second, which removes the UTC readings ``[t_k - s, t_k)`` (``s`` the
    size of the step) so that no TAI reading maps to them and a UTC reading in
    them is refused. No negative leap second has occurred; the option exists
    for synthetic tables. ``valid_until`` is the last UTC reading for which
    the caller asserts the table complete.

    Attributes:
        epoch: Epoch label the thresholds are measured from; a stamp is
            converted only when its epoch equals this label.
        entries: ``(t_k, d_k)`` pairs.
        valid_until: Last UTC reading covered by the table.
        allow_negative: Accept decreasing offsets (negative leap seconds).

    Raises:
        ValueError: If the table is empty, not ordered, has a decreasing
            offset without ``allow_negative``, has a decrease larger than the
            gap to the previous threshold, or ends before its last threshold.

    References:
        [EQ-MEAS-TIME-003], [REF-BIPM-TIME-METROLOGY]. No mathematical
        equation is evaluated.

    """

    epoch: str
    entries: tuple[tuple[float, float], ...]
    valid_until: float
    allow_negative: bool = False

    @_equation("EQ-MEAS-TIME-003")
    def __post_init__(self) -> None:
        """Validate and normalise the table.

        Raises:
            ValueError: If the table is inconsistent.

        References:
            [EQ-MEAS-TIME-003]. No mathematical equation is evaluated.

        """
        if not isinstance(self.epoch, str) or not self.epoch.strip():
            raise ValueError("a leap-second table needs a named epoch")
        rows = tuple(
            (
                require_finite_real(t, name="threshold"),
                require_finite_real(d, name="offset"),
            )
            for t, d in self.entries
        )
        if not rows:
            raise ValueError("a leap-second table needs at least one entry")
        for (t0, d0), (t1, d1) in zip(rows, rows[1:], strict=False):
            if t1 <= t0:
                raise ValueError("thresholds must strictly increase")
            if d1 < d0:
                if not self.allow_negative:
                    raise ValueError(
                        "negative leap seconds are refused unless allow_negative is set"
                    )
                if t1 - t0 < d0 - d1:
                    raise ValueError("a negative step is longer than its interval")
        valid = require_finite_real(self.valid_until, name="valid_until")
        if valid < rows[-1][0]:
            raise ValueError("valid_until precedes the last threshold")
        object.__setattr__(self, "entries", rows)
        object.__setattr__(self, "valid_until", valid)

    @_equation("EQ-MEAS-TIME-003")
    @_equation("EQ-MEAS-TIME-011")
    def utc_to_tai_offset(self, utc_seconds: float) -> float:
        """Return ``TAI - UTC`` at a UTC reading.

        Args:
            utc_seconds: UTC reading in seconds since the table epoch.

        Returns:
            The offset ``d_k`` with the largest ``t_k <= utc_seconds``.

        Raises:
            ValueError: If the reading precedes the first entry, follows
                ``valid_until`` or falls inside a second removed by a
                negative leap second.

        References:
            [EQ-MEAS-TIME-003], [EQ-MEAS-TIME-011].

        """
        finite_real(utc_seconds, "utc_seconds")
        if utc_seconds < self.entries[0][0]:
            raise ValueError("UTC reading precedes the first leap-second entry")
        if utc_seconds > self.valid_until:
            raise ValueError("UTC reading is beyond the validity of the table")
        offset = self.entries[0][1]
        for index, (threshold, delta) in enumerate(self.entries):
            if threshold <= utc_seconds:
                offset = delta
            elif index > 0:
                removed = self.entries[index - 1][1] - delta
                if removed > 0.0 and threshold - removed <= utc_seconds:
                    raise ValueError(
                        "UTC reading falls inside a second removed by a negative "
                        "leap second"
                    )
        return offset

    @_equation("EQ-MEAS-TIME-003")
    def tai_to_utc_offset(self, tai_seconds: float) -> float:
        """Return ``TAI - UTC`` at a TAI reading.

        Args:
            tai_seconds: TAI reading in seconds since the table epoch.

        Returns:
            The offset ``d_k`` whose step has begun at that TAI reading.

        Raises:
            ValueError: If the reading precedes the first entry, follows
                ``valid_until`` or falls inside an inserted second, which a
                UTC reading without a seconds field ``60`` cannot represent.

        References:
            [EQ-MEAS-TIME-003]. No mathematical equation is evaluated.

        """
        finite_real(tai_seconds, "tai_seconds")
        first_t, first_d = self.entries[0]
        if tai_seconds < first_t + first_d:
            raise ValueError("TAI reading precedes the first leap-second entry")
        last_d = self.entries[-1][1]
        if tai_seconds > self.valid_until + last_d:
            raise ValueError("TAI reading is beyond the validity of the table")
        offset = first_d
        for index, (threshold, delta) in enumerate(self.entries):
            if tai_seconds >= threshold + delta:
                offset = delta
            elif index > 0 and tai_seconds >= threshold + self.entries[index - 1][1]:
                raise ValueError("TAI reading falls inside an inserted leap second")
        return offset


@_equation("EQ-MEAS-TIME-002")
@_equation("EQ-MEAS-TIME-003")
@_scientific_method(
    "uncertis.convert_scale", operation="measurement.time.scale_conversion"
)
def convert_scale(
    stamp: TimeStamp,
    target: TimeScale,
    *,
    offsets: ScaleOffsets = DEFAULT_SCALE_OFFSETS,
    table: LeapSecondTable | None = None,
) -> TimeStamp:
    """Convert a timestamp to another scale where the conversion is exact.

    The epoch label is kept: it names the same calendar reading on whichever
    scale the stamp carries, so the value changes by the offset between the
    scales at the instant of the stamp. TAI, GPS and TT convert by their fixed
    offsets; UTC converts only with a ``table`` and through TAI.

    Args:
        stamp: Timestamp to convert.
        target: Target scale.
        offsets: GPS and TT offsets relative to TAI.
        table: Leap-second table, required when UTC is the source or the
            target.

    Returns:
        The timestamp on ``target`` with the same epoch label.

    Raises:
        ValueError: For a relative clock on either side, a UTC conversion
            without a table, a table whose epoch differs from the stamp's, or
            a reading the table cannot convert.

    References:
        [EQ-MEAS-TIME-002], [EQ-MEAS-TIME-003].

    """
    target = TimeScale(target)
    source = stamp.scale
    if source == target:
        return stamp
    if TimeScale.RELATIVE in (source, target):
        raise ValueError(
            "a relative experiment clock has no fixed relation to an absolute "
            "scale; record the trigger time on an absolute scale instead"
        )
    seconds = stamp.seconds
    if source == TimeScale.UTC or target == TimeScale.UTC:
        if table is None:
            raise ValueError(
                "a conversion involving UTC needs a caller-supplied "
                "leap-second table; the library ships none"
            )
        if table.epoch != stamp.epoch:
            raise ValueError(
                f"leap-second table epoch {table.epoch!r} differs from the "
                f"timestamp epoch {stamp.epoch!r}"
            )
    if source == TimeScale.UTC:
        assert table is not None  # noqa: S101 - narrowed above
        seconds += table.utc_to_tai_offset(seconds)
        source = TimeScale.TAI
    reading_target = target
    if target == TimeScale.UTC:
        reading_target = TimeScale.TAI
    if source != reading_target:
        seconds += offsets.minus_tai(reading_target) - offsets.minus_tai(source)
    if target == TimeScale.UTC:
        assert table is not None  # noqa: S101 - narrowed above
        seconds -= table.tai_to_utc_offset(seconds)
    return TimeStamp(seconds, target, stamp.epoch)


@_equation("EQ-MEAS-TIME-001")
@_equation("EQ-MEAS-TIME-002")
@_equation("EQ-MEAS-TIME-003")
@_scientific_method(
    "uncertis.elapsed_converted", operation="measurement.time.elapsed_time"
)
def elapsed_converted(
    later: TimeStamp,
    earlier: TimeStamp,
    scale: TimeScale,
    *,
    offsets: ScaleOffsets = DEFAULT_SCALE_OFFSETS,
    table: LeapSecondTable | None = None,
) -> float:
    """Return ``later - earlier`` after converting both to one scale.

    Args:
        later: Later timestamp.
        earlier: Earlier timestamp.
        scale: Scale on which the subtraction is done.
        offsets: GPS and TT offsets relative to TAI.
        table: Leap-second table, needed when UTC is involved.

    Returns:
        The elapsed seconds on ``scale``.

    Raises:
        ValueError: If a conversion is unsupported or the epochs differ.

    References:
        [EQ-MEAS-TIME-001], [EQ-MEAS-TIME-002], [EQ-MEAS-TIME-003].

    """
    return elapsed_seconds(
        convert_scale(later, scale, offsets=offsets, table=table),
        convert_scale(earlier, scale, offsets=offsets, table=table),
    )


Matrix = tuple[tuple[float, ...], ...]


@_equation("EQ-MEAS-TIME-004")
def _square(rows: Sequence[Sequence[float]], name: str) -> Matrix:
    """Return a finite square matrix as nested tuples.

    Args:
        rows: Candidate matrix.
        name: Name used in messages.

    Returns:
        The matrix as tuples of floats.

    Raises:
        ValueError: If the matrix is empty, ragged, not square or not finite.

    References:
        [EQ-MEAS-TIME-004]. No mathematical equation is evaluated.

    """
    matrix = tuple(
        tuple(require_finite_real(x, name=name) for x in row) for row in rows
    )
    if not matrix or any(len(row) != len(matrix) for row in matrix):
        raise ValueError(f"{name} must be a non-empty square matrix")
    return matrix


@dataclass(frozen=True)
class FramedVector:
    """A vector quantity with a declared reference frame.

    Attributes:
        values: Components in the frame.
        frame: Frame label, for example ``"body"`` or ``"ENU-site-3"``.
        unit: Unit symbol of every component (compared as text).
        covariance: Optional covariance of the components in the same frame.

    Raises:
        ValueError: If the frame is empty, a value is not finite or the
            covariance is not symmetric with a non-negative diagonal.

    References:
        [EQ-MEAS-TIME-004], [REF-JCGM-100-2008]. No mathematical equation is
        evaluated.

    """

    values: tuple[float, ...]
    frame: str
    unit: str = ""
    covariance: Matrix | None = None

    @_equation("EQ-MEAS-TIME-004")
    def __post_init__(self) -> None:
        """Validate the vector, the frame label and the covariance.

        Raises:
            ValueError: If a field is invalid.

        References:
            [EQ-MEAS-TIME-004]. No mathematical equation is evaluated.

        """
        values = tuple(require_finite_real(v, name="values") for v in self.values)
        if not values:
            raise ValueError("a vector needs at least one component")
        if not isinstance(self.frame, str) or not self.frame.strip():
            raise ValueError("a framed vector needs a named frame")
        object.__setattr__(self, "values", values)
        if self.covariance is None:
            return
        cov = _square(self.covariance, "covariance")
        if len(cov) != len(values):
            raise ValueError("covariance dimension must match the vector")
        scale = max(abs(x) for row in cov for x in row) or 1.0
        for i, row in enumerate(cov):
            if row[i] < 0.0:
                raise ValueError("covariance has a negative variance")
            for j in range(i):
                if abs(row[j] - cov[j][i]) > _MATRIX_TOLERANCE * scale:
                    raise ValueError("covariance must be symmetric")
        object.__setattr__(self, "covariance", cov)


@_equation("EQ-MEAS-TIME-004")
def _same_frame(left: FramedVector, right: FramedVector) -> None:
    """Refuse two vectors that differ in frame, unit or dimension.

    Args:
        left: First vector.
        right: Second vector.

    Raises:
        ValueError: If the frames, units or dimensions differ.

    References:
        [EQ-MEAS-TIME-004]. No mathematical equation is evaluated.

    """
    if left.frame != right.frame:
        raise ValueError(
            f"vectors in frames {left.frame!r} and {right.frame!r} cannot be "
            "combined; rotate one explicitly with a FrameRotation"
        )
    if left.unit != right.unit:
        raise ValueError(f"units {left.unit!r} and {right.unit!r} differ")
    if len(left.values) != len(right.values):
        raise ValueError("vector dimensions differ")


@_equation("EQ-MEAS-TIME-004")
@_source(
    "REF-JCGM-100-2008",
    where="Annex H.2.3, Eq. (H.9)",
    review="equation_read",
    relation="background",
)
def _combine(left: FramedVector, right: FramedVector, sign: float) -> FramedVector:
    """Return ``left + sign * right`` for compatible vectors.

    The covariances of the two vectors are added, which assumes that the
    vectors are independent; a pair with only one covariance is refused.

    Args:
        left: First vector.
        right: Second vector.
        sign: ``+1.0`` or ``-1.0``.

    Returns:
        The combined vector in the common frame.

    Raises:
        ValueError: If the vectors are incompatible or exactly one has a
            covariance.

    References:
        [EQ-MEAS-TIME-004], [REF-JCGM-100-2008].

    """
    _same_frame(left, right)
    if (left.covariance is None) != (right.covariance is None):
        raise ValueError("give both covariances or neither; none is guessed")
    values = tuple(a + sign * b for a, b in zip(left.values, right.values, strict=True))
    cov: Matrix | None = None
    if left.covariance is not None and right.covariance is not None:
        cov = tuple(
            tuple(a + b for a, b in zip(r1, r2, strict=True))
            for r1, r2 in zip(left.covariance, right.covariance, strict=True)
        )
    return FramedVector(values, left.frame, left.unit, cov)


@_equation("EQ-MEAS-TIME-004")
@_scientific_method(
    "uncertis.add_framed", operation="measurement.frames.framed_vector_combination"
)
def add_framed(left: FramedVector, right: FramedVector) -> FramedVector:
    """Add two vectors of the same frame and unit, independent errors assumed.

    Args:
        left: First vector.
        right: Second vector.

    Returns:
        The sum with the sum of the covariances.

    Raises:
        ValueError: If the frames, units or dimensions differ.

    References:
        [EQ-MEAS-TIME-004].

    """
    return _combine(left, right, 1.0)


@_equation("EQ-MEAS-TIME-004")
@_scientific_method(
    "uncertis.subtract_framed", operation="measurement.frames.framed_vector_combination"
)
def subtract_framed(left: FramedVector, right: FramedVector) -> FramedVector:
    """Subtract two vectors of the same frame and unit, independent errors.

    Args:
        left: Minuend.
        right: Subtrahend.

    Returns:
        The difference with the sum of the covariances.

    Raises:
        ValueError: If the frames, units or dimensions differ.

    References:
        [EQ-MEAS-TIME-004].

    """
    return _combine(left, right, -1.0)


@dataclass(frozen=True)
class FrameRotation:
    """A caller-supplied orthogonal map from one frame to another.

    ``x_target = R x_source``. The matrix is checked to satisfy
    ``R R^T = I`` within ``tolerance``; unless ``allow_reflection`` is true
    its determinant must be ``+1`` as well.

    Attributes:
        source: Frame the matrix maps from.
        target: Frame the matrix maps to.
        matrix: The square matrix ``R``.
        tolerance: Largest accepted entry of ``|R R^T - I|`` and
            ``|det R - 1|``; a numerical tolerance, not a physical constant.
        allow_reflection: Accept ``det R = -1``.

    Raises:
        ValueError: If the frames are empty or equal, or ``R`` is not
            orthonormal (or not proper) within the tolerance.

    References:
        [EQ-MEAS-TIME-004]. No mathematical equation is evaluated.

    """

    source: str
    target: str
    matrix: Matrix
    tolerance: float = _MATRIX_TOLERANCE
    allow_reflection: bool = False

    @_equation("EQ-MEAS-TIME-004")
    def __post_init__(self) -> None:
        """Validate labels and orthonormality.

        Raises:
            ValueError: If a check fails.

        References:
            [EQ-MEAS-TIME-004]. No mathematical equation is evaluated.

        """
        for label in (self.source, self.target):
            if not isinstance(label, str) or not label.strip():
                raise ValueError("a rotation needs named frames")
        if self.source == self.target:
            raise ValueError("source and target frames must differ")
        tol = require_finite_real(self.tolerance, name="tolerance")
        if tol <= 0.0:
            raise ValueError("tolerance must be positive")
        mat = _square(self.matrix, "matrix")
        gram = matmul(mat, transpose(mat))
        deviation = max(
            abs(gram[i][j] - (1.0 if i == j else 0.0))
            for i in range(len(mat))
            for j in range(len(mat))
        )
        if deviation > tol:
            raise ValueError(
                f"matrix is not orthonormal: max |R R^T - I| = {deviation:.3g}"
            )
        det = determinant(mat)
        if not self.allow_reflection and abs(det - 1.0) > tol:
            raise ValueError(f"matrix is not a proper rotation: det = {det:.12g}")
        if math.isnan(det):
            raise ValueError("determinant is not a number")
        object.__setattr__(self, "matrix", mat)
        object.__setattr__(self, "tolerance", tol)

    @_equation("EQ-MEAS-TIME-004")
    def inverse(self) -> FrameRotation:
        """Return the reverse rotation ``R^T`` from target to source.

        Returns:
            The rotation with source and target exchanged.

        References:
            [EQ-MEAS-TIME-004]. No mathematical equation is evaluated.

        """
        return FrameRotation(
            self.target,
            self.source,
            transpose(self.matrix),
            self.tolerance,
            self.allow_reflection,
        )

    @_equation("EQ-MEAS-TIME-004")
    @_source(
        "REF-JCGM-100-2008",
        where="Annex H.2.3, Eq. (H.9)",
        review="equation_read",
        relation="background",
    )
    def apply(self, vector: FramedVector) -> FramedVector:
        """Return the vector in the target frame with covariance ``R S R^T``.

        Args:
            vector: Vector declared in ``source``.

        Returns:
            ``R x`` in ``target`` with covariance ``R S R^T`` when given.

        Raises:
            ValueError: If the vector is not in the source frame or its
                dimension differs from the matrix.

        References:
            [EQ-MEAS-TIME-004], [REF-JCGM-100-2008].

        """
        if vector.frame != self.source:
            raise ValueError(
                f"vector is in frame {vector.frame!r}, the rotation maps from "
                f"{self.source!r}; no silent conversion"
            )
        if len(vector.values) != len(self.matrix):
            raise ValueError("vector dimension differs from the rotation")
        column = tuple((x,) for x in vector.values)
        values = tuple(row[0] for row in matmul(self.matrix, column))
        cov: Matrix | None = None
        if vector.covariance is not None:
            cov = matmul(matmul(self.matrix, vector.covariance), transpose(self.matrix))
        return FramedVector(values, self.target, vector.unit, cov)
