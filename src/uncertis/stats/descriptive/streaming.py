"""One-pass, constant-memory (streaming) accumulators for sample summaries.

Every accumulator here sees each observation once and stores a fixed number of
floats, independent of the stream length. The moment accumulators
(:class:`RunningMoments`, :class:`WeightedRunningMoments`,
:class:`RunningCovariance`) and :class:`ExceedanceCounter` are *mergeable*:
summaries of disjoint chunks combine exactly (up to rounding) into the summary
of the concatenated data, so chunks can be processed in parallel.

Numerical design: each moment accumulator works in coordinates shifted by its
first observation ``K`` (the "shifted data" device discussed by Chan, Golub,
and LeVeque). For data with a large common offset, such as ``1e9 + N(0, 1)``,
``x - K`` is computed exactly and the Welford/Pébay recurrences then run on
well-scaled numbers; the offset is added back only when the mean is reported.
Central moments are shift invariant, so no other correction is required.

Non-finite input is refused by default. :class:`RunningMoments` and
:class:`WeightedRunningMoments` accept ``nonfinite="count"``, which excludes a
NaN or infinity, counts it in ``nonfinite_counts`` and shows it in the
representation, so that no excluded value is silent [EQ-STAT-STREAM-009].
The log-space importance-weight accumulator lives in
:mod:`uncertis.stats.descriptive.log_weights`.

:class:`RunningMoments` and :class:`RunningCovariance` also keep the exact
minimum and maximum of the finite values, which merge by ``min`` and ``max``
[EQ-STAT-STREAM-010]. Every mergeable accumulator writes its state as versioned
JSON with ``to_state()`` and rebuilds itself with ``from_state(state)``; floats
are written as exact hexadecimal text, so a restored accumulator continues
bit for bit [EQ-STAT-STREAM-012]. The counter of model calls and failures lives
in :mod:`uncertis.stats.descriptive.model_calls`.

:class:`P2Quantile` is a fixed-memory *approximation* (five markers) and is
not mergeable; :class:`ReservoirSampler` keeps an exact uniform random subset.
Neither has a JSON state (not covered): a reservoir would need the state of
its random generator, and a P2 summary is not mergeable. Accumulators are not
thread-safe.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.core.validation import (
    require_finite_real,
    require_non_negative_finite_real,
    require_non_negative_integer,
)
from uncertis.stats.descriptive.accumulator_state import (
    ACCUMULATOR_STATE_VERSION,
    StateReader,
    decode_float,
    encode_float,
)
from uncertis.stats.descriptive.order import quantile as _exact_quantile


@_source("REF-NIST-EDA", where="Section 1.3.5.2", relation="background")
def _check_ddof(ddof: int, count: float) -> int:
    """Validate a degrees-of-freedom offset against a sample size.

    Args:
        ddof: Delta degrees of freedom.
        count: Number of observations (or total frequency weight).

    Returns:
        The validated offset.

    Raises:
        TypeError: If ``ddof`` is not an integer.
        ValueError: If ``ddof`` is negative or not below ``count``.

    References:
        [REF-NIST-EDA, Section 1.3.5.2]. No equation is evaluated.

    """
    if isinstance(ddof, bool) or not isinstance(ddof, int):
        raise TypeError("ddof must be an integer")
    if ddof < 0 or not ddof < count:
        raise ValueError("ddof must satisfy 0 <= ddof < number of observations")
    return ddof


_NONFINITE_POLICIES = ("raise", "count")


@dataclass(frozen=True)
class NonFiniteCounts:
    """Counts of the non-finite values that a streaming accumulator excluded.

    Attributes:
        nan: Number of excluded NaN values.
        positive_infinity: Number of excluded ``+inf`` values.
        negative_infinity: Number of excluded ``-inf`` values.

    References:
        [EQ-STAT-STREAM-009]. No equation is evaluated.

    """

    nan: int = 0
    positive_infinity: int = 0
    negative_infinity: int = 0

    @property
    @_equation("EQ-STAT-STREAM-009")
    def total(self) -> int:
        """Return the number of excluded values of every kind.

        Returns:
            Sum of the three counts.

        References:
            [EQ-STAT-STREAM-009]. No equation is evaluated.

        """
        return self.nan + self.positive_infinity + self.negative_infinity

    @_equation("EQ-STAT-STREAM-009")
    def plus(self, other: NonFiniteCounts) -> NonFiniteCounts:
        """Return the componentwise sum of two count records.

        Args:
            other: Counts of a disjoint chunk.

        Returns:
            New record; neither operand changes.

        References:
            [EQ-STAT-STREAM-009]. No equation is evaluated.

        """
        return NonFiniteCounts(
            self.nan + other.nan,
            self.positive_infinity + other.positive_infinity,
            self.negative_infinity + other.negative_infinity,
        )

    @_equation("EQ-STAT-STREAM-009")
    def with_value(self, value: float) -> NonFiniteCounts:
        """Return the record with one more excluded non-finite value.

        Args:
            value: A NaN or an infinity.

        Returns:
            New record with the matching count increased by one.

        References:
            [EQ-STAT-STREAM-009]. No equation is evaluated.

        """
        if math.isnan(value):
            return NonFiniteCounts(
                self.nan + 1, self.positive_infinity, self.negative_infinity
            )
        if value > 0.0:
            return NonFiniteCounts(
                self.nan, self.positive_infinity + 1, self.negative_infinity
            )
        return NonFiniteCounts(
            self.nan, self.positive_infinity, self.negative_infinity + 1
        )


@_equation("EQ-STAT-STREAM-009")
def _check_policy(policy: object) -> str:
    """Validate a non-finite policy name.

    Args:
        policy: ``"raise"`` or ``"count"``.

    Returns:
        The validated name.

    Raises:
        TypeError: If ``policy`` is not a string.
        ValueError: If ``policy`` is not one of the two names.

    References:
        [EQ-STAT-STREAM-009]. No equation is evaluated.

    """
    if not isinstance(policy, str):
        raise TypeError("nonfinite must be a string")
    if policy not in _NONFINITE_POLICIES:
        raise ValueError("nonfinite must be 'raise' or 'count'")
    return policy


@_equation("EQ-STAT-STREAM-009")
def _real_or_nonfinite(value: object, *, name: str) -> float:
    """Return a real number as a float, letting NaN and infinities through.

    Args:
        value: Candidate real number; booleans are rejected.
        name: Parameter name used in an error message.

    Returns:
        The value as a ``float``, possibly NaN or infinite.

    Raises:
        TypeError: If ``value`` is not a real number.

    References:
        [EQ-STAT-STREAM-009]. No equation is evaluated.

    """
    if type(value) is float:
        return value
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    return float(value)


_POLICY_DEFAULTS: dict[str, object] = {
    "_policy": "raise",
    "_excluded": NonFiniteCounts(),
}
# A state written before the extremes were tracked does not know them.
_EXTREME_DEFAULTS: dict[str, object] = {"_min": None, "_max": None}


@_equation("EQ-STAT-STREAM-009")
def _restore_slots(
    obj: object, state: object, defaults: Mapping[str, object] | None = None
) -> None:
    """Restore slot attributes from a pickled or copied state.

    Accepts the default state of a class with ``__slots__`` (a pair of an
    optional ``__dict__`` and a slot mapping) or a plain mapping. The two
    attributes added with the non-finite policy are filled with their
    defaults (``"raise"`` and no exclusions) when an older pickle lacks them;
    ``defaults`` replaces that table for a class that needs other defaults.

    Args:
        obj: Instance being restored.
        state: State produced by ``__reduce_ex__``.
        defaults: Optional slot defaults for attributes the state lacks.

    Raises:
        TypeError: If the state has an unknown form.

    References:
        [EQ-STAT-STREAM-009]. No equation is evaluated.

    """
    merged: dict[str, object] = {}
    if isinstance(state, tuple) and len(state) == 2:
        for part in state:
            if part:
                merged.update(part)
    elif isinstance(state, dict):
        merged.update(state)
    else:
        raise TypeError("unsupported accumulator state")
    for name, default in (_POLICY_DEFAULTS if defaults is None else defaults).items():
        merged.setdefault(name, default)
    for name, value in merged.items():
        object.__setattr__(obj, name, value)


@_equation("EQ-STAT-STREAM-010")
def _smaller(a: float, b: float) -> float:
    """Return the smaller of two doubles, with ``-0.0`` below ``+0.0``.

    The signed-zero order makes ``min`` independent of the order of its
    arguments, so a merge of extremes is exact and commutative to the bit.

    Args:
        a: First double (not NaN).
        b: Second double (not NaN).

    Returns:
        The smaller value.

    Equation:
        [EQ-STAT-STREAM-010].

    References:
        [EQ-STAT-STREAM-010].

    """
    if a < b:
        return a
    if b < a:
        return b
    return a if math.copysign(1.0, a) < math.copysign(1.0, b) else b


@_equation("EQ-STAT-STREAM-010")
def _larger(a: float, b: float) -> float:
    """Return the larger of two doubles, with ``+0.0`` above ``-0.0``.

    Args:
        a: First double (not NaN).
        b: Second double (not NaN).

    Returns:
        The larger value.

    Equation:
        [EQ-STAT-STREAM-010].

    References:
        [EQ-STAT-STREAM-010].

    """
    if a > b:
        return a
    if b > a:
        return b
    return a if math.copysign(1.0, a) > math.copysign(1.0, b) else b


@_equation("EQ-STAT-STREAM-012")
def _excluded_state(counts: NonFiniteCounts) -> dict[str, int]:
    """Return the three exclusion counts as plain JSON data.

    Args:
        counts: Exclusion counts of an accumulator.

    Returns:
        Mapping with the keys ``nan``, ``positive_infinity`` and
        ``negative_infinity``.

    References:
        [EQ-STAT-STREAM-012]. No mathematical equation is evaluated.

    """
    return {
        "nan": counts.nan,
        "positive_infinity": counts.positive_infinity,
        "negative_infinity": counts.negative_infinity,
    }


@_equation("EQ-STAT-STREAM-012")
def _read_excluded(reader: StateReader, name: str) -> NonFiniteCounts:
    """Read the exclusion counts written by :func:`_excluded_state`.

    Args:
        reader: Reader of the enclosing state.
        name: Field that holds the counts.

    Returns:
        The counts.

    Raises:
        AccumulatorStateError: If the field is not a mapping of three
            non-negative integers.

    References:
        [EQ-STAT-STREAM-012]. No mathematical equation is evaluated.

    """
    inner = reader.section(name, ("nan", "positive_infinity", "negative_infinity"))
    return NonFiniteCounts(
        inner.integer("nan"),
        inner.integer("positive_infinity"),
        inner.integer("negative_infinity"),
    )


_SUBNORMAL_UNIT = 2.0**-1074
_SQRT_SUBNORMAL_UNIT = math.sqrt(_SUBNORMAL_UNIT)


@_equation("EQ-STAT-STREAM-012")
def _rounding_floor(count: int) -> float:
    """Return the absolute slack that subnormal rounding can add to a sum.

    Every push or merge adds a few half-units of the spacing ``2**-1074`` of
    the smallest doubles to a second moment or a co-moment, however small it
    is, so a relational check of a state that holds such values needs this
    absolute term besides its relative slack. The value ``16 n 2**-1074`` is
    about four times the largest error a push or merge was observed to add
    (about four units), per observation.

    Args:
        count: Number of observations behind the sums.

    Returns:
        ``16 * count * 2**-1074``.

    References:
        [EQ-STAT-STREAM-012]. No mathematical equation is evaluated.

    """
    return 16.0 * count * _SUBNORMAL_UNIT


@_equation("EQ-STAT-STREAM-012")
def _plus_zero(value: float) -> bool:
    """Return whether a double is ``+0.0`` (not ``-0.0``).

    A fresh or one-observation accumulator holds ``+0.0`` in its zero fields;
    ``-0.0`` cannot come from pushes and merges.

    Args:
        value: A double.

    Returns:
        ``True`` for positive zero.

    References:
        [EQ-STAT-STREAM-012]. No mathematical equation is evaluated.

    """
    return value == 0.0 and math.copysign(1.0, value) > 0.0


@_equation("EQ-STAT-STREAM-012")
def _same(a: float, b: float) -> bool:
    """Return whether two doubles are equal, two NaNs counting as equal.

    Args:
        a: First double.
        b: Second double.

    Returns:
        ``True`` if ``a == b`` or both are NaN.

    References:
        [EQ-STAT-STREAM-012]. No mathematical equation is evaluated.

    """
    return a == b or (a != a and b != b)


@_equation("EQ-STAT-STREAM-010")
@_equation("EQ-STAT-STREAM-012")
def _check_extreme_pair(
    reader: StateReader,
    count: int,
    shift: float,
    mean: float,
    m2: float,
    low: float,
    high: float,
    where: str,
) -> None:
    """Check a saved minimum and maximum against the saved moments.

    The first observation ``shift`` lies between the extremes; one
    observation makes all three equal; the mean lies between them up to
    rounding; and the second central sum cannot exceed ``n (max - min)^2 / 4``
    (Popoviciu's bound on a variance). The slack is relative ``1e-6`` plus the
    absolute floor of :func:`_rounding_floor`, which matters for subnormal
    values. A mean or second sum that is not finite (an overflowed sum) is not
    compared.

    Args:
        reader: Reader used to build the error.
        count: Number of finite observations (positive).
        shift: First observation of the stream.
        mean: Mean in coordinates shifted by ``shift``.
        m2: Second central sum.
        low: Saved minimum.
        high: Saved maximum.
        where: Text appended to messages, for example a coordinate.

    Raises:
        AccumulatorStateError: If a relation fails.

    Equation:
        [EQ-STAT-STREAM-010], [EQ-STAT-STREAM-012].

    References:
        [EQ-STAT-STREAM-012].

    """
    if low > high:
        raise reader.refuse(
            "minimum", f"must not exceed the maximum {high!r}, got {low!r}{where}"
        )
    if shift < low:
        raise reader.refuse(
            "minimum", f"is above the first observation {shift!r}: {low!r}{where}"
        )
    if shift > high:
        raise reader.refuse(
            "maximum", f"is below the first observation {shift!r}: {high!r}{where}"
        )
    if count == 1 and (low != shift or high != shift):
        raise reader.refuse(
            "minimum", f"and maximum must equal the single observation{where}"
        )
    spread = high - low
    floor = _rounding_floor(count)
    slack = 1e-6 * spread + 1e-15 * max(abs(low), abs(high)) + floor
    location = shift + mean
    if math.isfinite(location) and not low - slack <= location <= high + slack:
        raise reader.refuse(
            "mean", f"{location!r} lies outside [minimum, maximum]{where}"
        )
    half = 0.5 * spread
    if math.isfinite(m2) and m2 > count * half * half * (1.0 + 1e-6) + floor:
        raise reader.refuse(
            "m2", f"exceeds n (maximum - minimum)^2 / 4, which the data allow{where}"
        )


_MOMENTS_FIELDS = (
    "nonfinite_policy",
    "count",
    "shift",
    "mean",
    "m2",
    "m3",
    "m4",
    "minimum",
    "maximum",
    "excluded",
)


class RunningMoments:
    """Mergeable one-pass count, mean, variance, skewness, and kurtosis.

    Stores the count ``n``, the mean, and the central sums
    ``M_p = sum (x_i - mean)^p`` for ``p = 2, 3, 4``. Single observations use
    Welford's recurrence extended to the third and fourth moments; two
    accumulators combine by the pairwise formulas of Chan, Golub, and LeVeque
    and of Pébay [EQ-STAT-STREAM-001], [EQ-STAT-STREAM-002],
    [EQ-STAT-STREAM-003].

    Non-finite observations are refused by default (``nonfinite="raise"``).
    With ``nonfinite="count"`` a NaN or infinity is not added to any moment;
    it is recorded in :attr:`nonfinite_counts`, and :meth:`__repr__` and
    :meth:`require_no_exclusions` report it, so no excluded value is silent
    [EQ-STAT-STREAM-009].

    The exact minimum and maximum of the finite observations are kept as well
    (:attr:`minimum`, :attr:`maximum`) and merge exactly [EQ-STAT-STREAM-010].
    A pickle written before the extremes existed restores with the extremes
    unknown (:attr:`extremes_known` is false) and they stay unknown, because
    no later value can recover what the stream held before.

    Args:
        values: Optional initial observations.
        nonfinite: ``"raise"`` (default) or ``"count"``.

    References:
        [REF-WELFORD-1962], [REF-CHAN-GOLUB-LEVEQUE-1983], [REF-PEBAY-2008].

    """

    __slots__ = (
        "_count",
        "_shift",
        "_sexp",
        "_mean",
        "_m2",
        "_m3",
        "_m4",
        "_min",
        "_max",
        "_policy",
        "_excluded",
    )

    @_source("REF-WELFORD-1962", where=None, relation="background")
    @_equation("EQ-STAT-STREAM-009")
    def __init__(
        self, values: Iterable[float] = (), *, nonfinite: str = "raise"
    ) -> None:
        """Create an empty accumulator and optionally consume observations.

        Args:
            values: Optional initial observations.
            nonfinite: ``"raise"`` or ``"count"``; see the class description.

        Raises:
            TypeError: If an observation is not real or ``nonfinite`` is not a
                string.
            ValueError: If an observation is not finite under ``"raise"`` or
                ``nonfinite`` is not a known policy.

        References:
            [REF-WELFORD-1962], [EQ-STAT-STREAM-009]. No equation is evaluated.

        """
        self._policy = _check_policy(nonfinite)
        self._excluded = NonFiniteCounts()
        self._count = 0
        self._shift = 0.0
        self._sexp = 0
        self._mean = 0.0
        self._m2 = 0.0
        self._m3 = 0.0
        self._m4 = 0.0
        self._min: float | None = None
        self._max: float | None = None
        self.extend(values)

    @_equation("EQ-STAT-STREAM-001")
    @_equation("EQ-STAT-STREAM-003")
    @_equation("EQ-STAT-STREAM-009")
    @_equation("EQ-STAT-STREAM-010")
    @_source("REF-PEBAY-2008", where=None, relation="background")
    @_source("REF-WELFORD-1962", where=None, relation="background")
    @_scientific_method(
        "uncertis.running_moments.push", operation="stats.streaming.accumulate"
    )
    def push(self, value: float) -> None:
        """Add one observation in constant time and memory.

        Args:
            value: Real observation; finite unless the policy is ``"count"``.

        Raises:
            TypeError: If the value is not real.
            ValueError: If the value is not finite and the policy is ``"raise"``.

        Equation:
            [EQ-STAT-STREAM-001], [EQ-STAT-STREAM-003], [EQ-STAT-STREAM-009],
            [EQ-STAT-STREAM-010].

        References:
            [REF-WELFORD-1962], [REF-PEBAY-2008].

        """
        if self._policy == "raise":
            x = require_finite_real(value, name="value")
        else:
            x = _real_or_nonfinite(value, name="value")
            if not math.isfinite(x):
                self._excluded = self._excluded.with_value(x)
                return
        if self._count == 0:
            self._shift = x
            self._min = x
            self._max = x
        else:
            low, high = self._min, self._max
            if low is not None and high is not None:
                if x <= low:
                    self._min = _smaller(x, low)
                if x >= high:
                    self._max = _larger(x, high)
        n_a = self._count
        n = n_a + 1
        offset = x - self._shift
        if self._sexp or not -_MOMENT_FAST_LIMIT < offset < _MOMENT_FAST_LIMIT:
            delta = self._scaled_offset(x) - self._mean
        elif self._m2 == 0.0 and offset != 0.0 and abs(offset) < _MOMENT_SMALL_LIMIT:
            delta = self._scaled_offset(x) - self._mean
        else:
            delta = offset - self._mean
        delta_n = delta / n
        term = delta * delta_n * n_a
        self._m4 += (
            term * delta_n * delta_n * (n * n - 3 * n + 3)
            + 6.0 * delta_n * delta_n * self._m2
            - 4.0 * delta_n * self._m3
        )
        self._m3 += term * delta_n * (n - 2) - 3.0 * delta_n * self._m2
        self._m2 += term
        self._mean += delta_n
        self._count = n

    @_equation("EQ-STAT-STREAM-001")
    @_source("REF-WEST-1979", where=None, relation="background")
    def _scaled_offset(self, x: float) -> float:
        """Return ``(x - shift) / 2**sexp``, moving the scale first if needed.

        The central sums are kept divided by powers of two of the spread of
        the data (``m2`` by ``2**(2 sexp)``, ``m3`` by ``2**(3 sexp)``, ``m4``
        by ``2**(4 sexp)``), so that data near ``1e160`` or ``1e-160`` neither
        overflow nor underflow in the second to fourth powers. The exponent is
        chosen when the first nonzero offset arrives (zero if its binary
        exponent is within ``+-100``) and moved up when an offset exceeds the
        current scale by more than ``2**128``; scaling by a power of two is
        exact, so ordinary data give the same bits as without any scale.

        Args:
            x: New finite observation.

        Returns:
            The offset of ``x`` from the first observation in scaled units.

        References:
            [REF-WEST-1979], [EQ-STAT-STREAM-001]. No equation is evaluated.

        """
        offset = x - self._shift
        if math.isfinite(offset):
            exponent = math.frexp(offset)[1] if offset != 0.0 else self._sexp
        else:
            exponent = math.frexp(0.5 * x - 0.5 * self._shift)[1] + 1
        if offset != 0.0:
            if self._m2 == 0.0:
                target = exponent if abs(exponent) > _MOMENT_KEEP_LIMIT else 0
                if target != self._sexp:
                    self._rebase(target)
            elif exponent - self._sexp > _MOMENT_REBASE_LIMIT:
                self._rebase(exponent)
        return _scaled_difference(x, self._shift, self._sexp)

    @_source("REF-WEST-1979", where=None, relation="background")
    def _rebase(self, exponent: int) -> None:
        """Re-express the mean offset and central sums at scale ``2**exponent``.

        Terms that become negligible against the new scale underflow, which
        is the correct limit of their contribution.

        Args:
            exponent: New binary scale of the offsets.

        References:
            [REF-WEST-1979]. No equation is evaluated.

        """
        shift = self._sexp - exponent
        self._mean = _rescale(self._mean, shift)
        self._m2 = _rescale(self._m2, 2 * shift)
        self._m3 = _rescale(self._m3, 3 * shift)
        self._m4 = _rescale(self._m4, 4 * shift)
        self._sexp = exponent

    @_equation("EQ-STAT-STREAM-001")
    @_source("REF-WELFORD-1962", where=None, relation="background")
    def extend(self, values: Iterable[float]) -> None:
        """Add every observation of an iterable, one at a time.

        Args:
            values: Real observations; may be a generator.

        Raises:
            TypeError: If an observation is not real.
            ValueError: If an observation is not finite and the policy is
                ``"raise"``.

        References:
            [REF-WELFORD-1962]. Applies [EQ-STAT-STREAM-001] per value.

        """
        for value in values:
            self.push(value)

    @_equation("EQ-STAT-STREAM-002")
    @_equation("EQ-STAT-STREAM-003")
    @_equation("EQ-STAT-STREAM-009")
    @_equation("EQ-STAT-STREAM-010")
    @_source("REF-CHAN-GOLUB-LEVEQUE-1983", where=None, relation="background")
    @_source("REF-PEBAY-2008", where=None, relation="background")
    @_scientific_method(
        "uncertis.running_moments.merge",
        operation="stats.streaming.combine_accumulators",
    )
    def merge(self, other: RunningMoments) -> RunningMoments:
        """Return the accumulator of the concatenated data of two accumulators.

        Neither operand is modified. The result equals a single pass over both
        chunks up to rounding, so the order of chunk combination is irrelevant
        in exact arithmetic.

        The exclusion counts add; both operands must use the same non-finite
        policy. The minimum and maximum are the minimum and maximum of the two
        operands' extremes, exactly; if either non-empty operand has unknown
        extremes, so does the result.

        Args:
            other: Accumulator summarizing a disjoint chunk.

        Returns:
            New combined accumulator.

        Raises:
            TypeError: If ``other`` is not a :class:`RunningMoments`.
            ValueError: If the two non-finite policies differ.

        Equation:
            [EQ-STAT-STREAM-002], [EQ-STAT-STREAM-003], [EQ-STAT-STREAM-009],
            [EQ-STAT-STREAM-010].

        References:
            [REF-CHAN-GOLUB-LEVEQUE-1983], [REF-PEBAY-2008].

        """
        if not isinstance(other, RunningMoments):
            raise TypeError("other must be a RunningMoments")
        if other._policy != self._policy:
            raise ValueError("cannot merge accumulators with different policies")
        result = RunningMoments(nonfinite=self._policy)
        result._excluded = self._excluded.plus(other._excluded)
        if other._count == 0:
            result._copy_from(self)
            return result
        if self._count == 0:
            result._copy_from(other)
            return result
        n_a, n_b = self._count, other._count
        n = n_a + n_b
        gap = other._shift - self._shift
        exponent = 0
        if (
            self._sexp
            or other._sexp
            or not -_MOMENT_FAST_LIMIT < gap < _MOMENT_FAST_LIMIT
            or (
                self._m2 == 0.0
                and other._m2 == 0.0
                and gap != 0.0
                and abs(gap) < _MOMENT_SMALL_LIMIT
            )
        ):
            exponent = self._merge_exponent(other)
        if exponent or self._sexp or other._sexp:
            shift_a, shift_b = self._sexp - exponent, other._sexp - exponent
            mean_a = _rescale(self._mean, shift_a)
            m2a = _rescale(self._m2, 2 * shift_a)
            m2b = _rescale(other._m2, 2 * shift_b)
            m3a = _rescale(self._m3, 3 * shift_a)
            m3b = _rescale(other._m3, 3 * shift_b)
            m4a = _rescale(self._m4, 4 * shift_a)
            m4b = _rescale(other._m4, 4 * shift_b)
            delta = (
                _scaled_difference(other._shift, self._shift, exponent)
                + _rescale(other._mean, shift_b)
            ) - mean_a
        else:
            mean_a = self._mean
            m2a, m2b = self._m2, other._m2
            m3a, m3b = self._m3, other._m3
            m4a, m4b = self._m4, other._m4
            other_mean = gap + other._mean
            delta = other_mean - self._mean
        delta_n = delta / n
        result._count = n
        result._shift = self._shift
        result._sexp = exponent
        result._mean = mean_a + delta_n * n_b
        result._m2 = m2a + m2b + delta * delta_n * n_a * n_b
        result._m3 = (
            m3a
            + m3b
            + delta * delta_n * delta_n * n_a * n_b * (n_a - n_b)
            + 3.0 * delta_n * (n_a * m2b - n_b * m2a)
        )
        result._m4 = (
            m4a
            + m4b
            + delta
            * delta_n
            * delta_n
            * delta_n
            * n_a
            * n_b
            * (n_a * n_a - n_a * n_b + n_b * n_b)
            + 6.0 * delta_n * delta_n * (n_a * n_a * m2b + n_b * n_b * m2a)
            + 4.0 * delta_n * (n_a * m3b - n_b * m3a)
        )
        if (
            self._min is not None
            and self._max is not None
            and other._min is not None
            and other._max is not None
        ):
            result._min = _smaller(self._min, other._min)
            result._max = _larger(self._max, other._max)
        return result

    @_source("REF-CHAN-GOLUB-LEVEQUE-1983", where=None, relation="background")
    def _merge_exponent(self, other: RunningMoments) -> int:
        """Return the binary scale at which two accumulators are combined.

        It is the larger of the scales of the sides that have any spread (a
        side whose observations are all equal has no scale), moved up to the
        exponent of the distance of the two first observations when that
        exceeds the scale by more than ``2**128``; when neither side has
        spread it is that distance if it is outside the ordinary range, else
        zero.

        Args:
            other: Second accumulator, both non-empty.

        Returns:
            The exponent of the merged accumulator.

        References:
            [REF-CHAN-GOLUB-LEVEQUE-1983]. No equation is evaluated.

        """
        gap = other._shift - self._shift
        if math.isfinite(gap):
            gap_exponent = math.frexp(gap)[1] if gap != 0.0 else None
        else:
            half = 0.5 * other._shift - 0.5 * self._shift
            gap_exponent = math.frexp(half)[1] + 1
        spread = [side._sexp for side in (self, other) if side._m2 != 0.0]
        if not spread:
            if gap_exponent is None or abs(gap_exponent) <= _MOMENT_KEEP_LIMIT:
                return 0
            return gap_exponent
        exponent = max(spread)
        if gap_exponent is not None and gap_exponent - exponent > _MOMENT_REBASE_LIMIT:
            exponent = gap_exponent
        return exponent

    @_source("REF-WELFORD-1962", where=None, relation="background")
    def _copy_from(self, other: RunningMoments) -> None:
        """Copy all state from another accumulator into this one.

        Args:
            other: Source accumulator.

        References:
            [REF-WELFORD-1962]. No equation is evaluated.

        """
        self._count = other._count
        self._shift = other._shift
        self._sexp = other._sexp
        self._mean = other._mean
        self._m2 = other._m2
        self._m3 = other._m3
        self._m4 = other._m4
        self._min = other._min
        self._max = other._max

    @property
    @_source("REF-WELFORD-1962", where=None, relation="background")
    def count(self) -> int:
        """Return the number of finite observations consumed.

        Excluded non-finite values are not included; see
        :attr:`nonfinite_counts`.

        Returns:
            Non-negative integer count.

        References:
            [REF-WELFORD-1962]. No equation is evaluated.

        """
        return self._count

    @property
    @_equation("EQ-STAT-STREAM-009")
    def nonfinite_policy(self) -> str:
        """Return the non-finite policy, ``"raise"`` or ``"count"``.

        Returns:
            The policy name.

        References:
            [EQ-STAT-STREAM-009]. No equation is evaluated.

        """
        return self._policy

    @property
    @_equation("EQ-STAT-STREAM-009")
    def nonfinite_counts(self) -> NonFiniteCounts:
        """Return the counts of the excluded non-finite values.

        Returns:
            Record of NaN, ``+inf`` and ``-inf`` counts (all zero under
            ``"raise"``).

        References:
            [EQ-STAT-STREAM-009]. No equation is evaluated.

        """
        return self._excluded

    @property
    @_equation("EQ-STAT-STREAM-009")
    def observed_count(self) -> int:
        """Return the finite count plus the excluded non-finite count.

        Returns:
            Number of values offered to the accumulator.

        References:
            [EQ-STAT-STREAM-009]. No equation is evaluated.

        """
        return self._count + self._excluded.total

    @property
    @_equation("EQ-STAT-STREAM-010")
    def extremes_known(self) -> bool:
        """Return whether the minimum and maximum are known.

        Returns:
            ``True`` for an empty accumulator and for every accumulator that
            was filled and merged by this version of the class; ``False`` if
            it was restored from a pickle written before the extremes existed
            (or merged with such an accumulator) and holds observations.

        Equation:
            [EQ-STAT-STREAM-010].

        References:
            [EQ-STAT-STREAM-010].

        """
        return self._count == 0 or self._min is not None

    @property
    @_equation("EQ-STAT-STREAM-010")
    def minimum(self) -> float:
        """Return the smallest finite observation consumed.

        Excluded non-finite values never enter it. The value is exact: it is
        one of the observations, and ``-0.0`` is below ``+0.0``.

        Returns:
            The minimum.

        Raises:
            ValueError: If no observation was consumed or the extremes are
                unknown (see :attr:`extremes_known`).

        Equation:
            [EQ-STAT-STREAM-010].

        References:
            [EQ-STAT-STREAM-010].

        """
        self._require(1)
        if self._min is None:
            raise ValueError("the extremes are unknown for this restored state")
        return self._min

    @property
    @_equation("EQ-STAT-STREAM-010")
    def maximum(self) -> float:
        """Return the largest finite observation consumed.

        Returns:
            The maximum.

        Raises:
            ValueError: If no observation was consumed or the extremes are
                unknown (see :attr:`extremes_known`).

        Equation:
            [EQ-STAT-STREAM-010].

        References:
            [EQ-STAT-STREAM-010].

        """
        self._require(1)
        if self._max is None:
            raise ValueError("the extremes are unknown for this restored state")
        return self._max

    @_equation("EQ-STAT-STREAM-009")
    def require_no_exclusions(self) -> None:
        """Raise if any non-finite value was excluded.

        Raises:
            ValueError: If at least one value was excluded.

        References:
            [EQ-STAT-STREAM-009]. No equation is evaluated.

        """
        if self._excluded.total:
            raise ValueError(
                f"{self._excluded.total} non-finite value(s) were excluded"
            )

    @_source(
        "REF-UNCERTIS-VALIDATION",
        where="docs/references.md#ref-uncertis-validation",
        relation="background",
    )
    def _require(self, minimum: int) -> None:
        """Raise when fewer than ``minimum`` observations were consumed.

        Args:
            minimum: Required number of observations.

        Raises:
            ValueError: If the count is below ``minimum``.

        References:
            Project validation policy [REF-UNCERTIS-VALIDATION].
            No equation is evaluated.

        """
        if self._count < minimum:
            raise ValueError(
                f"at least {minimum} observation(s) required, have {self._count}"
            )

    @property
    @_equation("EQ-STAT-STREAM-001")
    @_source("REF-WELFORD-1962", where=None, relation="background")
    def mean(self) -> float:
        """Return the arithmetic mean of the consumed observations.

        Returns:
            Sample mean, which lies between :attr:`minimum` and
            :attr:`maximum` when those are known (data in the subnormal range
            included).

        Raises:
            ValueError: If no observation was consumed.

        Equation:
            [EQ-STAT-STREAM-001].

        References:
            [REF-WELFORD-1962].

        """
        self._require(1)
        if not self._sexp:
            value = self._shift + self._mean
        else:
            value = self._shift + _rescale(self._mean, self._sexp)
            if not math.isfinite(value):
                value = 2.0 * (0.5 * self._shift + _rescale(self._mean, self._sexp - 1))
        if self._min is not None and self._max is not None:
            # The exact mean lies between two doubles of the data, and rounding
            # is monotone, so the correctly rounded mean does too; the scaled
            # offset can lose a subnormal bit that moves it outside.
            value = min(max(value, self._min), self._max)
        return value

    @property
    @_equation("EQ-STAT-STREAM-001")
    @_source("REF-WELFORD-1962", where=None, relation="background")
    def sum_of_squared_deviations(self) -> float:
        """Return the central sum ``M_2 = sum (x_i - mean)^2``.

        Returns:
            Non-negative second central sum.

        Raises:
            ValueError: If the sum exceeds the largest double (the data are
                finite but their squared deviations are not representable;
                :meth:`standard_deviation` still is).

        References:
            [REF-WELFORD-1962], [EQ-STAT-STREAM-001].

        """
        return self._unscaled_square(
            max(self._m2, 0.0), "the sum of squared deviations"
        )

    @_source("REF-WELFORD-1962", where=None, relation="background")
    def _unscaled_square(self, value: float, what: str) -> float:
        """Return a scaled second-order quantity in the units of the data.

        Args:
            value: Quantity in scaled units (``m2`` or ``m2 / (n - ddof)``).
            what: Name used in the error message.

        Returns:
            ``value * 2**(2 sexp)``.

        Raises:
            ValueError: If the result is infinite although ``value`` is not.

        References:
            [REF-WELFORD-1962]. No equation is evaluated.

        """
        if not self._sexp:
            return value
        result = _rescale(value, 2 * self._sexp)
        if math.isinf(result) and math.isfinite(value):
            raise ValueError(f"{what} exceeds the largest double")
        return result

    @_equation("EQ-STAT-002")
    @_equation("EQ-STAT-STREAM-001")
    @_source("REF-NIST-EDA", where="Section 1.3.5.2", relation="background")
    @_source("REF-WELFORD-1962", where=None, relation="background")
    def variance(self, *, ddof: int = 0) -> float:
        """Return ``M_2 / (n - ddof)`` as in :func:`statistics.variance`.

        Args:
            ddof: Delta degrees of freedom; ``1`` gives the unbiased estimator.

        Returns:
            Non-negative variance.

        Raises:
            TypeError: If ``ddof`` is not an integer.
            ValueError: If ``ddof`` is outside ``[0, n)``.

        Equation:
            [EQ-STAT-002], [EQ-STAT-STREAM-001].

        References:
            [REF-WELFORD-1962], [REF-NIST-EDA, Section 1.3.5.2].

        """
        self._require(1)
        checked = _check_ddof(ddof, self._count)
        return self._unscaled_square(
            max(self._m2, 0.0) / (self._count - checked), "the variance"
        )

    @_equation("EQ-STAT-003")
    @_source("REF-NIST-EDA", where="Section 1.3.5.2", relation="background")
    def standard_deviation(self, *, ddof: int = 0) -> float:
        """Return the square root of :meth:`variance`.

        Args:
            ddof: Delta degrees of freedom.

        Returns:
            Non-negative standard deviation.

        Equation:
            [EQ-STAT-003].

        References:
            [REF-NIST-EDA, Section 1.3.5.2].

        """
        self._require(1)
        checked = _check_ddof(ddof, self._count)
        scaled = math.sqrt(max(self._m2, 0.0) / (self._count - checked))
        return _rescale(scaled, self._sexp) if self._sexp else scaled

    @_equation("EQ-MC-SE-001")
    @_source("REF-ROBERT-CASELLA-2004", where="Chapters 3-4", relation="background")
    def standard_error(self) -> float:
        """Return the Monte Carlo standard error ``s / sqrt(n)`` with ``ddof=1``.

        Returns:
            Estimated standard deviation of the sample mean.

        Raises:
            ValueError: If fewer than two observations were consumed.

        Equation:
            [EQ-MC-SE-001].

        References:
            [REF-ROBERT-CASELLA-2004, Chapters 3-4].

        """
        self._require(2)
        scaled = math.sqrt(max(self._m2, 0.0) / (self._count - 1) / self._count)
        return _rescale(scaled, self._sexp) if self._sexp else scaled

    @_equation("EQ-STAT-STREAM-007")
    @_source("REF-ROBERT-CASELLA-2004", where="Chapters 3-4", relation="background")
    def relative_standard_error(self) -> float:
        """Return ``standard_error / |mean|`` (infinite when the mean is zero).

        Returns:
            Non-negative relative standard error or ``math.inf``.

        Equation:
            [EQ-STAT-STREAM-007].

        References:
            [REF-ROBERT-CASELLA-2004, Chapters 3-4].

        """
        center = abs(self.mean)
        error = self.standard_error()
        if center == 0.0:
            # A zero mean makes a relative error meaningless, even when every
            # observation is zero.
            return math.inf
        return error / center

    @_equation("EQ-STAT-SHAPE-001")
    @_equation("EQ-STAT-STREAM-003")
    @_source("REF-JOANES-GILL-1998", where=None, relation="background")
    @_source("REF-PEBAY-2008", where=None, relation="background")
    def skewness(self) -> float:
        """Return the moment skewness ``g1 = sqrt(n) M_3 / M_2^(3/2)``.

        Matches :func:`uncertis.stats.descriptive.skewness` (biased moment ratio).

        Returns:
            Sample skewness.

        Raises:
            ValueError: If fewer than two values or zero variance.

        Equation:
            [EQ-STAT-SHAPE-001], [EQ-STAT-STREAM-003].

        References:
            [REF-JOANES-GILL-1998], [REF-PEBAY-2008].

        """
        self._require(2)
        if self._m2 <= 0.0:
            raise ValueError("skewness is undefined for zero variance")
        return float(math.sqrt(self._count) * self._m3 / self._m2**1.5)

    @_equation("EQ-STAT-SHAPE-001")
    @_equation("EQ-STAT-STREAM-003")
    @_source("REF-JOANES-GILL-1998", where=None, relation="background")
    @_source("REF-PEBAY-2008", where=None, relation="background")
    def excess_kurtosis(self) -> float:
        """Return the moment excess kurtosis ``g2 = n M_4 / M_2^2 - 3``.

        Matches :func:`uncertis.stats.descriptive.excess_kurtosis`.

        Returns:
            Sample excess kurtosis.

        Raises:
            ValueError: If fewer than two values or zero variance.

        Equation:
            [EQ-STAT-SHAPE-001], [EQ-STAT-STREAM-003].

        References:
            [REF-JOANES-GILL-1998], [REF-PEBAY-2008].

        """
        self._require(2)
        if self._m2 <= 0.0:
            raise ValueError("kurtosis is undefined for zero variance")
        return self._count * self._m4 / (self._m2 * self._m2) - 3.0

    @_equation("EQ-STAT-STREAM-009")
    @_equation("EQ-STAT-STREAM-010")
    def __setstate__(self, state: object) -> None:
        """Restore the state, defaulting the fields an older pickle lacks.

        Args:
            state: State from pickling or copying; a state written before the
                policy existed gets ``"raise"`` and no exclusions, and one
                written before the extremes existed gets unknown extremes.

        References:
            [EQ-STAT-STREAM-009], [EQ-STAT-STREAM-010]. No equation is
            evaluated.

        """
        _restore_slots(
            self, state, {**_POLICY_DEFAULTS, **_EXTREME_DEFAULTS, "_sexp": 0}
        )

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model: object.__repr__",
        review="locator_checked",
        relation="background",
        note="Python special-method protocol for this definition.",
    )
    def __repr__(self) -> str:
        """Return a compact description of the accumulator state.

        Returns:
            Readable representation.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        tail = ""
        if self._excluded.total:
            tail = f", nonfinite_excluded={self._excluded.total}"
        if self._count == 0:
            return f"RunningMoments(count=0{tail})"
        return f"RunningMoments(count={self._count}, mean={self.mean!r}{tail})"

    @_equation("EQ-STAT-STREAM-012")
    def to_state(self) -> dict[str, object]:
        """Return the state as plain JSON data (no pickle).

        Floats are the exact strings of :meth:`float.hex`; the extremes are
        ``None`` when the accumulator is empty or their values are unknown.

        Returns:
            Mapping with ``schema_version``, ``type``, ``nonfinite_policy``,
            ``count``, ``shift``, ``mean``, ``m2``, ``m3``, ``m4``,
            ``minimum``, ``maximum`` and ``excluded``. Data of extreme
            magnitude (first spread outside ``2**+-100``) are kept divided by a
            power of two, ``mean``, ``m2``, ``m3`` and ``m4`` are then written
            in those scaled units and the integer ``scale_exponent`` is added
            (``m2`` is divided by ``2**(2 scale_exponent)``, ``m3`` by
            ``2**(3 scale_exponent)``, ``m4`` by ``2**(4 scale_exponent)``,
            ``mean`` by ``2**scale_exponent``); without the field the exponent
            is zero, so states written before it existed read as before.

        Equation:
            [EQ-STAT-STREAM-012].

        References:
            [EQ-STAT-STREAM-012].

        """
        state: dict[str, object] = {
            "schema_version": ACCUMULATOR_STATE_VERSION,
            "type": "RunningMoments",
            "nonfinite_policy": self._policy,
            "count": self._count,
            "shift": encode_float(self._shift),
            "mean": encode_float(self._mean),
            "m2": encode_float(self._m2),
            "m3": encode_float(self._m3),
            "m4": encode_float(self._m4),
            "minimum": None if self._min is None else encode_float(self._min),
            "maximum": None if self._max is None else encode_float(self._max),
            "excluded": _excluded_state(self._excluded),
        }
        if self._sexp:
            state["scale_exponent"] = self._sexp
        return state

    @classmethod
    @_equation("EQ-STAT-STREAM-012")
    def from_state(cls, state: object) -> RunningMoments:
        """Rebuild an accumulator from :meth:`to_state` output.

        The restored accumulator has the bits of the saved one, so updating it
        gives the same bits as updating an accumulator that was never saved.

        Args:
            state: Mapping from :meth:`to_state`, possibly passed through
                :func:`json.dumps` and :func:`json.loads`.

        Returns:
            The accumulator.

        Raises:
            AccumulatorStateError: If the state has the wrong type tag,
                version, field set, field type or value, or cannot come from
                pushes and merges (a negative count or second central sum, a
                non-zero moment of an empty accumulator, a minimum above the
                first observation or the maximum, a mean outside the extremes,
                a second central sum above the bound the extremes allow, a
                fourth central sum that is negative or below ``m2^2 / n``,
                signed zeros, a count above ``2**63``, exclusions under the
                policy ``"raise"``). ``"inf"``, ``"-inf"`` and ``"nan"`` are
                accepted for ``mean``, ``m2``, ``m3`` and ``m4``, which pushes
                and merges can overflow.

        Equation:
            [EQ-STAT-STREAM-012].

        References:
            [EQ-STAT-STREAM-012].

        """
        state, extras = _split_optional(state, ("scale_exponent",))
        reader = StateReader(state, _MOMENTS_FIELDS, type_name="RunningMoments")
        exponent = _optional_exponent(reader, extras, "scale_exponent")
        policy = reader.text("nonfinite_policy", _NONFINITE_POLICIES)
        count = reader.integer("count")
        shift = reader.real("shift")
        mean = reader.real("mean", allow_nonfinite=True)
        m2 = reader.real("m2", allow_nonfinite=True)
        m3 = reader.real("m3", allow_nonfinite=True)
        m4 = reader.real("m4", allow_nonfinite=True)
        low = reader.maybe_real("minimum")
        high = reader.maybe_real("maximum")
        excluded = _read_excluded(reader, "excluded")
        if policy == "raise" and excluded.total:
            raise reader.refuse("excluded", "must be zero under the policy 'raise'")
        if (low is None) != (high is None):
            raise reader.refuse(
                "minimum" if low is None else "maximum",
                "is null but the other extreme is not: both or neither",
            )
        if count == 0:
            for name, value in (
                ("shift", shift),
                ("mean", mean),
                ("m2", m2),
                ("m3", m3),
                ("m4", m4),
            ):
                if not _plus_zero(value):
                    raise reader.refuse(
                        name, f"must be +0.0 for an empty accumulator, got {value!r}"
                    )
            if low is not None:
                raise reader.refuse("minimum", "must be null for an empty accumulator")
        else:
            if m2 < 0.0:
                raise reader.refuse("m2", f"must be non-negative, got {m2!r}")
            floor = _rounding_floor(count)
            if count > 1 and m4 < -floor:
                raise reader.refuse("m4", f"must be non-negative, got {m4!r}")
            if (
                count > 1
                and math.isfinite(m2)
                and math.isfinite(m4)
                and math.sqrt(max(count * m4, 0.0))
                + 4.0 * count * _SQRT_SUBNORMAL_UNIT
                + floor
                < m2 * (1.0 - 1e-6)
            ):
                raise reader.refuse(
                    "m4", f"must satisfy n m4 >= m2^2 (Cauchy-Schwarz), got {m4!r}"
                )
            if count == 1:
                for name, value in (
                    ("mean", mean),
                    ("m2", m2),
                    ("m3", m3),
                    ("m4", m4),
                ):
                    if not _plus_zero(value):
                        raise reader.refuse(
                            name, f"must be +0.0 after one observation, got {value!r}"
                        )
            if low is not None and high is not None:
                _check_extreme_pair(
                    reader,
                    count,
                    _rescale(shift, -exponent),
                    mean,
                    m2,
                    _rescale(low, -exponent),
                    _rescale(high, -exponent),
                    "",
                )
        result = cls(nonfinite=policy)
        result._count = count
        result._shift = shift
        result._sexp = exponent
        result._mean = mean
        result._m2 = m2
        result._m3 = m3
        result._m4 = m4
        result._min = low
        result._max = high
        result._excluded = excluded
        return result


_WEIGHTED_FIELDS = (
    "nonfinite_policy",
    "count",
    "shift",
    "total_weight",
    "total_squared_weight",
    "mean",
    "s",
    "excluded",
)

_WEIGHT_SCALE_FIELDS = (
    "weight_exponent",
    "scaled_total_weight",
    "scaled_squared_weight",
    "scaled_s",
)

_PAIR_FIELD = ("scaled_pair_weight",)
_CANCELLATION_LIMIT = 1e-3

_WEIGHT_KEEP_LIMIT = 256
_WEIGHT_REBASE_LIMIT = 400


@_source("REF-WEST-1979", where=None, relation="background")
def _weight_base_exponent(weight: float) -> int:
    """Return the power-of-two exponent that normalises a weight scale.

    Weights of ordinary size (binary exponent within ``+-256``) need no
    rescaling and give ``0``; larger or smaller magnitudes give their own
    exponent, so that squares and sums of squares of the rescaled weights
    cannot overflow or underflow.

    Args:
        weight: Positive finite weight (or a non-finite value, giving ``0``).

    Returns:
        The exponent ``e`` such that stored weights are ``w / 2**e``.

    References:
        [REF-WEST-1979]. No equation is evaluated.

    """
    exponent = math.frexp(weight)[1]
    return exponent if abs(exponent) > _WEIGHT_KEEP_LIMIT else 0


_MOMENT_FAST_LIMIT = 2.0**128
_MOMENT_SMALL_LIMIT = 2.0**-100
_MOMENT_KEEP_LIMIT = 100
_MOMENT_REBASE_LIMIT = 128
_MAX_STATE_EXPONENT = 4400


@_source("REF-WEST-1979", where=None, relation="background")
def _scaled_difference(a: float, b: float, exponent: int) -> float:
    """Return ``(a - b) / 2**exponent`` without overflowing the difference.

    Args:
        a: Minuend.
        b: Subtrahend.
        exponent: Binary scale.

    Returns:
        The scaled difference; an overflowing ``a - b`` is formed from halves.

    References:
        [REF-WEST-1979]. No equation is evaluated.

    """
    difference = a - b
    if math.isfinite(difference):
        return _rescale(difference, -exponent)
    return _rescale(0.5 * a - 0.5 * b, 1 - exponent)


@_equation("EQ-STAT-STREAM-012")
def _split_optional(
    state: object, names: Sequence[str]
) -> tuple[object, dict[str, object]]:
    """Separate optional fields from a saved state before the strict read.

    Args:
        state: The saved state; a non-mapping is returned unchanged.
        names: Optional field names.

    Returns:
        The state without those fields, and the fields that were present.

    References:
        [EQ-STAT-STREAM-012]. No equation is evaluated.

    """
    if not isinstance(state, Mapping):
        return state, {}
    extras = {name: state[name] for name in names if name in state}
    if not extras:
        return state, {}
    return {k: v for k, v in state.items() if k not in extras}, extras


@_equation("EQ-STAT-STREAM-012")
def _optional_exponent(
    reader: StateReader, extras: Mapping[str, object], name: str
) -> int:
    """Return an optional integer exponent field, zero when absent.

    Args:
        reader: Reader used to build the error.
        extras: Optional fields found by :func:`_split_optional`.
        name: Field name.

    Returns:
        The exponent.

    Raises:
        AccumulatorStateError: If the field is not an integer within
            ``+-4400``.

    References:
        [EQ-STAT-STREAM-012]. No equation is evaluated.

    """
    if name not in extras:
        return 0
    value = extras[name]
    if type(value) is not int:
        raise reader.refuse(
            name, f"must be an integer, got {type(value).__name__} {value!r}"
        )
    if abs(value) > _MAX_STATE_EXPONENT:
        raise reader.refuse(
            name, f"must be within +-{_MAX_STATE_EXPONENT}, got {value}"
        )
    return value


@_source("REF-WEST-1979", where=None, relation="background")
def _rescale(value: float, shift: int) -> float:
    """Return ``value * 2**shift``, saturating to a signed infinity.

    Args:
        value: Float to scale.
        shift: Binary exponent offset.

    Returns:
        The scaled value; overflow gives ``+-inf`` and underflow rounds as
        IEEE arithmetic does.

    References:
        [REF-WEST-1979]. No equation is evaluated.

    """
    try:
        return math.ldexp(value, shift)
    except OverflowError:
        return math.inf if value > 0.0 else -math.inf


@_source("REF-WEST-1979", where=None, relation="background")
def _recentred_mean(shift: float, mean: float, half_step: float) -> tuple[float, float]:
    """Return a shift and a zero offset for a mean whose offset overflows.

    The mean of finite data is finite, but its offset ``mean + step`` from the
    first observation ``shift`` can exceed the largest double (the first value
    near ``1.7e308``, the mean near ``-1.7e308``). The mean itself is then
    formed from halves and becomes the new shift with offset zero; the second
    central sum does not depend on the shift.

    Args:
        shift: Current shift.
        mean: Current offset of the mean from the shift.
        half_step: Half of the change of the offset (finite; the change
            itself may overflow).

    Returns:
        ``(new_shift, 0.0)``.

    Raises:
        ValueError: If the mean itself is not finite.

    References:
        [REF-WEST-1979]. No equation is evaluated.

    """
    absolute = 2.0 * ((0.5 * shift + 0.5 * mean) + half_step)
    if not math.isfinite(absolute):
        raise ValueError("the mean overflows the double range")
    return absolute, 0.0


@_source("REF-WEST-1979", where=None, relation="background")
def _pair_weight_from_sums(weight: float, weight_sq: float) -> float:
    """Return ``sum_{i<j} w_i w_j = (W^2 - V) / 2`` from the two totals.

    Used only for a state written before the pair sum was kept; the
    subtraction can cancel when one weight dominates, which is the defect the
    running sum avoids.

    Args:
        weight: Weight total ``W`` in the kept units.
        weight_sq: Squared-weight total ``V`` in the same units.

    Returns:
        The non-negative pair sum.

    References:
        [REF-WEST-1979]. No equation is evaluated.

    """
    return max(0.5 * (weight * weight - weight_sq), 0.0)


class WeightedRunningMoments:
    """Mergeable one-pass weighted mean and variance (West's algorithm).

    Stores the weight total ``W = sum w_i``, the squared-weight total
    ``V = sum w_i^2``, the pair sum ``P = sum_{i<j} w_i w_j`` (so that
    ``W^2 - V = 2 P``, accumulated as a sum of positive terms because the
    difference cancels when one weight dominates), the weighted mean, and
    ``S = sum w_i (x_i - mean)^2`` [EQ-STAT-STREAM-004]. Weights of extreme
    magnitude are kept internally divided by a power of two, so the mean,
    every variance convention except ``"frequency"`` (whose denominator
    ``W - 1`` has absolute units), and the effective sample size do not
    depend on a common factor of the weights; the public totals and
    :meth:`to_state` report the weights in the units supplied.

    Non-finite values or weights are refused by default
    (``nonfinite="raise"``). With ``nonfinite="count"`` a pair with a NaN or
    infinite value or weight is excluded as a whole and recorded in
    :attr:`nonfinite_counts` (by the value's kind if the value is non-finite,
    else by the weight's); a negative finite weight is still an error
    [EQ-STAT-STREAM-009].

    Args:
        pairs: Optional initial ``(value, weight)`` pairs.
        nonfinite: ``"raise"`` (default) or ``"count"``.

    References:
        [REF-WEST-1979], [REF-CHAN-GOLUB-LEVEQUE-1983].

    """

    __slots__ = (
        "_count",
        "_shift",
        "_weight",
        "_weight_sq",
        "_pairs",
        "_wexp",
        "_mean",
        "_s",
        "_policy",
        "_excluded",
    )

    @_source("REF-WEST-1979", where=None, relation="background")
    @_equation("EQ-STAT-STREAM-009")
    def __init__(
        self,
        pairs: Iterable[tuple[float, float]] = (),
        *,
        nonfinite: str = "raise",
    ) -> None:
        """Create an empty accumulator and optionally consume weighted values.

        Args:
            pairs: Optional initial ``(value, weight)`` pairs.
            nonfinite: ``"raise"`` or ``"count"``; see the class description.

        Raises:
            TypeError: If ``nonfinite`` is not a string.
            ValueError: If ``nonfinite`` is not a known policy.

        References:
            [REF-WEST-1979], [EQ-STAT-STREAM-009]. No equation is evaluated.

        """
        self._policy = _check_policy(nonfinite)
        self._excluded = NonFiniteCounts()
        self._count = 0
        self._shift = 0.0
        self._weight = 0.0
        self._weight_sq = 0.0
        self._pairs = 0.0
        self._wexp = 0
        self._mean = 0.0
        self._s = 0.0
        for value, weight in pairs:
            self.push(value, weight)

    @_equation("EQ-STAT-STREAM-004")
    @_equation("EQ-STAT-STREAM-009")
    @_source("REF-WEST-1979", where=None, relation="background")
    def push(self, value: float, weight: float = 1.0) -> None:
        """Add one observation with a non-negative weight.

        A zero weight increments :attr:`count` but leaves every moment unchanged.

        Args:
            value: Real observation; finite unless the policy is ``"count"``.
            weight: Non-negative weight; finite unless the policy is
                ``"count"``.

        Raises:
            TypeError: If an argument is not real.
            ValueError: If an argument is non-finite under ``"raise"`` or the
                weight is negative. A difference of values that overflows is
                formed from halves, and a mean whose offset from the first
                value overflows becomes the new reference, so ``(1.7e308, 1)``
                and ``(-1.7e308, 1)`` have the mean ``0``; their ``S`` exceeds
                the largest double, see :meth:`variance`.

        Equation:
            [EQ-STAT-STREAM-004], [EQ-STAT-STREAM-009].

        References:
            [REF-WEST-1979].

        """
        if self._policy == "raise":
            x = require_finite_real(value, name="value")
            w = require_non_negative_finite_real(weight, name="weight")
        else:
            x = _real_or_nonfinite(value, name="value")
            w = _real_or_nonfinite(weight, name="weight")
            if not math.isfinite(x) or not math.isfinite(w):
                self._excluded = self._excluded.with_value(
                    x if not math.isfinite(x) else w
                )
                return
            if w < 0.0:
                raise ValueError("weight must be non-negative")
        if w == 0.0:
            self._count += 1
            return
        if self._weight == 0.0:
            self._shift = x
            self._wexp = _weight_base_exponent(w)
        elif math.frexp(w)[1] - self._wexp > _WEIGHT_REBASE_LIMIT:
            self._rebase(_weight_base_exponent(w))
        w = math.ldexp(w, -self._wexp)
        old_weight = self._weight
        new_weight = old_weight + w
        delta = (x - self._shift) - self._mean
        r = delta * w / new_weight
        half_r = 0.5 * r
        if not (math.isfinite(delta) and math.isfinite(r)):
            half = (0.5 * x - 0.5 * self._shift) - 0.5 * self._mean
            half_r = half * (w / new_weight)
            delta = 2.0 * half
            r = 2.0 * half_r
        new_shift, new_mean = self._shift, self._mean + r
        if not math.isfinite(new_mean):
            new_shift, new_mean = _recentred_mean(self._shift, self._mean, half_r)
        self._count += 1
        self._shift, self._mean = new_shift, new_mean
        self._s += old_weight * delta * r
        self._weight = new_weight
        self._weight_sq += w * w
        self._pairs += w * old_weight

    @_source("REF-WEST-1979", where=None, relation="background")
    def _rebase(self, exponent: int) -> None:
        """Re-express the stored weight sums relative to ``2**exponent``.

        Terms that become negligible against the new scale underflow, which
        is the correct limit of their contribution.

        Args:
            exponent: New power-of-two reference for the weights.

        References:
            [REF-WEST-1979]. No equation is evaluated.

        """
        shift = self._wexp - exponent
        self._weight = _rescale(self._weight, shift)
        self._weight_sq = _rescale(self._weight_sq, 2 * shift)
        self._pairs = _rescale(self._pairs, 2 * shift)
        self._s = _rescale(self._s, shift)
        self._wexp = exponent

    @_equation("EQ-STAT-STREAM-004")
    @_equation("EQ-STAT-STREAM-009")
    @_source("REF-CHAN-GOLUB-LEVEQUE-1983", where=None, relation="background")
    @_source("REF-WEST-1979", where=None, relation="background")
    def merge(self, other: WeightedRunningMoments) -> WeightedRunningMoments:
        """Return the accumulator of the concatenated weighted data.

        The exclusion counts add; both operands must use the same non-finite
        policy.

        Args:
            other: Accumulator summarizing a disjoint chunk.

        Returns:
            New combined accumulator; operands are unchanged.

        Raises:
            TypeError: If ``other`` is not a :class:`WeightedRunningMoments`.
            ValueError: If the two non-finite policies differ.

        Equation:
            [EQ-STAT-STREAM-004], [EQ-STAT-STREAM-009].

        References:
            [REF-WEST-1979], [REF-CHAN-GOLUB-LEVEQUE-1983].

        """
        if not isinstance(other, WeightedRunningMoments):
            raise TypeError("other must be a WeightedRunningMoments")
        if other._policy != self._policy:
            raise ValueError("cannot merge accumulators with different policies")
        result = WeightedRunningMoments(nonfinite=self._policy)
        result._excluded = self._excluded.plus(other._excluded)
        source = None
        if other._weight == 0.0:
            source = self
        elif self._weight == 0.0:
            source = other
        if source is not None:
            result._shift = source._shift
            result._weight = source._weight
            result._weight_sq = source._weight_sq
            result._pairs = source._pairs
            result._wexp = source._wexp
            result._mean = source._mean
            result._s = source._s
            result._count = self._count + other._count
            return result
        exponent = max(self._wexp, other._wexp)
        shift_a = self._wexp - exponent
        shift_b = other._wexp - exponent
        w_a = _rescale(self._weight, shift_a)
        w_b = _rescale(other._weight, shift_b)
        total = w_a + w_b
        delta = ((other._shift - self._shift) + other._mean) - self._mean
        step = delta * w_b / total
        half_step = 0.5 * step
        if not (math.isfinite(delta) and math.isfinite(step)):
            half = (0.5 * other._shift - 0.5 * self._shift) + (
                0.5 * other._mean - 0.5 * self._mean
            )
            delta = 2.0 * half
            half_step = half * (w_b / total)
            step = 2.0 * half_step
        new_shift, shifted_mean = self._shift, self._mean + step
        if not math.isfinite(shifted_mean):
            new_shift, shifted_mean = _recentred_mean(
                self._shift, self._mean, half_step
            )
        result._count = self._count + other._count
        result._shift = new_shift
        result._wexp = exponent
        result._weight = total
        result._weight_sq = _rescale(self._weight_sq, 2 * shift_a) + _rescale(
            other._weight_sq, 2 * shift_b
        )
        result._pairs = (
            _rescale(self._pairs, 2 * shift_a)
            + _rescale(other._pairs, 2 * shift_b)
            + w_a * w_b
        )
        result._mean = shifted_mean
        result._s = (
            _rescale(self._s, shift_a)
            + _rescale(other._s, shift_b)
            + delta * delta * w_a * w_b / total
        )
        return result

    @property
    @_source("REF-WEST-1979", where=None, relation="background")
    def count(self) -> int:
        """Return the number of pushed observations, zero weights included.

        Pairs excluded as non-finite are not included; see
        :attr:`nonfinite_counts`.

        Returns:
            Non-negative integer count.

        References:
            [REF-WEST-1979]. No equation is evaluated.

        """
        return self._count

    @property
    @_equation("EQ-STAT-STREAM-009")
    def nonfinite_policy(self) -> str:
        """Return the non-finite policy, ``"raise"`` or ``"count"``.

        Returns:
            The policy name.

        References:
            [EQ-STAT-STREAM-009]. No equation is evaluated.

        """
        return self._policy

    @property
    @_equation("EQ-STAT-STREAM-009")
    def nonfinite_counts(self) -> NonFiniteCounts:
        """Return the counts of the pairs excluded as non-finite.

        Returns:
            Record of NaN, ``+inf`` and ``-inf`` counts (all zero under
            ``"raise"``).

        References:
            [EQ-STAT-STREAM-009]. No equation is evaluated.

        """
        return self._excluded

    @_equation("EQ-STAT-STREAM-009")
    def require_no_exclusions(self) -> None:
        """Raise if any pair was excluded as non-finite.

        Raises:
            ValueError: If at least one pair was excluded.

        References:
            [EQ-STAT-STREAM-009]. No equation is evaluated.

        """
        if self._excluded.total:
            raise ValueError(f"{self._excluded.total} non-finite pair(s) were excluded")

    @property
    @_equation("EQ-STAT-STREAM-009")
    def observed_count(self) -> int:
        """Return the pushed count plus the number of excluded pairs.

        Returns:
            Number of pairs offered to the accumulator.

        References:
            [EQ-STAT-STREAM-009]. No equation is evaluated.

        """
        return self._count + self._excluded.total

    @_equation("EQ-STAT-STREAM-009")
    def __setstate__(self, state: object) -> None:
        """Restore the state, defaulting the non-finite policy fields.

        Args:
            state: State from pickling or copying; a state written before the
                policy existed gets ``"raise"`` and no exclusions.

        References:
            [EQ-STAT-STREAM-009]. No equation is evaluated.

        """
        _restore_slots(
            self, state, {**_POLICY_DEFAULTS, "_wexp": 0, "_pairs": math.nan}
        )
        if math.isnan(self._pairs):
            self._pairs = _pair_weight_from_sums(self._weight, self._weight_sq)

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model: object.__repr__",
        review="locator_checked",
        relation="background",
        note="Python special-method protocol for this definition.",
    )
    def __repr__(self) -> str:
        """Return a compact description of the accumulator state.

        Returns:
            Readable representation; it names the number of excluded
            non-finite pairs when there are any.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        tail = ""
        if self._excluded.total:
            tail = f", nonfinite_excluded={self._excluded.total}"
        if self._weight == 0.0:
            return f"WeightedRunningMoments(count={self._count}{tail})"
        return (
            f"WeightedRunningMoments(count={self._count}, "
            f"total_weight={self.total_weight!r}, mean={self.mean!r}{tail})"
        )

    @_equation("EQ-STAT-STREAM-012")
    @_scientific_method(
        "uncertis.weighted_running_moments.to_state",
        operation="core.persistence.state_snapshot",
    )
    def to_state(self) -> dict[str, object]:
        """Return the state as plain JSON data (no pickle).

        Returns:
            Mapping with ``schema_version``, ``type``, ``nonfinite_policy``,
            ``count``, ``shift``, ``total_weight``, ``total_squared_weight``,
            ``mean``, ``s`` and ``excluded``; floats are exact hexadecimal
            strings. The weight sums are reported in the units of the pushed
            weights, which can leave the float range (a squared-weight total of
            weights near ``1e-170`` is below it, one near ``1e170`` above). When
            the accumulator keeps its weights divided by a power of two, the
            state also holds that integer ``weight_exponent`` and the sums as
            they are kept, ``scaled_total_weight``,
            ``scaled_squared_weight`` and ``scaled_s``, which restore the
            accumulator exactly; the four fields are written together or not
            at all, and a state without them (written before they existed, or
            with weights of ordinary size) is read as before. The pair sum is
            written as ``scaled_pair_weight`` (in the kept units, equal to the
            unscaled sum when there is no ``weight_exponent``) when the
            accumulator keeps scaled weights, or when ``(W^2 - V) / 2``
            would lose accuracy (the pair sum is below one thousandth of
            ``W^2 / 2``) and differs from it; a state without the field is
            read with the pair sum derived as ``(W^2 - V) / 2``, which is
            accurate except when one weight dominates, and a restored
            accumulator of comparable ordinary weights can differ from the
            saved one in the last bit of its reliability variance.

        Equation:
            [EQ-STAT-STREAM-012].

        References:
            [EQ-STAT-STREAM-012].

        """
        state: dict[str, object] = {
            "schema_version": ACCUMULATOR_STATE_VERSION,
            "type": "WeightedRunningMoments",
            "nonfinite_policy": self._policy,
            "count": self._count,
            "shift": encode_float(self._shift),
            "total_weight": encode_float(self.total_weight),
            "total_squared_weight": encode_float(
                _rescale(self._weight_sq, 2 * self._wexp)
            ),
            "mean": encode_float(self._mean),
            "s": encode_float(_rescale(self._s, self._wexp)),
            "excluded": _excluded_state(self._excluded),
        }
        derived = _pair_weight_from_sums(self._weight, self._weight_sq)
        if self._pairs != derived and (
            self._wexp != 0
            or 2.0 * self._pairs < _CANCELLATION_LIMIT * (self._weight * self._weight)
        ):
            state["scaled_pair_weight"] = encode_float(self._pairs)
        if self._wexp:
            state["weight_exponent"] = self._wexp
            state["scaled_total_weight"] = encode_float(self._weight)
            state["scaled_squared_weight"] = encode_float(self._weight_sq)
            state["scaled_s"] = encode_float(self._s)
        return state

    @classmethod
    @_equation("EQ-STAT-STREAM-012")
    def from_state(cls, state: object) -> WeightedRunningMoments:
        """Rebuild an accumulator from :meth:`to_state` output.

        Args:
            state: Mapping from :meth:`to_state`, possibly passed through
                :func:`json.dumps` and :func:`json.loads`.

        Returns:
            The accumulator, with the bits of the saved one.

        Raises:
            AccumulatorStateError: If the state has the wrong type tag,
                version, field set, field type or value, or cannot come from
                pushes and merges (a negative count, weight total or weighted
                sum of squares, non-zero moments with a zero weight total, a
                weight total with no observation, a sum of squared weights
                above the square of the total, a pair sum that is negative or
                disagrees with the two totals, signed zeros, a count above
                ``2**63``, exclusions under ``"raise"``). ``"inf"``, ``"-inf"``
                and ``"nan"`` are accepted for the weight total, the sum of
                squared weights, the mean and ``s``, which can overflow.

        Equation:
            [EQ-STAT-STREAM-012].

        References:
            [EQ-STAT-STREAM-012].

        """
        state, pair_extra = _split_optional(state, _PAIR_FIELD)
        state, extras = _split_optional(state, _WEIGHT_SCALE_FIELDS)
        reader = StateReader(
            state, _WEIGHTED_FIELDS, type_name="WeightedRunningMoments"
        )
        policy = reader.text("nonfinite_policy", _NONFINITE_POLICIES)
        count = reader.integer("count")
        shift = reader.real("shift")
        weight = reader.real("total_weight", allow_nonfinite=True)
        weight_sq = reader.real("total_squared_weight", allow_nonfinite=True)
        mean = reader.real("mean", allow_nonfinite=True)
        s = reader.real("s", allow_nonfinite=True)
        excluded = _read_excluded(reader, "excluded")
        if policy == "raise" and excluded.total:
            raise reader.refuse("excluded", "must be zero under the policy 'raise'")
        exponent = 0
        if extras:
            for name in _WEIGHT_SCALE_FIELDS:
                if name not in extras:
                    raise reader.refuse(
                        name, "is required when the other weight-scale fields are"
                    )
            exponent = _optional_exponent(reader, extras, "weight_exponent")
            scaled = (
                decode_float(
                    extras["scaled_total_weight"],
                    name="state['scaled_total_weight']",
                    allow_nonfinite=True,
                ),
                decode_float(
                    extras["scaled_squared_weight"],
                    name="state['scaled_squared_weight']",
                    allow_nonfinite=True,
                ),
                decode_float(
                    extras["scaled_s"],
                    name="state['scaled_s']",
                    allow_nonfinite=True,
                ),
            )
            for name, kept, written in zip(
                ("scaled_total_weight", "scaled_squared_weight", "scaled_s"),
                scaled,
                (weight, weight_sq, s),
                strict=True,
            ):
                factor = {"scaled_squared_weight": 2}.get(name, 1)
                if not _same(_rescale(kept, factor * exponent), written):
                    raise reader.refuse(
                        name, f"does not match the unscaled field, got {kept!r}"
                    )
            weight, weight_sq, s = scaled
        pairs: float | None = None
        if pair_extra:
            pairs = decode_float(
                pair_extra["scaled_pair_weight"],
                name="state['scaled_pair_weight']",
                allow_nonfinite=True,
            )
            if pairs < 0.0:
                raise reader.refuse(
                    "scaled_pair_weight", f"must be non-negative, got {pairs!r}"
                )
        for name, value in (
            ("total_weight", weight),
            ("total_squared_weight", weight_sq),
            ("s", s),
        ):
            if value < 0.0:
                raise reader.refuse(name, f"must be non-negative, got {value!r}")
        if weight == 0.0:
            for name, value in (
                ("shift", shift),
                ("total_squared_weight", weight_sq),
                ("mean", mean),
                ("s", s),
            ):
                if not _plus_zero(value):
                    raise reader.refuse(
                        name, f"must be +0.0 when total_weight is 0.0, got {value!r}"
                    )
            if pairs is not None and not _plus_zero(pairs):
                raise reader.refuse(
                    "scaled_pair_weight",
                    f"must be +0.0 when total_weight is 0.0, got {pairs!r}",
                )
        else:
            if count == 0:
                raise reader.refuse(
                    "count", "must be positive when total_weight is positive"
                )
            if (
                math.isfinite(weight)
                and math.isfinite(weight_sq)
                and weight_sq > weight * weight * (1.0 + 1e-6) + _rounding_floor(count)
            ):
                raise reader.refuse(
                    "total_squared_weight",
                    f"must not exceed total_weight squared, got {weight_sq!r}",
                )
            if (
                pairs is not None
                and math.isfinite(weight)
                and math.isfinite(weight_sq)
                and math.isfinite(pairs)
                and abs(weight * weight - weight_sq - 2.0 * pairs)
                > 1e-6 * weight * weight + _rounding_floor(count)
            ):
                raise reader.refuse(
                    "scaled_pair_weight",
                    "does not match total_weight and total_squared_weight, "
                    f"got {pairs!r}",
                )
        result = cls(nonfinite=policy)
        result._count = count
        result._shift = shift
        if extras:
            result._wexp = exponent
            result._weight = weight
            result._weight_sq = weight_sq
            result._s = s
        else:
            result._wexp = _weight_base_exponent(weight) if weight > 0.0 else 0
            result._weight = _rescale(weight, -result._wexp)
            result._weight_sq = _rescale(weight_sq, -2 * result._wexp)
            result._s = _rescale(s, -result._wexp)
        result._pairs = (
            _pair_weight_from_sums(result._weight, result._weight_sq)
            if pairs is None
            else (pairs if extras else _rescale(pairs, -2 * result._wexp))
        )
        result._mean = mean
        result._excluded = excluded
        return result

    @property
    @_equation("EQ-STAT-STREAM-004")
    @_source("REF-WEST-1979", where=None, relation="background")
    def total_weight(self) -> float:
        """Return ``W = sum w_i``.

        Returns:
            Non-negative weight total in the units of the pushed weights;
            ``inf`` if it exceeds the float range.

        References:
            [REF-WEST-1979], [EQ-STAT-STREAM-004].

        """
        return _rescale(self._weight, self._wexp)

    @property
    @_equation("EQ-STAT-STREAM-004")
    @_source("REF-WEST-1979", where=None, relation="background")
    def effective_sample_size(self) -> float:
        """Return the weight-based effective sample size ``W^2 / sum w_i^2``.

        Returns:
            Effective number of equally weighted observations.

        Raises:
            ValueError: If the total weight is zero.

        Equation:
            [EQ-STAT-STREAM-004].

        References:
            [REF-WEST-1979].

        """
        if self._weight == 0.0:
            raise ValueError("total weight must be positive")
        return self._weight * self._weight / self._weight_sq

    @property
    @_equation("EQ-STAT-STREAM-004")
    @_source("REF-WEST-1979", where=None, relation="background")
    def mean(self) -> float:
        """Return the weighted mean ``sum w_i x_i / W``.

        Returns:
            Weighted mean.

        Raises:
            ValueError: If the total weight is zero.

        Equation:
            [EQ-STAT-STREAM-004].

        References:
            [REF-WEST-1979].

        """
        if self._weight == 0.0:
            raise ValueError("total weight must be positive")
        return self._shift + self._mean

    @_equation("EQ-STAT-STREAM-004")
    @_source("REF-WEST-1979", where=None, relation="background")
    def variance(self, *, kind: str = "population") -> float:
        """Return a weighted variance under an explicit weight convention.

        ``"population"`` divides ``S`` by ``W``; ``"frequency"`` treats weights
        as repeat counts and divides by ``W - 1``; ``"reliability"`` treats
        weights as relative precisions and divides by ``W - sum w^2 / W``,
        which is unbiased for independent values with a common variance.
        The reliability denominator is ``W - V / W``; where that subtraction
        would cancel (the pair sum ``P = sum_{i<j} w_i w_j`` is below one
        thousandth of ``W^2 / 2``, because one weight dominates) it is formed
        as ``2 P / W`` instead, which has no cancellation. Population and
        reliability variances, like the mean and the effective
        sample size, are unchanged by a common factor of the weights;
        ``"frequency"`` is not, because its denominator ``W - 1`` is in
        absolute units.

        Args:
            kind: ``"population"``, ``"frequency"``, or ``"reliability"``.

        Returns:
            Non-negative weighted variance.

        Raises:
            ValueError: If ``kind`` is unknown, the denominator is not
                positive (for the reliability kind this holds only for a
                single observation with weight, or when all the weight is on
                one observation), or the variance exceeds the largest double
                (``S`` overflowed or the quotient does).

        Equation:
            [EQ-STAT-STREAM-004].

        References:
            [REF-WEST-1979].

        """
        if self._weight == 0.0:
            raise ValueError("total weight must be positive")
        if kind == "population":
            denominator = self._weight
        elif kind == "frequency":
            denominator = self._weight - _rescale(1.0, -self._wexp)
        elif kind == "reliability":
            denominator = self._weight - self._weight_sq / self._weight
            if 2.0 * self._pairs < _CANCELLATION_LIMIT * (self._weight * self._weight):
                denominator = 2.0 * self._pairs / self._weight
        else:
            raise ValueError("kind must be 'population', 'frequency', or 'reliability'")
        if denominator <= 0.0:
            raise ValueError(f"{kind} variance denominator is not positive")
        value = max(self._s, 0.0) / denominator
        if not math.isfinite(value):
            raise ValueError(
                f"the {kind} variance exceeds the largest double; rescale the values"
            )
        return value


class RunningCovariance:
    """Mergeable one-pass mean vector, covariance, and correlation matrix.

    Stores the count, the mean vector, and the co-moment matrix
    ``C_jk = sum (x_ij - mean_j)(x_ik - mean_k)`` [EQ-STAT-STREAM-002].
    Use ``dimension=2`` and push ``(x, y)`` pairs for a single covariance.
    The exact minimum and maximum of every coordinate are kept too
    (:attr:`minimum`, :attr:`maximum`) and merge exactly [EQ-STAT-STREAM-010];
    a pickle written before they existed restores with unknown extremes.

    Args:
        dimension: Positive vector length.

    References:
        [REF-WELFORD-1962], [REF-CHAN-GOLUB-LEVEQUE-1983], [REF-PEBAY-2008].

    """

    __slots__ = ("_dimension", "_count", "_shift", "_mean", "_comoment", "_min", "_max")

    @_source("REF-PEBAY-2008", where=None, relation="background")
    def __init__(self, dimension: int) -> None:
        """Create an empty accumulator for vectors of a fixed length.

        Args:
            dimension: Positive vector length.

        Raises:
            TypeError: If ``dimension`` is not an integer.
            ValueError: If ``dimension`` is not positive.

        References:
            [REF-PEBAY-2008]. No equation is evaluated.

        """
        checked = require_non_negative_integer(dimension, name="dimension")
        if checked == 0:
            raise ValueError("dimension must be positive")
        self._dimension = checked
        self._count = 0
        self._shift = [0.0] * checked
        self._mean = [0.0] * checked
        self._comoment = [[0.0] * checked for _ in range(checked)]
        self._min: list[float] | None = None
        self._max: list[float] | None = None

    @_equation("EQ-STAT-STREAM-001")
    @_equation("EQ-STAT-STREAM-002")
    @_source("REF-PEBAY-2008", where=None, relation="background")
    @_source("REF-WELFORD-1962", where=None, relation="background")
    @_scientific_method(
        "uncertis.running_covariance.push", operation="stats.streaming.accumulate"
    )
    def push(self, vector: Sequence[float]) -> None:
        """Add one observation vector.

        Args:
            vector: Finite real values of length :attr:`dimension`.

        Raises:
            TypeError: If an entry is not real.
            ValueError: If the length is wrong, an entry is not finite, or the
                offset of the vector from the running mean (or the new mean
                offset) overflows the double range; the accumulator is then
                unchanged.

        Equation:
            [EQ-STAT-STREAM-001], [EQ-STAT-STREAM-002].

        References:
            [REF-WELFORD-1962], [REF-PEBAY-2008].

        """
        if len(vector) != self._dimension:
            raise ValueError(f"vector must have length {self._dimension}")
        x = [
            require_finite_real(value, name=f"vector[{index}]")
            for index, value in enumerate(vector)
        ]
        n = self._count + 1
        shift = list(x) if self._count == 0 else self._shift
        delta = [x[j] - shift[j] - self._mean[j] for j in range(len(x))]
        if not all(
            math.isfinite(d) and math.isfinite(m + d / n)
            for d, m in zip(delta, self._mean, strict=True)
        ):
            raise ValueError(
                "the offset of the vector from the running mean overflows the "
                "double range; the accumulator is unchanged"
            )
        if self._count == 0:
            self._shift = list(x)
            self._min = list(x)
            self._max = list(x)
        else:
            low, high = self._min, self._max
            if low is not None and high is not None:
                for j, value in enumerate(x):
                    if value <= low[j]:
                        low[j] = _smaller(value, low[j])
                    if value >= high[j]:
                        high[j] = _larger(value, high[j])
        factor = (n - 1) / n
        comoment = self._comoment
        for j, d_j in enumerate(delta):
            self._mean[j] += d_j / n
            for k in range(j, len(delta)):
                increment = factor * (d_j * delta[k])
                comoment[j][k] += increment
                if k != j:
                    comoment[k][j] += increment
        self._count = n

    @_equation("EQ-STAT-STREAM-002")
    @_source("REF-WELFORD-1962", where=None, relation="background")
    def extend(self, vectors: Iterable[Sequence[float]]) -> None:
        """Add every vector of an iterable.

        Args:
            vectors: Observation vectors; may be a generator.

        References:
            [REF-WELFORD-1962]. Applies [EQ-STAT-STREAM-002] per vector.

        """
        for vector in vectors:
            self.push(vector)

    @_equation("EQ-STAT-STREAM-002")
    @_source("REF-CHAN-GOLUB-LEVEQUE-1983", where=None, relation="background")
    @_source("REF-PEBAY-2008", where=None, relation="background")
    @_scientific_method(
        "uncertis.running_covariance.merge",
        operation="stats.streaming.combine_accumulators",
    )
    def merge(self, other: RunningCovariance) -> RunningCovariance:
        """Return the accumulator of the concatenated vector data.

        Args:
            other: Accumulator of the same dimension for a disjoint chunk.

        Returns:
            New combined accumulator; operands are unchanged.

        Raises:
            TypeError: If ``other`` is not a :class:`RunningCovariance`.
            ValueError: If the dimensions differ, or the distance of the two
                mean vectors overflows the double range.

        Equation:
            [EQ-STAT-STREAM-002].

        References:
            [REF-CHAN-GOLUB-LEVEQUE-1983], [REF-PEBAY-2008].

        """
        if not isinstance(other, RunningCovariance):
            raise TypeError("other must be a RunningCovariance")
        if other._dimension != self._dimension:
            raise ValueError("dimensions differ")
        result = RunningCovariance(self._dimension)
        source = None
        if other._count == 0:
            source = self
        elif self._count == 0:
            source = other
        if source is not None:
            result._count = source._count
            result._shift = list(source._shift)
            result._mean = list(source._mean)
            result._comoment = [list(row) for row in source._comoment]
            result._min = None if source._min is None else list(source._min)
            result._max = None if source._max is None else list(source._max)
            return result
        n_a, n_b = self._count, other._count
        n = n_a + n_b
        delta = [
            (other._shift[j] - self._shift[j]) + other._mean[j] - self._mean[j]
            for j in range(self._dimension)
        ]
        weight = n_a * n_b / n
        merged_mean = [
            self._mean[j] + delta[j] * n_b / n for j in range(self._dimension)
        ]
        if not all(map(math.isfinite, delta + merged_mean)):
            raise ValueError(
                "the distance of the two mean vectors overflows the double range"
            )
        result._count = n
        result._shift = list(self._shift)
        result._mean = merged_mean
        result._comoment = [
            [
                self._comoment[j][k]
                + other._comoment[j][k]
                + weight * (delta[j] * delta[k])
                for k in range(self._dimension)
            ]
            for j in range(self._dimension)
        ]
        if (
            self._min is not None
            and self._max is not None
            and other._min is not None
            and other._max is not None
        ):
            result._min = [
                _smaller(a, b) for a, b in zip(self._min, other._min, strict=True)
            ]
            result._max = [
                _larger(a, b) for a, b in zip(self._max, other._max, strict=True)
            ]
        return result

    @property
    @_source("REF-PEBAY-2008", where=None, relation="background")
    def dimension(self) -> int:
        """Return the vector length.

        Returns:
            Positive integer dimension.

        References:
            [REF-PEBAY-2008]. No equation is evaluated.

        """
        return self._dimension

    @property
    @_source("REF-PEBAY-2008", where=None, relation="background")
    def count(self) -> int:
        """Return the number of vectors consumed.

        Returns:
            Non-negative integer count.

        References:
            [REF-PEBAY-2008]. No equation is evaluated.

        """
        return self._count

    @property
    @_equation("EQ-STAT-STREAM-001")
    @_source("REF-WELFORD-1962", where=None, relation="background")
    def mean(self) -> tuple[float, ...]:
        """Return the componentwise mean vector.

        Returns:
            Tuple of means.

        Raises:
            ValueError: If no vector was consumed.

        Equation:
            [EQ-STAT-STREAM-001].

        References:
            [REF-WELFORD-1962].

        """
        if self._count == 0:
            raise ValueError("at least 1 observation required, have 0")
        return tuple(s + m for s, m in zip(self._shift, self._mean, strict=True))

    @property
    @_equation("EQ-STAT-STREAM-010")
    def extremes_known(self) -> bool:
        """Return whether the coordinate extremes are known.

        Returns:
            ``True`` for an empty accumulator and for every accumulator filled
            and merged by this version; ``False`` for one restored from a
            pickle written before the extremes existed that holds vectors.

        Equation:
            [EQ-STAT-STREAM-010].

        References:
            [EQ-STAT-STREAM-010].

        """
        return self._count == 0 or self._min is not None

    @property
    @_equation("EQ-STAT-STREAM-010")
    def minimum(self) -> tuple[float, ...]:
        """Return the componentwise minimum of the vectors consumed.

        Returns:
            Tuple of the smallest value of every coordinate.

        Raises:
            ValueError: If no vector was consumed or the extremes are unknown.

        Equation:
            [EQ-STAT-STREAM-010].

        References:
            [EQ-STAT-STREAM-010].

        """
        if self._count == 0:
            raise ValueError("at least 1 observation required, have 0")
        if self._min is None:
            raise ValueError("the extremes are unknown for this restored state")
        return tuple(self._min)

    @property
    @_equation("EQ-STAT-STREAM-010")
    def maximum(self) -> tuple[float, ...]:
        """Return the componentwise maximum of the vectors consumed.

        Returns:
            Tuple of the largest value of every coordinate.

        Raises:
            ValueError: If no vector was consumed or the extremes are unknown.

        Equation:
            [EQ-STAT-STREAM-010].

        References:
            [EQ-STAT-STREAM-010].

        """
        if self._count == 0:
            raise ValueError("at least 1 observation required, have 0")
        if self._max is None:
            raise ValueError("the extremes are unknown for this restored state")
        return tuple(self._max)

    @_equation("EQ-STAT-006")
    @_equation("EQ-STAT-STREAM-002")
    @_source("REF-NIST-EDA", where="Section 1.3.5.1", relation="background")
    @_source("REF-PEBAY-2008", where=None, relation="background")
    def covariance(self, i: int = 0, j: int = 1, *, ddof: int = 0) -> float:
        """Return the covariance of components ``i`` and ``j``.

        The default ``ddof=0`` matches :func:`uncertis.stats.descriptive.covariance`.

        Args:
            i: First component index.
            j: Second component index.
            ddof: Delta degrees of freedom.

        Returns:
            ``C_ij / (n - ddof)``.

        Raises:
            ValueError: If ``ddof`` is invalid for the count, or the co-moment
                overflowed the double range (it is then infinite or NaN).
            IndexError: If an index is negative or not below the dimension.

        Equation:
            [EQ-STAT-006], [EQ-STAT-STREAM-002].

        References:
            [REF-PEBAY-2008], [REF-NIST-EDA, Section 1.3.5.1].

        """
        if self._count == 0:
            raise ValueError("at least 1 observation required, have 0")
        checked = _check_ddof(ddof, self._count)
        self._check_component(i)
        self._check_component(j)
        value = self._comoment[i][j]
        if not math.isfinite(value):
            raise ValueError(
                f"the co-moment [{i}][{j}] overflowed the double range, so the "
                "covariance cannot be formed; rescale the data"
            )
        if i == j:
            value = max(value, 0.0)
        return value / (self._count - checked)

    @_source("REF-PEBAY-2008", where=None, relation="background")
    def _check_component(self, index: int) -> None:
        """Refuse a component index outside ``0 <= index < dimension``.

        Args:
            index: Component index.

        Raises:
            IndexError: If the index is negative (it would wrap around) or not
                below the dimension.

        References:
            [REF-PEBAY-2008]. No equation is evaluated.

        """
        if not 0 <= index < self._dimension:
            raise IndexError(
                f"component index {index!r} must satisfy 0 <= index < {self._dimension}"
            )

    @_equation("EQ-STAT-007")
    @_source("REF-NIST-EDA", where="Section 1.3.5.1", relation="background")
    @_source("REF-PEBAY-2008", where=None, relation="background")
    def correlation(self, i: int = 0, j: int = 1) -> float:
        """Return the Pearson correlation of components ``i`` and ``j``.

        Args:
            i: First component index.
            j: Second component index.

        Returns:
            Correlation clipped to ``[-1, 1]``. It does not change under a
            positive or negative scale of either coordinate wherever the
            co-moments are representable. A co-moment below the smallest
            normal double carries an absolute rounding error of a few times
            ``2**-1074`` per observation, which is a larger relative error.

        Raises:
            ValueError: If a component has zero variance; if a co-moment
                overflowed the double range (the message says overflow, and no
                value is clipped from the resulting NaN); or if a coordinate
                has spread but its second co-moment underflowed to zero (the
                message says underflow). Rescale the data in the last two
                cases.
            IndexError: If an index is negative or not below the dimension.

        Equation:
            [EQ-STAT-007].

        References:
            [REF-PEBAY-2008], [REF-NIST-EDA, Section 1.3.5.1].

        """
        if self._count == 0:
            raise ValueError("at least 1 observation required, have 0")
        self._check_component(i)
        self._check_component(j)
        c_ii = self._comoment[i][i]
        c_jj = self._comoment[j][j]
        c_ij = self._comoment[i][j]
        if not all(math.isfinite(c) for c in (c_ii, c_jj, c_ij)):
            raise ValueError(
                "a co-moment overflowed the double range, so the correlation "
                "cannot be formed; rescale the data"
            )
        if c_ii <= 0.0 or c_jj <= 0.0:
            low, high = self._min, self._max
            for index, c_kk in ((i, c_ii), (j, c_jj)):
                if (
                    c_kk <= 0.0
                    and low is not None
                    and high is not None
                    and low[index] != high[index]
                ):
                    raise ValueError(
                        f"the variance of component {index} underflowed to "
                        "zero although the data vary, so the correlation "
                        "cannot be formed; rescale the data"
                    )
            raise ValueError("correlation is undefined for zero variance")
        product = c_ii * c_jj
        if sys.float_info.min <= product < math.inf:
            root = math.sqrt(product)
        else:
            # The product left the normal range: it underflowed to zero or to a
            # subnormal that has lost bits, or overflowed to infinity; the
            # product of the roots is exact in range. Where the product is a
            # normal double the plain expression is kept, so those results do
            # not move.
            root = math.sqrt(c_ii) * math.sqrt(c_jj)
        value = c_ij / root
        return min(1.0, max(-1.0, value))

    @_equation("EQ-STAT-STREAM-002")
    @_source("REF-PEBAY-2008", where=None, relation="background")
    def covariance_matrix(self, *, ddof: int = 0) -> tuple[tuple[float, ...], ...]:
        """Return the full covariance matrix.

        Args:
            ddof: Delta degrees of freedom.

        Returns:
            Symmetric matrix as a tuple of row tuples.

        Equation:
            [EQ-STAT-STREAM-002].

        References:
            [REF-PEBAY-2008].

        """
        return tuple(
            tuple(self.covariance(i, j, ddof=ddof) for j in range(self._dimension))
            for i in range(self._dimension)
        )

    @_equation("EQ-STAT-007")
    @_source("REF-PEBAY-2008", where=None, relation="background")
    def correlation_matrix(self) -> tuple[tuple[float, ...], ...]:
        """Return the full Pearson correlation matrix.

        Returns:
            Symmetric matrix with unit diagonal.

        Equation:
            [EQ-STAT-007].

        References:
            [REF-PEBAY-2008].

        """
        return tuple(
            tuple(
                1.0 if i == j else self.correlation(i, j)
                for j in range(self._dimension)
            )
            for i in range(self._dimension)
        )

    @_equation("EQ-STAT-STREAM-010")
    def __setstate__(self, state: object) -> None:
        """Restore the state, giving a pickle without extremes unknown ones.

        Args:
            state: State from pickling or copying.

        References:
            [EQ-STAT-STREAM-010]. No equation is evaluated.

        """
        _restore_slots(self, state, _EXTREME_DEFAULTS)

    @_equation("EQ-STAT-STREAM-012")
    def to_state(self) -> dict[str, object]:
        """Return the state as plain JSON data (no pickle).

        Returns:
            Mapping with ``schema_version``, ``type``, ``dimension``,
            ``count``, ``shift``, ``mean``, ``comoment``, ``minimum`` and
            ``maximum``; floats are exact hexadecimal strings and the extremes
            are ``None`` when the accumulator is empty or they are unknown.

        Equation:
            [EQ-STAT-STREAM-012].

        References:
            [EQ-STAT-STREAM-012].

        """
        return {
            "schema_version": ACCUMULATOR_STATE_VERSION,
            "type": "RunningCovariance",
            "dimension": self._dimension,
            "count": self._count,
            "shift": [encode_float(v) for v in self._shift],
            "mean": [encode_float(v) for v in self._mean],
            "comoment": [[encode_float(v) for v in row] for row in self._comoment],
            "minimum": (
                None if self._min is None else [encode_float(v) for v in self._min]
            ),
            "maximum": (
                None if self._max is None else [encode_float(v) for v in self._max]
            ),
        }

    @classmethod
    @_equation("EQ-STAT-STREAM-012")
    def from_state(cls, state: object) -> RunningCovariance:
        """Rebuild an accumulator from :meth:`to_state` output.

        Args:
            state: Mapping from :meth:`to_state`, possibly passed through
                :func:`json.dumps` and :func:`json.loads`.

        Returns:
            The accumulator, with the bits of the saved one.

        Raises:
            AccumulatorStateError: If the state has the wrong type tag,
                version, field set, field type or value, or cannot come from
                pushes and merges (a non-positive dimension, a negative count,
                lists of the wrong length, an asymmetric co-moment matrix, a
                negative diagonal entry, a co-moment above the Cauchy-Schwarz
                bound (each diagonal entry is raised by the rounding floor of
                the count first, because a variance that underflowed to zero
                can accompany a co-moment that did not), non-zero moments of
                an empty accumulator, extremes that contradict the first
                vector, the mean or the diagonal, signed zeros, a count above
                ``2**63``). ``"inf"``, ``"-inf"`` and ``"nan"`` are accepted
                for ``mean`` and ``comoment``.

        Equation:
            [EQ-STAT-STREAM-012].

        References:
            [EQ-STAT-STREAM-012].

        """
        reader = StateReader(
            state,
            ("dimension", "count", "shift", "mean", "comoment", "minimum", "maximum"),
            type_name="RunningCovariance",
        )
        dimension = reader.integer("dimension", minimum=1)
        count = reader.integer("count")
        shift = reader.reals("shift", dimension)
        mean = reader.reals("mean", dimension, allow_nonfinite=True)
        comoment = reader.matrix("comoment", dimension, allow_nonfinite=True)
        low = reader.maybe_reals("minimum", dimension)
        high = reader.maybe_reals("maximum", dimension)
        if (low is None) != (high is None):
            raise reader.refuse(
                "minimum" if low is None else "maximum",
                "is null but the other extreme is not: both or neither",
            )
        if count == 0:
            if not all(_plus_zero(v) for v in shift + mean):
                raise reader.refuse(
                    "shift", "and mean must be +0.0 for an empty accumulator"
                )
            if not all(_plus_zero(v) for row in comoment for v in row):
                raise reader.refuse("comoment", "must be zero for an empty accumulator")
            if low is not None:
                raise reader.refuse("minimum", "must be null for an empty accumulator")
        else:
            for j in range(dimension):
                if comoment[j][j] < 0.0:
                    raise reader.refuse(
                        "comoment",
                        f"diagonal entry [{j}][{j}] must be non-negative, "
                        f"got {comoment[j][j]!r}",
                    )
            for j in range(dimension):
                for k in range(j + 1, dimension):
                    if not _same(comoment[j][k], comoment[k][j]):
                        raise reader.refuse(
                            "comoment",
                            f"must be symmetric: entries [{j}][{k}] and "
                            f"[{k}][{j}] differ",
                        )
                    slack = _rounding_floor(count)
                    bound = math.sqrt(comoment[j][j] + slack) * math.sqrt(
                        comoment[k][k] + slack
                    )
                    if (
                        math.isfinite(bound)
                        and math.isfinite(comoment[j][k])
                        and abs(comoment[j][k])
                        > bound * (1.0 + 1e-6) + _rounding_floor(count)
                    ):
                        raise reader.refuse(
                            "comoment",
                            f"entry [{j}][{k}] exceeds the Cauchy-Schwarz bound "
                            f"{bound!r}",
                        )
            if count == 1 and not (
                all(_plus_zero(v) for v in mean)
                and all(_plus_zero(v) for row in comoment for v in row)
            ):
                raise reader.refuse(
                    "comoment", "and mean must be zero after one vector"
                )
            if low is not None and high is not None:
                for j in range(dimension):
                    _check_extreme_pair(
                        reader,
                        count,
                        shift[j],
                        mean[j],
                        comoment[j][j],
                        low[j],
                        high[j],
                        f" (coordinate {j})",
                    )
        result = cls(dimension)
        result._count = count
        result._shift = shift
        result._mean = mean
        result._comoment = comoment
        result._min = low
        result._max = high
        return result


class P2Quantile:
    """Fixed-memory streaming estimate of one quantile (the P² algorithm).

    Five markers track the minimum, the ``p/2``, ``p``, and ``(1+p)/2``
    quantiles, and the maximum. After each observation the three interior
    markers are moved by at most one rank position, using a piecewise-parabolic
    (P²) height prediction, falling back to linear interpolation when the
    parabola would break marker monotonicity [EQ-STAT-STREAM-005].

    Accuracy limits: the estimate is a heuristic, not a sample quantile. It
    has no worst-case error bound, depends on arrival order, and is least
    accurate for extreme ``p`` (few observations fall beyond the marker),
    heavy tails, discrete data with large atoms, and non-stationary streams.
    For ``n <= 5`` the exact type-7 sample quantile is returned. P² summaries
    cannot be merged; use :class:`ReservoirSampler` when chunks must combine.

    Args:
        probability: Quantile level strictly between zero and one.

    References:
        [REF-JAIN-CHLAMTAC-1985].

    """

    __slots__ = ("_p", "_count", "_heights", "_positions", "_desired", "_steps")

    @_source("REF-JAIN-CHLAMTAC-1985", where=None, relation="background")
    def __init__(self, probability: float) -> None:
        """Create an empty estimator for one quantile level.

        Args:
            probability: Quantile level strictly between zero and one.

        Raises:
            TypeError: If ``probability`` is not real.
            ValueError: If ``probability`` is not in ``(0, 1)``.

        References:
            [REF-JAIN-CHLAMTAC-1985]. No equation is evaluated.

        """
        p = require_finite_real(probability, name="probability")
        if not 0.0 < p < 1.0:
            raise ValueError("probability must be strictly between 0 and 1")
        self._p = p
        self._count = 0
        self._heights: list[float] = []
        self._positions = [1, 2, 3, 4, 5]
        self._desired = [1.0, 1.0 + 2.0 * p, 1.0 + 4.0 * p, 3.0 + 2.0 * p, 5.0]
        self._steps = (0.0, p / 2.0, p, (1.0 + p) / 2.0, 1.0)

    @property
    @_source("REF-JAIN-CHLAMTAC-1985", where=None, relation="background")
    def probability(self) -> float:
        """Return the target quantile level.

        Returns:
            Level in ``(0, 1)``.

        References:
            [REF-JAIN-CHLAMTAC-1985]. No equation is evaluated.

        """
        return self._p

    @property
    @_source("REF-JAIN-CHLAMTAC-1985", where=None, relation="background")
    def count(self) -> int:
        """Return the number of observations consumed.

        Returns:
            Non-negative integer count.

        References:
            [REF-JAIN-CHLAMTAC-1985]. No equation is evaluated.

        """
        return self._count

    @_equation("EQ-STAT-STREAM-005")
    @_source("REF-JAIN-CHLAMTAC-1985", where=None, relation="background")
    def push(self, value: float) -> None:
        """Add one observation and adjust the markers.

        Args:
            value: Finite real observation.

        Raises:
            TypeError: If the value is not real.
            ValueError: If the value is not finite.

        Equation:
            [EQ-STAT-STREAM-005].

        References:
            [REF-JAIN-CHLAMTAC-1985].

        """
        x = require_finite_real(value, name="value")
        self._count += 1
        q = self._heights
        if self._count <= 5:
            q.append(x)
            q.sort()
            return
        n = self._positions
        if x < q[0]:
            q[0] = x
            cell = 0
        elif x >= q[4]:
            q[4] = max(q[4], x)
            cell = 3
        else:
            cell = 0
            while x >= q[cell + 1]:
                cell += 1
        for index in range(cell + 1, 5):
            n[index] += 1
        desired = self._desired
        for index in range(5):
            desired[index] += self._steps[index]
        for i in (1, 2, 3):
            d = desired[i] - n[i]
            if (d >= 1.0 and n[i + 1] - n[i] > 1) or (
                d <= -1.0 and n[i - 1] - n[i] < -1
            ):
                step = 1 if d > 0.0 else -1
                candidate = self._parabolic(i, step)
                if not q[i - 1] < candidate < q[i + 1]:
                    candidate = q[i] + step * (q[i + step] - q[i]) / (
                        n[i + step] - n[i]
                    )
                q[i] = candidate
                n[i] += step

    @_equation("EQ-STAT-STREAM-005")
    @_source("REF-JAIN-CHLAMTAC-1985", where=None, relation="background")
    def _parabolic(self, i: int, step: int) -> float:
        """Return the piecewise-parabolic prediction for marker ``i``.

        Args:
            i: Interior marker index (1, 2, or 3).
            step: Rank move, ``+1`` or ``-1``.

        Returns:
            Predicted marker height.

        Equation:
            [EQ-STAT-STREAM-005].

        References:
            [REF-JAIN-CHLAMTAC-1985].

        """
        q = self._heights
        n = self._positions
        left = n[i] - n[i - 1]
        right = n[i + 1] - n[i]
        return q[i] + step / (n[i + 1] - n[i - 1]) * (
            (left + step) * (q[i + 1] - q[i]) / right
            + (right - step) * (q[i] - q[i - 1]) / left
        )

    @_equation("EQ-STAT-STREAM-005")
    @_source("REF-JAIN-CHLAMTAC-1985", where=None, relation="background")
    def extend(self, values: Iterable[float]) -> None:
        """Add every observation of an iterable.

        Args:
            values: Finite real observations; may be a generator.

        References:
            [REF-JAIN-CHLAMTAC-1985]. Applies [EQ-STAT-STREAM-005] per value.

        """
        for value in values:
            self.push(value)

    @property
    @_equation("EQ-STAT-STREAM-005")
    @_source("REF-HYNDMAN-FAN-1996", where=None, relation="background")
    @_source("REF-JAIN-CHLAMTAC-1985", where=None, relation="background")
    def estimate(self) -> float:
        """Return the current quantile estimate.

        Returns:
            Middle-marker height, or the exact type-7 quantile when ``n <= 5``.

        Raises:
            ValueError: If no observation was consumed.

        Equation:
            [EQ-STAT-STREAM-005].

        References:
            [REF-JAIN-CHLAMTAC-1985], [REF-HYNDMAN-FAN-1996].

        """
        if self._count == 0:
            raise ValueError("at least 1 observation required, have 0")
        if self._count <= 5:
            return _exact_quantile(self._heights, self._p)
        return self._heights[2]


class ReservoirSampler:
    """Exact uniform random subset of fixed size from a stream (Algorithm R).

    After ``n`` observations every subset of size ``min(n, capacity)`` is
    equally likely, so each observation is retained with probability
    ``capacity / n`` [EQ-STAT-STREAM-006]. The retained values support any
    exact summary (quantiles, histograms) of a uniform subsample.

    Args:
        capacity: Positive reservoir size.
        seed: Integer seed, :class:`RandomStream`, or ``None`` for fresh entropy.

    References:
        [REF-VITTER-1985], [REF-STEELE-LEA-FLOOD-2014].

    """

    __slots__ = ("_capacity", "_count", "_items", "_rng")

    @_source("REF-VITTER-1985", where=None, relation="background")
    def __init__(
        self, capacity: int, *, seed: int | RandomStream | None = None
    ) -> None:
        """Create an empty reservoir.

        Args:
            capacity: Positive reservoir size.
            seed: Integer seed, :class:`RandomStream`, or ``None``.

        Raises:
            TypeError: If arguments have invalid types.
            ValueError: If ``capacity`` is not positive.

        References:
            [REF-VITTER-1985]. No equation is evaluated.

        """
        checked = require_non_negative_integer(capacity, name="capacity")
        if checked == 0:
            raise ValueError("capacity must be positive")
        self._capacity = checked
        self._count = 0
        self._items: list[float] = []
        self._rng = resolve_stream(seed).generator()

    @property
    @_source("REF-VITTER-1985", where=None, relation="background")
    def capacity(self) -> int:
        """Return the reservoir size.

        Returns:
            Positive integer capacity.

        References:
            [REF-VITTER-1985]. No equation is evaluated.

        """
        return self._capacity

    @property
    @_source("REF-VITTER-1985", where=None, relation="background")
    def count(self) -> int:
        """Return the number of observations seen.

        Returns:
            Non-negative integer count.

        References:
            [REF-VITTER-1985]. No equation is evaluated.

        """
        return self._count

    @_equation("EQ-STAT-STREAM-006")
    @_source("REF-VITTER-1985", where=None, relation="background")
    def push(self, value: float) -> None:
        """Offer one observation to the reservoir.

        Args:
            value: Finite real observation.

        Raises:
            TypeError: If the value is not real.
            ValueError: If the value is not finite.

        Equation:
            [EQ-STAT-STREAM-006].

        References:
            [REF-VITTER-1985].

        """
        x = require_finite_real(value, name="value")
        if self._count < self._capacity:
            self._items.append(x)
        else:
            slot = self._rng.randrange(self._count + 1)
            if slot < self._capacity:
                self._items[slot] = x
        self._count += 1

    @_equation("EQ-STAT-STREAM-006")
    @_source("REF-VITTER-1985", where=None, relation="background")
    def extend(self, values: Iterable[float]) -> None:
        """Offer every observation of an iterable.

        Args:
            values: Finite real observations; may be a generator.

        References:
            [REF-VITTER-1985]. Applies [EQ-STAT-STREAM-006] per value.

        """
        for value in values:
            self.push(value)

    @property
    @_source("REF-VITTER-1985", where=None, relation="background")
    def sample(self) -> tuple[float, ...]:
        """Return the retained values in reservoir-slot order.

        Returns:
            Tuple of at most :attr:`capacity` values.

        References:
            [REF-VITTER-1985]. No equation is evaluated.

        """
        return tuple(self._items)


class ExceedanceCounter:
    """Mergeable streaming event or exceedance proportion with a Wilson interval.

    Without a threshold, :meth:`push` takes exact Boolean indicators. With a
    threshold ``t``, :meth:`push` takes real values and counts the strict
    exceedance ``x > t``.

    Args:
        threshold: Optional finite threshold.

    References:
        [REF-WILSON-1927], [REF-ROBERT-CASELLA-2004, Chapter 3].

    """

    __slots__ = ("_threshold", "_trials", "_events")

    @_source("REF-WILSON-1927", where=None, relation="background")
    def __init__(self, threshold: float | None = None) -> None:
        """Create an empty counter.

        Args:
            threshold: Optional finite threshold.

        Raises:
            TypeError: If the threshold is not real.
            ValueError: If the threshold is not finite.

        References:
            [REF-WILSON-1927]. No equation is evaluated.

        """
        self._threshold = (
            None
            if threshold is None
            else require_finite_real(threshold, name="threshold")
        )
        self._trials = 0
        self._events = 0

    @_equation("EQ-MC-PROB-001")
    @_source("REF-ROBERT-CASELLA-2004", where="Chapter 3", relation="background")
    def push(self, value: bool | float) -> None:
        """Record one indicator, or one value compared with the threshold.

        Args:
            value: Boolean indicator (no threshold) or finite real value.

        Raises:
            TypeError: If an indicator is not Boolean or a value is not real.
            ValueError: If a value is not finite.

        Equation:
            [EQ-MC-PROB-001].

        References:
            [REF-ROBERT-CASELLA-2004, Chapter 3].

        """
        if self._threshold is None:
            if not isinstance(value, bool):
                raise TypeError("indicators must be Boolean when no threshold is set")
            event = value
        else:
            event = require_finite_real(value, name="value") > self._threshold
        self._trials += 1
        self._events += int(event)

    @_source("REF-ROBERT-CASELLA-2004", where="Chapter 3", relation="background")
    def extend(self, values: Iterable[bool | float]) -> None:
        """Record every item of an iterable.

        Args:
            values: Indicators or values; may be a generator.

        References:
            [REF-ROBERT-CASELLA-2004, Chapter 3]. No equation is evaluated.

        """
        for value in values:
            self.push(value)

    @_source("REF-ROBERT-CASELLA-2004", where="Chapter 3", relation="background")
    def merge(self, other: ExceedanceCounter) -> ExceedanceCounter:
        """Return the counter of the concatenated streams.

        Args:
            other: Counter with the same threshold.

        Returns:
            New combined counter.

        Raises:
            TypeError: If ``other`` is not an :class:`ExceedanceCounter`.
            ValueError: If the thresholds differ.

        References:
            [REF-ROBERT-CASELLA-2004, Chapter 3]. No equation is evaluated.

        """
        if not isinstance(other, ExceedanceCounter):
            raise TypeError("other must be an ExceedanceCounter")
        if other._threshold != self._threshold:
            raise ValueError("thresholds differ")
        result = ExceedanceCounter(self._threshold)
        result._trials = self._trials + other._trials
        result._events = self._events + other._events
        return result

    @_equation("EQ-STAT-STREAM-012")
    def to_state(self) -> dict[str, object]:
        """Return the state as plain JSON data (no pickle).

        Returns:
            Mapping with ``schema_version``, ``type``, ``threshold`` (an exact
            hexadecimal string or ``None``), ``trials`` and ``events``.

        Equation:
            [EQ-STAT-STREAM-012].

        References:
            [EQ-STAT-STREAM-012].

        """
        return {
            "schema_version": ACCUMULATOR_STATE_VERSION,
            "type": "ExceedanceCounter",
            "threshold": (
                None if self._threshold is None else encode_float(self._threshold)
            ),
            "trials": self._trials,
            "events": self._events,
        }

    @classmethod
    @_equation("EQ-STAT-STREAM-012")
    def from_state(cls, state: object) -> ExceedanceCounter:
        """Rebuild a counter from :meth:`to_state` output.

        Args:
            state: Mapping from :meth:`to_state`, possibly passed through
                :func:`json.dumps` and :func:`json.loads`.

        Returns:
            The counter.

        Raises:
            AccumulatorStateError: If the state has the wrong type tag,
                version, field set or field type, a negative count, or more
                events than trials.

        Equation:
            [EQ-STAT-STREAM-012].

        References:
            [EQ-STAT-STREAM-012].

        """
        reader = StateReader(
            state,
            ("threshold", "trials", "events"),
            type_name="ExceedanceCounter",
        )
        threshold = reader.maybe_real("threshold")
        trials = reader.integer("trials")
        events = reader.integer("events")
        if events > trials:
            raise reader.refuse(
                "events", f"must not exceed trials {trials}, got {events}"
            )
        result = cls(threshold)
        result._trials = trials
        result._events = events
        return result

    @property
    @_source("REF-ROBERT-CASELLA-2004", where="Chapter 3", relation="background")
    def trials(self) -> int:
        """Return the number of recorded items.

        Returns:
            Non-negative integer count.

        References:
            [REF-ROBERT-CASELLA-2004, Chapter 3]. No equation is evaluated.

        """
        return self._trials

    @property
    @_source("REF-ROBERT-CASELLA-2004", where="Chapter 3", relation="background")
    def events(self) -> int:
        """Return the number of events (exceedances).

        Returns:
            Non-negative integer count.

        References:
            [REF-ROBERT-CASELLA-2004, Chapter 3]. No equation is evaluated.

        """
        return self._events

    @property
    @_equation("EQ-MC-PROB-001")
    @_source("REF-ROBERT-CASELLA-2004", where="Chapter 3", relation="background")
    def proportion(self) -> float:
        """Return the empirical event proportion.

        Returns:
            ``events / trials``.

        Raises:
            ValueError: If nothing was recorded.

        Equation:
            [EQ-MC-PROB-001].

        References:
            [REF-ROBERT-CASELLA-2004, Chapter 3].

        """
        if self._trials == 0:
            raise ValueError("at least one trial required")
        return self._events / self._trials

    @_equation("EQ-MC-PROB-001")
    @_source("REF-ROBERT-CASELLA-2004", where="Chapter 3", relation="background")
    def standard_error(self) -> float:
        """Return the plug-in Bernoulli standard error ``sqrt(p (1-p) / n)``.

        Returns:
            Non-negative standard error.

        Equation:
            [EQ-MC-PROB-001].

        References:
            [REF-ROBERT-CASELLA-2004, Chapter 3].

        """
        p = self.proportion
        return math.sqrt(p * (1.0 - p) / self._trials)

    @_equation("EQ-INF-CI-WILSON-001")
    @_source(
        "REF-WILSON-1927",
        where="pp. 209–210 (improved probable inference)",
        review="locator_checked",
        relation="background",
    )
    @_scientific_method(
        "uncertis.exceedance_counter.wilson_interval",
        operation="stats.inference.confidence_interval",
    )
    def wilson_interval(self, *, confidence: float = 0.95) -> tuple[float, float]:
        """Return the Wilson score interval for the event probability.

        The formula is the one of
        :func:`uncertis.stats.inference.wilson_score_interval`, evaluated locally
        because :mod:`uncertis.stats.descriptive` sits below
        :mod:`uncertis.stats.inference`.

        Args:
            confidence: Nominal two-sided level strictly between zero and one;
                a level closer to one than the double spacing allows for
                ``0.5 + 0.5 * confidence`` is handled through the lower tail.

        Returns:
            ``(lower, upper)`` clipped to ``[0, 1]``.

        Raises:
            ValueError: If nothing was recorded or ``confidence`` is invalid.

        Equation:
            [EQ-INF-CI-WILSON-001].

        References:
            [REF-WILSON-1927].

        """
        level = require_finite_real(confidence, name="confidence")
        if not 0.0 < level < 1.0:
            raise ValueError("confidence must be strictly between zero and one")
        n = self._trials
        estimate = self.proportion
        upper_probability = 0.5 + 0.5 * level
        if upper_probability < 1.0:
            critical = NormalDist().inv_cdf(upper_probability)
        else:
            # ``0.5 + 0.5 * level`` rounds to one for a level within an
            # eighth of the spacing of one; the critical value is then taken
            # from the lower tail, which is exact.
            critical = -NormalDist().inv_cdf(0.5 * (1.0 - level))
        squared = critical**2
        denominator = 1.0 + squared / n
        center = (estimate + squared / (2.0 * n)) / denominator
        half_width = (
            critical
            * math.sqrt(estimate * (1.0 - estimate) / n + squared / (4.0 * n**2))
            / denominator
        )
        lower = 0.0 if self._events == 0 else max(0.0, center - half_width)
        upper = 1.0 if self._events == n else min(1.0, center + half_width)
        return lower, upper


@dataclass(frozen=True, slots=True)
class StreamingRunResult:
    """Outcome of :func:`run_until`, a relative-error-targeted running mean.

    Args:
        mean: Running mean when sampling stopped.
        standard_error: Monte Carlo standard error ``s / sqrt(n)``.
        relative_error: ``standard_error / |mean|`` (``inf`` for a zero mean).
        sample_size: Number of samples drawn (the work count).
        converged: Whether ``relative_error <= target_relative_error``.
        target_relative_error: Requested relative standard error.
        moments: The accumulator, for further summaries or merging.
        trace: ``(n, mean, standard_error)`` at every check.

    References:
        [REF-ROBERT-CASELLA-2004, Chapters 3-4].

    """

    mean: float
    standard_error: float
    relative_error: float
    sample_size: int
    converged: bool
    target_relative_error: float
    moments: RunningMoments
    trace: tuple[tuple[int, float, float], ...]


@_equation("EQ-MC-SE-001")
@_equation("EQ-STAT-STREAM-007")
@_source("REF-ROBERT-CASELLA-2004", where="Chapters 3-4", relation="background")
@_source("REF-WELFORD-1962", where=None, relation="background")
@_scientific_method(
    "uncertis.run_until", operation="stats.streaming.sequential_stopping"
)
def run_until(
    source: Iterable[float] | Callable[[], float],
    *,
    target_relative_error: float,
    max_samples: int,
    min_samples: int = 100,
    check_every: int = 100,
) -> StreamingRunResult:
    """Draw samples into a running mean until a relative error is reached.

    After at least ``min_samples`` draws, and then every ``check_every``
    draws, the relative standard error ``s / (sqrt(n) |mean|)`` is compared
    with the target; sampling stops at the first check that meets it, when
    ``max_samples`` is reached, or when an iterable source is exhausted.
    Memory is constant: samples are not stored.

    Data-dependent stopping makes the reported error slightly optimistic and
    the confidence of a normal interval slightly below nominal; a larger
    ``min_samples`` and a sparser ``check_every`` reduce this effect. A mean
    near zero makes a relative target unreachable (``converged`` is then
    ``False``); target an absolute error through :class:`RunningMoments`
    instead.

    Args:
        source: Zero-argument sampler or iterable of finite real samples.
        target_relative_error: Positive target for ``SE / |mean|``.
        max_samples: Maximum number of draws, at least ``min_samples``.
        min_samples: Draws before the first check, at least two.
        check_every: Positive number of draws between checks.

    Returns:
        Mean, standard error, relative error, work count, and convergence flag.

    Raises:
        TypeError: If arguments have invalid types.
        ValueError: If arguments have invalid domains or fewer than two
            samples were available.

    Equation:
        [EQ-STAT-STREAM-007], [EQ-MC-SE-001].

    References:
        [REF-ROBERT-CASELLA-2004, Chapters 3-4], [REF-WELFORD-1962].

    """
    target = require_finite_real(target_relative_error, name="target_relative_error")
    if target <= 0.0:
        raise ValueError("target_relative_error must be positive")
    maximum = require_non_negative_integer(max_samples, name="max_samples")
    minimum = require_non_negative_integer(min_samples, name="min_samples")
    interval = require_non_negative_integer(check_every, name="check_every")
    if minimum < 2:
        raise ValueError("min_samples must be at least two")
    if maximum < minimum:
        raise ValueError("max_samples must be at least min_samples")
    if interval == 0:
        raise ValueError("check_every must be positive")
    if callable(source):
        sampler = source

        def draws() -> Iterable[float]:
            """Yield successive sampler outputs indefinitely.

            Yields:
                One sampler output per iteration.

            References:
                [REF-ROBERT-CASELLA-2004, Chapter 3]. No equation is evaluated.

            """
            while True:
                yield sampler()

        stream: Iterable[float] = draws()
    else:
        stream = source
    moments = RunningMoments()
    trace: list[tuple[int, float, float]] = []
    converged = False
    relative = math.inf
    next_check = minimum
    for value in stream:
        moments.push(value)
        n = moments.count
        if n == next_check or n == maximum:
            relative = moments.relative_standard_error()
            trace.append((n, moments.mean, moments.standard_error()))
            if relative <= target:
                converged = True
                break
            next_check += interval
        if n >= maximum:
            break
    if moments.count < 2:
        raise ValueError("source yielded fewer than two samples")
    if not trace or trace[-1][0] != moments.count:
        relative = moments.relative_standard_error()
        trace.append((moments.count, moments.mean, moments.standard_error()))
        # A stream that ended before min_samples never reached a check.
        converged = relative <= target and moments.count >= minimum
    return StreamingRunResult(
        mean=moments.mean,
        standard_error=moments.standard_error(),
        relative_error=relative,
        sample_size=moments.count,
        converged=converged,
        target_relative_error=target,
        moments=moments,
        trace=tuple(trace),
    )
