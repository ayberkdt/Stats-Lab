"""Mergeable log-space accumulator for importance weights.

Importance weights ``w = p / q`` of rare-event or high-dimensional problems
range over hundreds of orders of magnitude, so the weights themselves overflow
or underflow a double while their logarithms are ordinary numbers.
:class:`LogWeightAccumulator` consumes ``log w`` one value at a time and keeps
the sums ``sum w`` and ``sum w^2`` in the coordinates shifted by the largest
log-weight seen so far, the usual log-sum-exp device [EQ-STAT-STREAM-008]. A
zero weight (``log w = -inf``) is counted and contributes nothing to the sums.

From the shifted sums it reports, without ever forming ``w``, the log of the
total weight, the Kish-type effective sample size ``(sum w)^2 / sum w^2``
[EQ-MC-ESS-001], and the largest normalized weight ``max w / sum w``. Two
accumulators over disjoint chunks merge into the accumulator of the
concatenated stream up to rounding, so chunks can be processed in parallel and
reduced by :func:`uncertis.core.merge_tree`.

This module is experimental: names and signatures may change in a minor
release.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core.validation import require_non_negative_finite_real
from uncertis.stats.descriptive.accumulator_state import (
    ACCUMULATOR_STATE_VERSION,
    StateReader,
    encode_float,
)
from uncertis.stats.descriptive.streaming import (
    _NONFINITE_POLICIES,
    NonFiniteCounts,
    _check_policy,
    _excluded_state,
    _plus_zero,
    _read_excluded,
    _real_or_nonfinite,
)

_LOG_WEIGHT_FIELDS = (
    "nonfinite_policy",
    "count",
    "zero_count",
    "shift",
    "shifted_sum",
    "shifted_sum_squares",
    "excluded",
)


class LogWeightAccumulator:
    """Mergeable accumulator of ``log w`` with shifted sums of ``w`` and ``w^2``.

    State: the number of pushed log-weights, the number of zero weights, the
    shift ``m`` (largest finite log-weight), and
    ``S1 = sum exp(l_i - m)``, ``S2 = sum exp(2 (l_i - m))`` over the positive
    weights [EQ-STAT-STREAM-008]. ``S1`` and ``S2`` lie in ``[1, n]``
    whatever the size of the weights, and the effective sample size and the
    normalized weights are functions of them (and of differences of
    log-weights), so weights such as ``exp(800)`` and ``exp(-800)`` are
    harmless. The shift and the log sums are ordinary doubles of the size of
    the log-weights and carry their rounding (about ``|m|`` times the machine
    epsilon).

    A log-weight that is NaN or ``+inf`` is refused by default
    (``nonfinite="raise"``). With ``nonfinite="count"`` it is excluded from
    the sums and recorded in :attr:`nonfinite_counts`; the representation and
    :meth:`require_no_exclusions` report it [EQ-STAT-STREAM-009]. ``-inf`` is
    a legitimate zero weight and is never an exclusion.

    Args:
        log_weights: Optional initial log-weights.
        nonfinite: ``"raise"`` (default) or ``"count"``.

    References:
        [EQ-STAT-STREAM-008], [EQ-MC-ESS-001].

    """

    __slots__ = ("_count", "_zeros", "_shift", "_s1", "_s2", "_policy", "_excluded")

    @_equation("EQ-STAT-STREAM-008")
    def __init__(
        self, log_weights: Iterable[float] = (), *, nonfinite: str = "raise"
    ) -> None:
        """Create an empty accumulator and optionally consume log-weights.

        Args:
            log_weights: Optional initial log-weights.
            nonfinite: ``"raise"`` or ``"count"``; see the class description.

        Raises:
            TypeError: If a log-weight is not real or ``nonfinite`` is not a
                string.
            ValueError: If a log-weight is NaN or ``+inf`` under ``"raise"`` or
                ``nonfinite`` is not a known policy.

        References:
            [EQ-STAT-STREAM-008]. No equation is evaluated.

        """
        self._policy = _check_policy(nonfinite)
        self._excluded = NonFiniteCounts()
        self._count = 0
        self._zeros = 0
        self._shift = 0.0
        self._s1 = 0.0
        self._s2 = 0.0
        self.extend(log_weights)

    @_equation("EQ-MC-ESS-001")
    @_equation("EQ-STAT-STREAM-008")
    def push(self, log_weight: float) -> None:
        """Add one log-weight in constant time and memory.

        Args:
            log_weight: ``log w`` of one weight; ``-inf`` means ``w = 0``.

        Raises:
            TypeError: If the value is not real.
            ValueError: If the value is NaN or ``+inf`` and the policy is
                ``"raise"``.

        Equation:
            [EQ-STAT-STREAM-008].

        References:
            [EQ-STAT-STREAM-008], [EQ-MC-ESS-001].

        """
        value = _real_or_nonfinite(log_weight, name="log_weight")
        if math.isnan(value) or value == math.inf:
            if self._policy == "raise":
                raise ValueError("log_weight must not be NaN or +inf")
            self._excluded = self._excluded.with_value(value)
            return
        self._count += 1
        if value == -math.inf:
            self._zeros += 1
            return
        if self._s1 == 0.0:
            self._shift = value
            self._s1 = 1.0
            self._s2 = 1.0
        elif value <= self._shift:
            term = math.exp(value - self._shift)
            self._s1 += term
            self._s2 += term * term
        else:
            ratio = math.exp(self._shift - value)
            self._s1 = self._s1 * ratio + 1.0
            self._s2 = self._s2 * ratio * ratio + 1.0
            self._shift = value

    @_equation("EQ-STAT-STREAM-008")
    def push_weight(self, weight: float) -> None:
        """Add one weight given on the linear scale.

        Args:
            weight: Finite non-negative weight; ``0`` is a zero weight.

        Raises:
            TypeError: If the weight is not real.
            ValueError: If the weight is negative, NaN or infinite (the policy
                does not apply: use :meth:`push` for non-finite log-weights).

        Equation:
            [EQ-STAT-STREAM-008].

        References:
            [EQ-STAT-STREAM-008].

        """
        w = require_non_negative_finite_real(weight, name="weight")
        self.push(-math.inf if w == 0.0 else math.log(w))

    @_equation("EQ-STAT-STREAM-008")
    def extend(self, log_weights: Iterable[float]) -> None:
        """Add every log-weight of an iterable, one at a time.

        Args:
            log_weights: Log-weights; may be a generator.

        Raises:
            TypeError: If a log-weight is not real.
            ValueError: If a log-weight is NaN or ``+inf`` under ``"raise"``.

        References:
            [EQ-STAT-STREAM-008]. Applies :meth:`push` per value.

        """
        for value in log_weights:
            self.push(value)

    @_equation("EQ-STAT-STREAM-008")
    def merge(self, other: LogWeightAccumulator) -> LogWeightAccumulator:
        """Return the accumulator of the concatenated streams.

        Neither operand is modified. Both shifted sums are rescaled to the
        larger of the two shifts and added; the result equals a single pass
        over both chunks up to rounding, in any order of combination. The
        exclusion counts add, and both operands must use the same policy.

        Args:
            other: Accumulator summarizing a disjoint chunk.

        Returns:
            New combined accumulator.

        Raises:
            TypeError: If ``other`` is not a :class:`LogWeightAccumulator`.
            ValueError: If the two non-finite policies differ.

        Equation:
            [EQ-STAT-STREAM-008].

        References:
            [EQ-STAT-STREAM-008].

        """
        if not isinstance(other, LogWeightAccumulator):
            raise TypeError("other must be a LogWeightAccumulator")
        if other._policy != self._policy:
            raise ValueError("cannot merge accumulators with different policies")
        result = LogWeightAccumulator(nonfinite=self._policy)
        result._excluded = self._excluded.plus(other._excluded)
        result._count = self._count + other._count
        result._zeros = self._zeros + other._zeros
        if other._s1 == 0.0:
            source = self
        elif self._s1 == 0.0:
            source = other
        else:
            source = None
        if source is not None:
            result._shift = source._shift
            result._s1 = source._s1
            result._s2 = source._s2
            return result
        shift = max(self._shift, other._shift)
        a = math.exp(self._shift - shift)
        b = math.exp(other._shift - shift)
        result._shift = shift
        result._s1 = self._s1 * a + other._s1 * b
        result._s2 = self._s2 * a * a + other._s2 * b * b
        return result

    @property
    @_equation("EQ-STAT-STREAM-008")
    def count(self) -> int:
        """Return the number of log-weights consumed, zero weights included.

        Excluded NaN and ``+inf`` values are not included.

        Returns:
            Non-negative integer count.

        References:
            [EQ-STAT-STREAM-008]. No equation is evaluated.

        """
        return self._count

    @property
    @_equation("EQ-STAT-STREAM-008")
    def zero_count(self) -> int:
        """Return the number of zero weights (``log w = -inf``).

        Returns:
            Non-negative integer count.

        References:
            [EQ-STAT-STREAM-008]. No equation is evaluated.

        """
        return self._zeros

    @property
    @_equation("EQ-STAT-STREAM-008")
    def positive_count(self) -> int:
        """Return the number of positive weights.

        Returns:
            ``count - zero_count``.

        References:
            [EQ-STAT-STREAM-008]. No equation is evaluated.

        """
        return self._count - self._zeros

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
        """Return the counts of the excluded NaN and ``+inf`` log-weights.

        Returns:
            Record of the exclusions (``negative_infinity`` is always zero).

        References:
            [EQ-STAT-STREAM-009]. No equation is evaluated.

        """
        return self._excluded

    @_equation("EQ-STAT-STREAM-009")
    def require_no_exclusions(self) -> None:
        """Raise if any log-weight was excluded as non-finite.

        Raises:
            ValueError: If at least one log-weight was excluded.

        References:
            [EQ-STAT-STREAM-009]. No equation is evaluated.

        """
        if self._excluded.total:
            raise ValueError(
                f"{self._excluded.total} non-finite log-weight(s) were excluded"
            )

    @_equation("EQ-STAT-STREAM-008")
    def _require_positive(self) -> None:
        """Raise when no positive weight has been seen.

        Raises:
            ValueError: If every consumed weight is zero or none was consumed.

        References:
            [EQ-STAT-STREAM-008]. No equation is evaluated.

        """
        if self._s1 == 0.0:
            raise ValueError("at least one positive weight is required")

    @property
    @_equation("EQ-STAT-STREAM-008")
    def log_total_weight(self) -> float:
        """Return ``log sum_i w_i``.

        Returns:
            ``m + log S1``, or ``-inf`` if no weight is positive.

        Equation:
            [EQ-STAT-STREAM-008].

        References:
            [EQ-STAT-STREAM-008].

        """
        if self._s1 == 0.0:
            return -math.inf
        return self._shift + math.log(self._s1)

    @property
    @_equation("EQ-STAT-STREAM-008")
    def log_sum_squared_weights(self) -> float:
        """Return ``log sum_i w_i^2``.

        Returns:
            ``2 m + log S2``, or ``-inf`` if no weight is positive. If
            ``|2 m|`` exceeds the largest double (``|m|`` above about
            ``9e307``) the true value is not representable and ``+inf`` or
            ``-inf`` is returned.

        Equation:
            [EQ-STAT-STREAM-008].

        References:
            [EQ-STAT-STREAM-008].

        """
        if self._s1 == 0.0:
            return -math.inf
        return 2.0 * self._shift + math.log(self._s2)

    @property
    @_equation("EQ-STAT-STREAM-008")
    def log_max_weight(self) -> float:
        """Return ``log max_i w_i``.

        Returns:
            The shift ``m``.

        Raises:
            ValueError: If no weight is positive.

        References:
            [EQ-STAT-STREAM-008]. No equation is evaluated.

        """
        self._require_positive()
        return self._shift

    @property
    @_equation("EQ-MC-ESS-001")
    @_equation("EQ-STAT-STREAM-008")
    def effective_sample_size(self) -> float:
        """Return the Kish effective sample size ``(sum w)^2 / sum w^2``.

        Computed as ``S1^2 / S2``; the shift cancels, so no weight is formed.

        Returns:
            ``S1^2 / S2``, clamped to ``[1, positive_count]``; the clamp only
            removes rounding excess (the exact value lies in that range).

        Raises:
            ValueError: If no weight is positive.

        Equation:
            [EQ-STAT-STREAM-008], [EQ-MC-ESS-001].

        References:
            [EQ-MC-ESS-001].

        """
        self._require_positive()
        ess = self._s1 * self._s1 / self._s2
        return min(max(ess, 1.0), float(self.positive_count))

    @property
    @_equation("EQ-STAT-STREAM-008")
    def max_normalized_weight(self) -> float:
        """Return ``max_i w_i / sum_i w_i``.

        Computed as ``1 / S1``.

        Returns:
            A number in ``(0, 1]``.

        Raises:
            ValueError: If no weight is positive.

        Equation:
            [EQ-STAT-STREAM-008].

        References:
            [EQ-STAT-STREAM-008].

        """
        self._require_positive()
        return 1.0 / self._s1

    @_equation("EQ-STAT-STREAM-008")
    def normalized_weight(self, log_weight: float) -> float:
        """Return ``w / sum_i w_i`` for one log-weight.

        Args:
            log_weight: ``log w`` of the weight, finite or ``-inf``.

        Returns:
            ``exp(log_weight - m) / S1``; ``0`` for ``-inf``. The shift
            cancels, so the relative error does not grow with ``|m|``, and
            for ``log_max_weight`` the value is :attr:`max_normalized_weight`.

        Raises:
            TypeError: If the value is not real.
            ValueError: If no weight is positive or the value is NaN or
                ``+inf``.
            OverflowError: If ``log_weight`` exceeds ``log_max_weight`` by
                more than about 709 (the weight is then not a member of the
                stream and its ratio is not representable).

        Equation:
            [EQ-STAT-STREAM-008].

        References:
            [EQ-STAT-STREAM-008].

        """
        self._require_positive()
        value = _real_or_nonfinite(log_weight, name="log_weight")
        if math.isnan(value) or value == math.inf:
            raise ValueError("log_weight must not be NaN or +inf")
        if value == -math.inf:
            return 0.0
        return math.exp(value - self._shift) / self._s1

    @_equation("EQ-STAT-STREAM-012")
    def to_state(self) -> dict[str, object]:
        """Return the state as plain JSON data (no pickle).

        Returns:
            Mapping with ``schema_version``, ``type``, ``nonfinite_policy``,
            ``count``, ``zero_count``, ``shift``, ``shifted_sum`` (``S1``),
            ``shifted_sum_squares`` (``S2``) and ``excluded``; floats are
            exact hexadecimal strings.

        Equation:
            [EQ-STAT-STREAM-012].

        References:
            [EQ-STAT-STREAM-012].

        """
        return {
            "schema_version": ACCUMULATOR_STATE_VERSION,
            "type": "LogWeightAccumulator",
            "nonfinite_policy": self._policy,
            "count": self._count,
            "zero_count": self._zeros,
            "shift": encode_float(self._shift),
            "shifted_sum": encode_float(self._s1),
            "shifted_sum_squares": encode_float(self._s2),
            "excluded": _excluded_state(self._excluded),
        }

    @classmethod
    @_equation("EQ-STAT-STREAM-012")
    def from_state(cls, state: object) -> LogWeightAccumulator:
        """Rebuild an accumulator from :meth:`to_state` output.

        Args:
            state: Mapping from :meth:`to_state`, possibly passed through
                :func:`json.dumps` and :func:`json.loads`.

        Returns:
            The accumulator, with the bits of the saved one.

        Raises:
            AccumulatorStateError: If the state has the wrong type tag,
                version, field set, field type or value, or cannot come from
                pushes and merges (a negative count, more zero weights than
                weights, a ``-inf`` exclusion, a shifted sum below one or above
                the number of positive weights, ``S1^2`` above
                ``n S2``, a non-zero shift or sum with no positive weight,
                exclusions under the policy ``"raise"``).

        Equation:
            [EQ-STAT-STREAM-012].

        References:
            [EQ-STAT-STREAM-012].

        """
        reader = StateReader(
            state, _LOG_WEIGHT_FIELDS, type_name="LogWeightAccumulator"
        )
        policy = reader.text("nonfinite_policy", _NONFINITE_POLICIES)
        count = reader.integer("count")
        zeros = reader.integer("zero_count")
        shift = reader.real("shift")
        s1 = reader.real("shifted_sum")
        s2 = reader.real("shifted_sum_squares")
        excluded = _read_excluded(reader, "excluded")
        if excluded.negative_infinity:
            raise reader.refuse(
                "excluded", "negative_infinity must be 0: -inf is a zero weight"
            )
        if policy == "raise" and excluded.total:
            raise reader.refuse("excluded", "must be zero under the policy 'raise'")
        if zeros > count:
            raise reader.refuse(
                "zero_count", f"must not exceed count {count}, got {zeros}"
            )
        positive = count - zeros
        if positive == 0:
            for name, value in (
                ("shift", shift),
                ("shifted_sum", s1),
                ("shifted_sum_squares", s2),
            ):
                if not _plus_zero(value):
                    raise reader.refuse(
                        name, f"must be +0.0 with no positive weight, got {value!r}"
                    )
        else:
            slack = 1.0 + 1e-6
            if s1 < 1.0 or s1 > positive * slack:
                raise reader.refuse(
                    "shifted_sum",
                    f"must lie in [1, {positive}] (positive weights), got {s1!r}",
                )
            if s2 < 1.0 or s2 > s1 * slack:
                raise reader.refuse(
                    "shifted_sum_squares",
                    f"must lie in [1, shifted_sum {s1!r}], got {s2!r}",
                )
            if s1 * s1 > positive * s2 * slack:
                raise reader.refuse(
                    "shifted_sum",
                    "squared exceeds count of positive weights times "
                    "shifted_sum_squares (effective sample size above n)",
                )
        result = cls(nonfinite=policy)
        result._count = count
        result._zeros = zeros
        result._shift = shift
        result._s1 = s1
        result._s2 = s2
        result._excluded = excluded
        return result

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
            non-finite log-weights when there are any.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        tail = ""
        if self._excluded.total:
            tail = f", nonfinite_excluded={self._excluded.total}"
        if self._s1 == 0.0:
            return (
                f"LogWeightAccumulator(count={self._count}, zeros={self._zeros}{tail})"
            )
        return (
            f"LogWeightAccumulator(count={self._count}, zeros={self._zeros}, "
            f"log_total_weight={self.log_total_weight!r}{tail})"
        )
