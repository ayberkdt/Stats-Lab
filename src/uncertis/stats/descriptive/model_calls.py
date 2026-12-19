"""A mergeable counter of model calls, failures by class and non-finite results.

A study that calls an expensive model many times must not lose the calls that
did not return a usable number: a sample whose model raised, or returned NaN or
an infinity, is not a value, but it is a call that was paid for and an outcome
that an estimate of the success region depends on. :class:`ModelCallCounter`
keeps one count per outcome class (success, declared failure, undeclared
failure, non-finite result). ``calls`` is *defined* as their sum
[EQ-STAT-STREAM-011], so the identity holds by construction; what the counter
guarantees is that a call made through :meth:`ModelCallCounter.evaluate` is
counted in one class even when the model raises, and a call recorded with the
``record`` methods is counted once. A call that bypasses both is not counted.
Two counters add exactly, so counters of parallel blocks combine into the
counter of the whole study in any order. All counts are Python integers, so the
merge has no rounding.

A failure is recorded under the name of a *declared* class. The declaration is
a list of names given at construction (for example ``"ConvergenceError"``); a
failure of an undeclared kind is never dropped but goes to the reserved bucket
``"undeclared"``. :meth:`ModelCallCounter.evaluate` runs a model, catches the
exception classes the caller names, and counts the rest as undeclared before
re-raising, so a caller that swallows the exception later still finds the call
counted. Any ``BaseException`` that ends a call, ``KeyboardInterrupt`` and
``SystemExit`` included, is counted as undeclared and raised again: the counter
reflects the calls that were started, and an interrupted call is not a success.

The counter says how many calls failed; it does not decide whether dropping
the failed samples is harmless. An estimate computed from the successes alone
describes the successful sub-population. Use :meth:`require_all_succeeded` to
turn any failure into an error.

This module is experimental: names and signatures may change in a minor
release.

References:
    [EQ-STAT-STREAM-011]. The counter is bookkeeping, a derived rule with no
    published source.

"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.stats.descriptive.accumulator_state import (
    ACCUMULATOR_STATE_VERSION,
    StateReader,
)
from uncertis.stats.descriptive.streaming import (
    NonFiniteCounts,
    _excluded_state,
    _read_excluded,
    _real_or_nonfinite,
)

__all__ = ["UNDECLARED_FAILURE", "ModelCallCounter"]

#: Name of the failure bucket for exceptions that were not declared.
UNDECLARED_FAILURE = "undeclared"


@_equation("EQ-STAT-STREAM-011")
def _check_names(names: Iterable[str]) -> tuple[str, ...]:
    """Validate the declared failure-class names and return them sorted.

    Args:
        names: Candidate names.

    Returns:
        The names as a sorted tuple.

    Raises:
        TypeError: If a name is not a string.
        ValueError: If a name is empty, equals the reserved name
            ``"undeclared"``, or appears twice.

    References:
        [EQ-STAT-STREAM-011]. No mathematical equation is evaluated.

    """
    checked: list[str] = []
    for name in names:
        if not isinstance(name, str):
            raise TypeError("failure class names must be strings")
        if not name:
            raise ValueError("failure class names must not be empty")
        if name == UNDECLARED_FAILURE:
            raise ValueError(
                f"{UNDECLARED_FAILURE!r} is reserved for undeclared failures"
            )
        if name in checked:
            raise ValueError(f"failure class {name!r} is declared twice")
        checked.append(name)
    return tuple(sorted(checked))


class ModelCallCounter:
    """Mergeable counts of calls, successes, failures by class and non-finite results.

    Each recorded call is counted once: as a success (a finite real result),
    as a failure of a declared class or of the reserved class
    ``"undeclared"``, or as a non-finite result (NaN, ``+inf`` or ``-inf``,
    counted by kind in :class:`NonFiniteCounts`). ``calls`` is defined as
    ``successes + failures + nonfinite_counts.total`` [EQ-STAT-STREAM-011], so
    the identity holds by construction; a call that is never recorded (it did
    not go through :meth:`evaluate` or a ``record`` method) is not in it.

    Args:
        failure_classes: Names of the failure kinds this study expects, for
            example ``("ConvergenceError", "TimeoutError")``. Names are
            unique, non-empty and different from ``"undeclared"``.

    References:
        [EQ-STAT-STREAM-011].

    """

    __slots__ = ("_names", "_successes", "_failures", "_nonfinite")

    @_equation("EQ-STAT-STREAM-011")
    def __init__(self, failure_classes: Iterable[str] = ()) -> None:
        """Create an empty counter with a declared set of failure classes.

        Args:
            failure_classes: Names of the declared failure kinds.

        Raises:
            TypeError: If a name is not a string.
            ValueError: If a name is empty, reserved or repeated.

        References:
            [EQ-STAT-STREAM-011]. No mathematical equation is evaluated.

        """
        self._names = _check_names(failure_classes)
        self._successes = 0
        self._failures = dict.fromkeys((*self._names, UNDECLARED_FAILURE), 0)
        self._nonfinite = NonFiniteCounts()

    @property
    @_equation("EQ-STAT-STREAM-011")
    def failure_classes(self) -> tuple[str, ...]:
        """Return the declared failure-class names, sorted.

        Returns:
            Tuple of names, without ``"undeclared"``.

        References:
            [EQ-STAT-STREAM-011]. No mathematical equation is evaluated.

        """
        return self._names

    @property
    @_equation("EQ-STAT-STREAM-011")
    def calls(self) -> int:
        """Return the number of calls recorded.

        Returns:
            ``successes + failures + nonfinite_counts.total``.

        Equation:
            [EQ-STAT-STREAM-011].

        References:
            [EQ-STAT-STREAM-011].

        """
        return self._successes + self.failures + self._nonfinite.total

    @property
    @_equation("EQ-STAT-STREAM-011")
    def successes(self) -> int:
        """Return the number of calls that returned a finite real number.

        Returns:
            Non-negative integer count.

        References:
            [EQ-STAT-STREAM-011]. No mathematical equation is evaluated.

        """
        return self._successes

    @property
    @_equation("EQ-STAT-STREAM-011")
    def failures(self) -> int:
        """Return the number of failed calls of every class.

        Returns:
            Sum of :attr:`failure_counts`.

        References:
            [EQ-STAT-STREAM-011]. No mathematical equation is evaluated.

        """
        return sum(self._failures.values())

    @property
    @_equation("EQ-STAT-STREAM-011")
    def failure_counts(self) -> dict[str, int]:
        """Return the failures by class, the undeclared bucket included.

        Returns:
            A new mapping from each declared name and ``"undeclared"`` to its
            count (zero entries are kept).

        References:
            [EQ-STAT-STREAM-011]. No mathematical equation is evaluated.

        """
        return dict(self._failures)

    @property
    @_equation("EQ-STAT-STREAM-011")
    def nonfinite_counts(self) -> NonFiniteCounts:
        """Return the non-finite results counted by kind.

        Returns:
            NaN, ``+inf`` and ``-inf`` counts.

        References:
            [EQ-STAT-STREAM-011]. No mathematical equation is evaluated.

        """
        return self._nonfinite

    @_equation("EQ-STAT-STREAM-011")
    def record_success(self) -> None:
        """Record one call that returned a usable (finite real) result.

        References:
            [EQ-STAT-STREAM-011]. No mathematical equation is evaluated.

        """
        self._successes += 1

    @_equation("EQ-STAT-STREAM-011")
    def record_failure(self, kind: str) -> None:
        """Record one failed call.

        Args:
            kind: A declared failure-class name, or ``"undeclared"``.

        Raises:
            ValueError: If ``kind`` is neither declared nor ``"undeclared"``.
                Nothing is recorded then, so the caller must declare the class
                (or record it as undeclared) rather than lose the call.

        References:
            [EQ-STAT-STREAM-011]. No mathematical equation is evaluated.

        """
        if kind not in self._failures:
            raise ValueError(
                f"failure class {kind!r} is not declared; declared: "
                f"{list(self._names)} (or {UNDECLARED_FAILURE!r})"
            )
        self._failures[kind] += 1

    @_equation("EQ-STAT-STREAM-011")
    def record_nonfinite(self, value: float) -> None:
        """Record one call whose result was NaN or an infinity.

        Args:
            value: The non-finite result.

        Raises:
            TypeError: If ``value`` is not a real number.
            ValueError: If ``value`` is finite.

        References:
            [EQ-STAT-STREAM-011]. No mathematical equation is evaluated.

        """
        x = _real_or_nonfinite(value, name="value")
        if math.isfinite(x):
            raise ValueError("value is finite; use record_success or record")
        self._nonfinite = self._nonfinite.with_value(x)

    @_equation("EQ-STAT-STREAM-011")
    def record(self, value: float) -> bool:
        """Record the result of one call: a success if finite, else non-finite.

        Args:
            value: The model result, a real number.

        Returns:
            ``True`` if the result was finite (a success), ``False`` if it was
            NaN or an infinity (counted as a non-finite result).

        Raises:
            TypeError: If ``value`` is not a real number (nothing is
                recorded).
            OverflowError: If ``value`` is an integer too large for a double
                (nothing is recorded).

        References:
            [EQ-STAT-STREAM-011]. No mathematical equation is evaluated.

        """
        x = _real_or_nonfinite(value, name="value")
        if math.isfinite(x):
            self._successes += 1
            return True
        self._nonfinite = self._nonfinite.with_value(x)
        return False

    @_equation("EQ-STAT-STREAM-011")
    def evaluate(
        self,
        model: Callable[..., Any],
        *args: Any,
        catch: Iterable[type[Exception]] = (),
        **kwargs: Any,
    ) -> Any:
        """Call ``model`` and record the outcome of the call.

        A finite real result is a success and a NaN or infinity a non-finite
        result; both are returned as they are. An exception that is an
        instance of a class in ``catch`` is recorded under the name of the
        first such class and ``None`` is returned. Any other exception, a
        ``BaseException`` such as ``KeyboardInterrupt`` included, and a result
        that cannot be recorded (not a real number, or an integer too large
        for a double) is recorded as undeclared and raised again, so the call
        is counted even if the caller handles the error.

        Args:
            model: The callable to run.
            *args: Positional arguments for ``model``.
            catch: Exception classes that count as declared failures, as a
                sequence or any iterable (it is read once); the name of each
                (``__name__``) must be one of :attr:`failure_classes`.
            **kwargs: Keyword arguments for ``model``.

        Returns:
            The model result, or ``None`` after a caught failure.

        Raises:
            ValueError: If a class in ``catch`` is not declared (raised before
                the model runs).
            TypeError: If ``catch`` is a single class or holds something that
                is not an exception class (before the model runs), or the
                model returned a non-real value.
            OverflowError: If the model returned an integer too large for a
                double (counted as undeclared).

        References:
            [EQ-STAT-STREAM-011]. No mathematical equation is evaluated.

        """
        if isinstance(catch, type):
            raise TypeError("catch must be a sequence of exception classes")
        catch = tuple(catch)
        for cls in catch:
            if not (isinstance(cls, type) and issubclass(cls, Exception)):
                raise TypeError("catch must hold exception classes")
            if cls.__name__ not in self._names:
                raise ValueError(
                    f"exception class {cls.__name__!r} is not declared; "
                    f"declared: {list(self._names)}"
                )
        try:
            value = model(*args, **kwargs)
        except BaseException as exc:
            if isinstance(exc, Exception):
                for cls in catch:
                    if isinstance(exc, cls):
                        self._failures[cls.__name__] += 1
                        return None
            self._failures[UNDECLARED_FAILURE] += 1
            raise
        try:
            self.record(value)
        except Exception:
            self._failures[UNDECLARED_FAILURE] += 1
            raise
        return value

    @_equation("EQ-STAT-STREAM-011")
    def require_all_succeeded(self) -> None:
        """Raise unless every recorded call was a success.

        Raises:
            ValueError: If any call failed or returned a non-finite result;
                the message gives the counts.

        References:
            [EQ-STAT-STREAM-011]. No mathematical equation is evaluated.

        """
        if self.failures or self._nonfinite.total:
            raise ValueError(
                f"{self.failures} failed call(s) and {self._nonfinite.total} "
                f"non-finite result(s) among {self.calls} call(s)"
            )

    @_equation("EQ-STAT-STREAM-011")
    def merge(self, other: ModelCallCounter) -> ModelCallCounter:
        """Return the counter of the two studies together.

        Every count adds exactly (integers), so the result does not depend on
        the order of merging.

        Args:
            other: Counter of a disjoint set of calls with the same declared
                failure classes.

        Returns:
            New counter; operands are unchanged.

        Raises:
            TypeError: If ``other`` is not a :class:`ModelCallCounter`.
            ValueError: If the declared failure classes differ.

        Equation:
            [EQ-STAT-STREAM-011].

        References:
            [EQ-STAT-STREAM-011].

        """
        if not isinstance(other, ModelCallCounter):
            raise TypeError("other must be a ModelCallCounter")
        if other._names != self._names:
            raise ValueError(
                f"cannot merge counters with different failure classes: "
                f"{list(self._names)} and {list(other._names)}"
            )
        result = ModelCallCounter(self._names)
        result._successes = self._successes + other._successes
        result._failures = {
            kind: count + other._failures[kind]
            for kind, count in self._failures.items()
        }
        result._nonfinite = self._nonfinite.plus(other._nonfinite)
        return result

    @_equation("EQ-STAT-STREAM-012")
    def to_state(self) -> dict[str, object]:
        """Return the state as plain JSON data (no pickle).

        Returns:
            Mapping with ``schema_version``, ``type``, ``failure_classes``,
            ``calls``, ``successes``, ``failures`` (by class, ``"undeclared"``
            included) and ``nonfinite`` (NaN, ``+inf``, ``-inf`` counts).

        Equation:
            [EQ-STAT-STREAM-012].

        References:
            [EQ-STAT-STREAM-012].

        """
        return {
            "schema_version": ACCUMULATOR_STATE_VERSION,
            "type": "ModelCallCounter",
            "failure_classes": list(self._names),
            "calls": self.calls,
            "successes": self._successes,
            "failures": dict(self._failures),
            "nonfinite": _excluded_state(self._nonfinite),
        }

    @classmethod
    @_equation("EQ-STAT-STREAM-012")
    def from_state(cls, state: object) -> ModelCallCounter:
        """Rebuild a counter from :meth:`to_state` output.

        Args:
            state: Mapping from :meth:`to_state`, possibly passed through
                :func:`json.dumps` and :func:`json.loads`.

        Returns:
            The counter.

        Raises:
            AccumulatorStateError: If the state has the wrong type tag,
                version, field set or field type, a negative count, a failure
                table that does not match the declared classes, or ``calls``
                that is not ``successes + failures + non-finite results``.

        Equation:
            [EQ-STAT-STREAM-012].

        References:
            [EQ-STAT-STREAM-012].

        """
        reader = StateReader(
            state,
            ("failure_classes", "calls", "successes", "failures", "nonfinite"),
            type_name="ModelCallCounter",
        )
        raw = reader.items("failure_classes")
        for index, item in enumerate(raw):
            if not isinstance(item, str):
                raise reader.refuse(
                    "failure_classes", f"entry {index} must be a string, got {item!r}"
                )
        try:
            names = _check_names([str(item) for item in raw])
        except ValueError as exc:
            raise reader.refuse("failure_classes", str(exc)) from exc
        if list(names) != raw:
            raise reader.refuse(
                "failure_classes", f"must be sorted and unique, got {raw!r}"
            )
        calls = reader.integer("calls")
        successes = reader.integer("successes")
        table = reader.section("failures", (*names, UNDECLARED_FAILURE))
        failures = {kind: table.integer(kind) for kind in (*names, UNDECLARED_FAILURE)}
        nonfinite = _read_excluded(reader, "nonfinite")
        total = successes + sum(failures.values()) + nonfinite.total
        if calls != total:
            raise reader.refuse(
                "calls",
                f"must equal successes + failures + non-finite results = {total}, "
                f"got {calls}",
            )
        result = cls(names)
        result._successes = successes
        result._failures = failures
        result._nonfinite = nonfinite
        return result

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model: object.__repr__",
        review="locator_checked",
        relation="background",
        note="Python special-method protocol for this definition.",
    )
    def __repr__(self) -> str:
        """Return a compact description of the counter.

        Returns:
            Readable representation with the counts.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return (
            f"ModelCallCounter(calls={self.calls}, successes={self._successes}, "
            f"failures={self.failures}, "
            f"nonfinite={self._nonfinite.total})"
        )
