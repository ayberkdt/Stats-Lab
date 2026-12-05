"""An evaluation context that caches values and derivatives at one exact point.

A model evaluation (a value, a gradient, a product with a direction) is
expensive and is often asked for twice at the same point: a line search and the
convergence test, a gradient and a Hessian product, a check and a solve. An
:class:`EvaluationContext` remembers each answer under the key

    (kind, bytes of the point, bytes of the direction)

inside one :class:`EvaluationKey` of *environment* fields: model version, draw
identifier, fidelity, mesh, units and backend. The point is compared by its
exact IEEE-754 bytes: ``0.0`` and ``-0.0`` are different points and a point
that differs in the last bit is a different point; no tolerance is applied, so
a hit returns exactly what the callback returned for exactly that input.

What the context refuses to do is as important as what it stores:

* A change of any environment field invalidates every entry
  (:meth:`EvaluationContext.set_key`); entries are never served under another
  key. A caller that passes the key it believes is current
  (``expected_key``) or holds an old record
  (:meth:`EvaluationContext.check_fresh`) gets a
  :class:`StaleEvaluationError`, not a silent refresh.
* A callback that returns a non-finite value never yields a successful record
  and is never stored; a callback that raises is not stored either.
* A context belongs to the thread that created it; a call from another thread
  raises :class:`ThreadOwnershipError`. Each thread makes its own context with
  :meth:`EvaluationContext.spawn`, which copies only the immutable key. No
  mutable state is shared across threads.

Counters keep apart the **lookups**, the **hits**, the **misses** (entries that
were not there) and the **calls** (actual invocations of a callback). They are
equal in the plain case and differ when one call fills several kinds
(:meth:`EvaluationContext.evaluate_joint`), when a call fails, and when a hit
saves a call.

Assumptions:
    A callback is a deterministic function of the point, the direction and the
    environment fields: the cache cannot see state that is not in the key
    (a global that the model reads, a random generator it advances). Put every
    such input into the key.

Common pitfalls:
    - Mutable results are copied to tuples of floats on the way in and out, so
      a caller cannot corrupt an entry; the cost is a copy per hit.
    - A count of ``misses`` is not a count of model evaluations: use
      ``calls``.
    - A key field must be hashable and must not be a float ``NaN`` (``NaN``
      is not equal to itself, so no key could ever match).

Experimental (unreleased; ADR-0432).

References:
    [REF-PYTHON-DATAMODEL]. Document 01 of the
    mathematical-infrastructure specification (evaluation context).

"""

from __future__ import annotations

import math
import struct
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

__all__ = [
    "CacheStatistics",
    "EvaluationContext",
    "EvaluationKey",
    "EvaluationRecord",
    "StaleEvaluationError",
    "ThreadOwnershipError",
    "point_bytes",
]


class StaleEvaluationError(RuntimeError):
    """A record or an expected key does not belong to the current environment.

    References:
        [REF-PYTHON-EXCEPTIONS]. No mathematical equation is evaluated.

    """


class ThreadOwnershipError(RuntimeError):
    """A context was used from a thread other than the one that created it.

    References:
        [REF-PYTHON-EXCEPTIONS]. No mathematical equation is evaluated.

    """


def _field(value: object, name: str) -> object:
    """Validate one environment field: hashable and not a float NaN.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    try:
        hash(value)
    except TypeError as error:
        raise TypeError(f"{name} must be hashable") from error
    if isinstance(value, float) and math.isnan(value):
        raise ValueError(f"{name} must not be NaN (NaN never equals itself)")
    return value


@dataclass(frozen=True, slots=True)
class EvaluationKey:
    """The environment under which a cached evaluation is valid.

    Every field defaults to ``None`` ("not applicable"). Two keys are equal
    exactly when all six fields are equal.

    Attributes:
        model_version: Version of the model (a string, an integer or a hash).
        draw_id: Identifier of the random draw or scenario.
        fidelity: Fidelity level of the model.
        mesh: Mesh or discretization identifier.
        units: Unit system of the inputs and outputs.
        backend: Numerical backend (``"python"``, ``"numpy"``, ...).

    Raises:
        TypeError: If a field is not hashable.
        ValueError: If a field is a float ``NaN``.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """

    model_version: object = None
    draw_id: object = None
    fidelity: object = None
    mesh: object = None
    units: object = None
    backend: object = None

    def __post_init__(self) -> None:
        """Validate every field.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        for name in (
            "model_version",
            "draw_id",
            "fidelity",
            "mesh",
            "units",
            "backend",
        ):
            _field(getattr(self, name), name)


def point_bytes(values: Sequence[float]) -> bytes:
    """Return the exact little-endian IEEE-754 bytes of a finite point.

    Args:
        values: A sequence of finite real numbers.

    Returns:
        ``8 * len(values)`` bytes; two points have equal bytes exactly when
        they are equal as sequences of doubles and have the same signs of zero.

    Raises:
        TypeError: If ``values`` is not a sequence of real numbers.
        ValueError: If an entry is not finite.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    if isinstance(values, str | bytes) or not isinstance(values, Sequence):
        raise TypeError("a point must be a sequence of real numbers")
    floats: list[float] = []
    for index, item in enumerate(values):
        if isinstance(item, bool) or not isinstance(item, int | float):
            raise TypeError(f"point[{index}] must be a real number")
        number = float(item)
        if not math.isfinite(number):
            raise ValueError(f"point[{index}] must be finite")
        floats.append(number)
    return struct.pack(f"<{len(floats)}d", *floats)


@dataclass(frozen=True, slots=True)
class EvaluationRecord:
    """The outcome of one cached evaluation.

    Attributes:
        kind: The label of the evaluation (``"value"``, ``"gradient"``, ...).
        status: ``"converged"`` for a finite result and ``"nonfinite"`` for a
            result with a NaN or infinite entry (common vocabulary; only
            ``"converged"`` is a success).
        value: The result as a tuple of floats, or ``None`` when the status is
            ``"nonfinite"``.
        key: The environment key under which it was computed or found.
        from_cache: ``True`` for a hit.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """

    kind: str
    status: str
    value: tuple[float, ...] | None
    key: EvaluationKey
    from_cache: bool


@dataclass(frozen=True, slots=True)
class CacheStatistics:
    """Counters of one :class:`EvaluationContext`.

    Attributes:
        lookups: Entries asked for (one per kind of every call).
        hits: Lookups answered from the cache.
        misses: Lookups that found no entry.
        calls: Actual invocations of a callback (including failed ones).
        failures: Callbacks that raised.
        nonfinite: Callback results with a non-finite entry (not stored).
        stores: Entries written.
        evictions: Entries dropped to respect ``max_entries``.
        invalidations: Key changes that emptied the cache.
        entries: Entries held now.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """

    lookups: int
    hits: int
    misses: int
    calls: int
    failures: int
    nonfinite: int
    stores: int
    evictions: int
    invalidations: int
    entries: int


def _as_tuple(result: object) -> tuple[float, ...]:
    """Normalize a callback result to a tuple of floats (not yet checked finite).

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    if isinstance(result, bool):
        raise TypeError("a callback must return a real number or a sequence")
    if isinstance(result, int | float):
        return (float(result),)
    if isinstance(result, str | bytes) or not isinstance(result, Sequence):
        raise TypeError("a callback must return a real number or a sequence")
    out: list[float] = []
    for index, item in enumerate(result):
        if isinstance(item, bool) or not isinstance(item, int | float):
            raise TypeError(f"callback result[{index}] must be a real number")
        out.append(float(item))
    return tuple(out)


class EvaluationContext:
    """A per-thread cache of evaluations at exact points, keyed on the environment.

    Args:
        key: The initial environment (default: all fields ``None``).
        max_entries: Optional bound on the number of entries; the oldest entry
            is dropped first (counted in ``evictions``). ``None`` is unbounded.

    Raises:
        ValueError: If ``max_entries`` is not a positive integer.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """

    def __init__(
        self, key: EvaluationKey | None = None, *, max_entries: int | None = None
    ) -> None:
        """Create an empty context owned by the calling thread.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        if key is not None and not isinstance(key, EvaluationKey):
            raise TypeError("key must be an EvaluationKey")
        if max_entries is not None and (
            isinstance(max_entries, bool)
            or not isinstance(max_entries, int)
            or max_entries < 1
        ):
            raise ValueError("max_entries must be a positive integer or None")
        self._key = key if key is not None else EvaluationKey()
        self._max_entries = max_entries
        self._entries: dict[tuple[str, bytes, bytes], tuple[float, ...]] = {}
        self._owner = threading.get_ident()
        self._counts = {
            "lookups": 0,
            "hits": 0,
            "misses": 0,
            "calls": 0,
            "failures": 0,
            "nonfinite": 0,
            "stores": 0,
            "evictions": 0,
            "invalidations": 0,
        }

    def _check_thread(self) -> None:
        """Refuse use from a thread other than the owner.

        References:
            [REF-PYTHON-EXCEPTIONS]. No mathematical equation is evaluated.

        """
        if threading.get_ident() != self._owner:
            raise ThreadOwnershipError(
                "this EvaluationContext belongs to another thread; "
                "make one per thread with spawn()"
            )

    @property
    def key(self) -> EvaluationKey:
        """The current environment key.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return self._key

    def statistics(self) -> CacheStatistics:
        """Return the counters.

        Returns:
            A :class:`CacheStatistics` snapshot.

        Raises:
            ThreadOwnershipError: From a thread other than the owner.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        self._check_thread()
        return CacheStatistics(entries=len(self._entries), **self._counts)

    def spawn(self) -> EvaluationContext:
        """Make an empty context with the same key, owned by the calling thread.

        Only the immutable key is read from this context; the new context
        shares no entry, counter or lock with it. Call it in the thread that
        will use the new context.

        Returns:
            A new :class:`EvaluationContext`.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return EvaluationContext(self._key, max_entries=self._max_entries)

    def set_key(self, key: EvaluationKey) -> bool:
        """Change the environment; any difference empties the cache.

        Args:
            key: The new environment key.

        Returns:
            ``True`` if the key changed (and the cache was emptied).

        Raises:
            TypeError: If ``key`` is not an :class:`EvaluationKey`.
            ThreadOwnershipError: From a thread other than the owner.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        self._check_thread()
        if not isinstance(key, EvaluationKey):
            raise TypeError("key must be an EvaluationKey")
        if key == self._key:
            return False
        self._key = key
        self._entries.clear()
        self._counts["invalidations"] += 1
        return True

    def update_key(self, **changes: object) -> bool:
        """Change some environment fields; see :meth:`set_key`.

        Args:
            **changes: Any of ``model_version``, ``draw_id``, ``fidelity``,
                ``mesh``, ``units``, ``backend``.

        Returns:
            ``True`` if the key changed.

        Raises:
            TypeError: For an unknown field name.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        self._check_thread()
        return self.set_key(replace(self._key, **changes))

    def check_fresh(self, record: EvaluationRecord) -> EvaluationRecord:
        """Return ``record`` if it belongs to the current key, else refuse.

        Args:
            record: A record obtained earlier from this or another context.

        Returns:
            The same record.

        Raises:
            StaleEvaluationError: If its key differs from the current key.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        self._check_thread()
        if record.key != self._key:
            raise StaleEvaluationError(
                f"record of kind {record.kind!r} was computed under {record.key!r}, "
                f"but the current environment is {self._key!r}"
            )
        return record

    def evaluate(
        self,
        kind: str,
        point: Sequence[float],
        compute: Callable[[], object],
        *,
        direction: Sequence[float] | None = None,
        expected_key: EvaluationKey | None = None,
    ) -> EvaluationRecord:
        """Return the cached evaluation or compute, check and store it.

        Args:
            kind: Label of the evaluation (``"value"``, ``"gradient"``,
                ``"jvp"``, ...). Different kinds are different entries.
            point: Finite point; compared by its exact bytes.
            compute: Callable with no argument that returns a real number or a
                sequence of real numbers for this point (close over the point
                and the direction).
            direction: Optional finite direction (or cotangent); part of the
                entry key.
            expected_key: The environment the caller believes is current; a
                mismatch raises :class:`StaleEvaluationError`.

        Returns:
            An :class:`EvaluationRecord`. Its status is ``"nonfinite"`` (and
            nothing is stored) when the result has a non-finite entry.

        Raises:
            StaleEvaluationError: If ``expected_key`` differs from the key.
            ThreadOwnershipError: From a thread other than the owner.
            TypeError: If the callback returns something that is not a number
                or a sequence of numbers.
            ValueError: If the point or direction is not finite.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        records = self.evaluate_joint(
            (kind,),
            point,
            lambda: {kind: compute()},
            direction=direction,
            expected_key=expected_key,
        )
        return records[kind]

    def evaluate_joint(
        self,
        kinds: Sequence[str],
        point: Sequence[float],
        compute: Callable[[], Mapping[str, object]],
        *,
        direction: Sequence[float] | None = None,
        expected_key: EvaluationKey | None = None,
    ) -> dict[str, EvaluationRecord]:
        """Evaluate several kinds with at most one callback call.

        If every requested kind is cached nothing is called. Otherwise
        ``compute`` is called once; it must return a mapping with an entry for
        each requested kind (extra entries are ignored). Each kind that was
        missing counts as a miss, the one invocation counts as one call.

        Args:
            kinds: Distinct labels to return.
            point: Finite point.
            compute: Callable returning ``{kind: result}`` for the kinds.
            direction: Optional finite direction shared by the kinds.
            expected_key: See :meth:`evaluate`.

        Returns:
            A dictionary from kind to :class:`EvaluationRecord`. A kind whose
            result is non-finite has status ``"nonfinite"`` and is not stored.

        Raises:
            StaleEvaluationError: If ``expected_key`` differs from the key.
            ThreadOwnershipError: From a thread other than the owner.
            ValueError: For duplicate kinds, a missing result or a non-finite
                point or direction.
            TypeError: For a callback result that is not numeric.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        self._check_thread()
        names = tuple(kinds)
        if not names or len(set(names)) != len(names):
            raise ValueError("kinds must be a non-empty sequence of distinct labels")
        if expected_key is not None and expected_key != self._key:
            raise StaleEvaluationError(
                f"expected environment {expected_key!r} but the context holds "
                f"{self._key!r}; call set_key to invalidate explicitly"
            )
        p_bytes = point_bytes(point)
        d_bytes = b"" if direction is None else point_bytes(direction)
        self._counts["lookups"] += len(names)
        found: dict[str, tuple[float, ...]] = {}
        for name in names:
            entry = self._entries.get((name, p_bytes, d_bytes))
            if entry is not None:
                found[name] = entry
        self._counts["hits"] += len(found)
        missing = [name for name in names if name not in found]
        self._counts["misses"] += len(missing)
        out: dict[str, EvaluationRecord] = {
            name: EvaluationRecord(name, "converged", found[name], self._key, True)
            for name in found
        }
        if missing:
            self._counts["calls"] += 1
            try:
                produced = compute()
            except BaseException:
                self._counts["failures"] += 1
                raise
            for name in missing:
                if name not in produced:
                    raise ValueError(f"the callback returned no result for {name!r}")
                values = _as_tuple(produced[name])
                if all(math.isfinite(v) for v in values):
                    self._store((name, p_bytes, d_bytes), values)
                    out[name] = EvaluationRecord(
                        name, "converged", values, self._key, False
                    )
                else:
                    self._counts["nonfinite"] += 1
                    out[name] = EvaluationRecord(
                        name, "nonfinite", None, self._key, False
                    )
        return {name: out[name] for name in names}

    def _store(
        self, entry_key: tuple[str, bytes, bytes], values: tuple[float, ...]
    ) -> None:
        """Write one entry, evicting the oldest when the bound is reached.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        if (
            self._max_entries is not None
            and entry_key not in self._entries
            and len(self._entries) >= self._max_entries
        ):
            oldest = next(iter(self._entries))
            del self._entries[oldest]
            self._counts["evictions"] += 1
        self._entries[entry_key] = values
        self._counts["stores"] += 1
