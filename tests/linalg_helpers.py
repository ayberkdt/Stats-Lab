"""Test helpers of the mathematical-infrastructure contracts (documents 01 and 12).

Four small tools, all built on what the library already provides and none of
them a second implementation of it:

``taylor_scan`` and ``hessian_vector_scan``
    Taylor remainder scans over the steps ``h = 2^-j``: the zeroth-, first-
    and (given the directional curvature) second-order remainders of a scalar
    function and the gradient remainder after subtracting ``h H v``, each with
    its table of slopes ``log2(R(h) / R(h / 2))``. A remainder that is zero
    to rounding is reported as an exact cancellation (valid for a polynomial
    of lower degree), never as a slope.
``adjoint_probe``
    A wrong-transpose probe: the library's
    :func:`~uncertis.numerics.linalg.adjoint_test` on several seeded vector pairs, with
    the worst relative error and the pass flag.
``no_dense_guard``
    A context manager that makes every call of
    :func:`~uncertis.numerics.linalg.materialize` (under the name ``materialize`` in
    any ``uncertis`` module; an aliased import is not patched) raise
    :class:`DenseMaterializationError`, which derives from
    ``AssertionError`` so a solver cannot swallow it with ``except
    ValueError``; the calls are recorded.
``counted`` and ``assert_call_budget``
    The library's :class:`~uncertis.numerics.linalg.CountingOperator` and a check of
    its forward and transpose counts against a budget.

The expected values of the fixtures are not here: they come from
``tests/math_infra_oracles.py``, which imports nothing from ``uncertis``.

References:
    [EQ-LINALG-OP-001], [REF-GRIEWANK-WALTHER-2008, Chapter 3],
    [REF-NOCEDAL-WRIGHT-2006].

"""

from __future__ import annotations

import math
import random
import sys
import warnings
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import ModuleType

from uncertis.numerics.linalg import (
    AdjointTestResult,
    CountingOperator,
    LinearOperator,
    adjoint_test,
    operators,
)

Vector = Sequence[float]


# ---------------------------------------------------------------------------
# Taylor remainder scans
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WindowSlope:
    """The mean slope of a window and the indices that were left out.

    Attributes:
        slope: Mean of the finite slopes of the window.
        used: Indices (into ``RemainderTable.slopes``) that were averaged.
        dropped: Indices of the ``nan`` slopes that were left out.

    """

    slope: float
    used: tuple[int, ...]
    dropped: tuple[int, ...]


@dataclass(frozen=True)
class RemainderTable:
    """The remainders of one order over the scan steps and their slopes.

    Attributes:
        order: Order of the Taylor model that was subtracted (0, 1 or 2).
        steps: The steps ``h = 2^-j`` in decreasing order.
        remainders: ``R(h)`` for every step.
        slopes: ``log2(R(h_k) / R(h_(k+1)))`` for consecutive steps; ``nan``
            where either remainder is not positive.
        scale: Reference size ``max |f|`` used for the exact-zero test.
        exact: Whether every remainder is zero to ``rounding * scale``.

    """

    order: int
    steps: tuple[float, ...]
    remainders: tuple[float, ...]
    slopes: tuple[float, ...]
    scale: float
    exact: bool

    def window_report(self, first: int, last: int) -> WindowSlope:
        """Return the mean finite slope of the window and the slopes dropped.

        A slope is ``nan`` where one of its two remainders is not positive
        (an exact cancellation); such a slope is left out of the mean and its
        index is listed in ``dropped`` instead of vanishing silently.

        Args:
            first: Index of the first slope of the window.
            last: Index after the last slope of the window.

        Returns:
            A :class:`WindowSlope`.

        Raises:
            ValueError: If the window holds no finite slope.

        """
        window = self.slopes[first:last]
        used = tuple(first + k for k, s in enumerate(window) if math.isfinite(s))
        dropped = tuple(first + k for k, s in enumerate(window) if not math.isfinite(s))
        if not used:
            raise ValueError("no finite slope in the window")
        values = [self.slopes[k] for k in used]
        return WindowSlope(math.fsum(values) / len(values), used, dropped)

    def window_slope(self, first: int, last: int, *, strict: bool = False) -> float:
        """Return the mean slope of consecutive steps ``first .. last - 1``.

        The value is the mean of the finite slopes, as before. A window that
        holds ``nan`` slopes (a remainder that is exactly zero) is no longer
        averaged silently: a ``RuntimeWarning`` names the dropped indices, and
        with ``strict=True`` a ``ValueError`` is raised instead.

        Args:
            first: Index of the first slope of the window.
            last: Index after the last slope of the window.
            strict: Refuse a window that holds a ``nan`` slope.

        Returns:
            The mean finite slope.

        Raises:
            ValueError: If the window holds no finite slope, or holds a
                ``nan`` slope and ``strict`` is set.

        """
        report = self.window_report(first, last)
        if report.dropped:
            message = (
                f"slopes at indices {report.dropped} of the window "
                f"[{first}, {last}) are nan and were left out of the mean"
            )
            if strict:
                raise ValueError(message)
            warnings.warn(message, RuntimeWarning, stacklevel=2)
        return report.slope


def _slopes(remainders: Sequence[float]) -> tuple[float, ...]:
    """Return ``log2(R_k / R_(k+1))`` with ``nan`` where undefined."""
    out = []
    for a, b in zip(remainders, remainders[1:], strict=False):
        out.append(math.log2(a / b) if a > 0.0 and b > 0.0 else math.nan)
    return tuple(out)


def taylor_scan(
    function: Callable[[Vector], float],
    x: Vector,
    direction: Vector,
    gradient: Vector,
    *,
    second_derivative: float | None = None,
    levels: range = range(2, 12),
    rounding: float = 1e-12,
) -> dict[int, RemainderTable]:
    """Scan the Taylor remainders of ``f(x + h v)`` over ``h = 2^-j``.

    ``R0(h) = |f(x + h v) - f(x)|``, ``R1(h) = |f(x + h v) - f(x) - h g'v|``
    and, when ``v'Hv`` is given, ``R2(h) = |... - h^2 v'Hv / 2|``. For a
    smooth function with a nonzero leading term the expected slopes are 1, 2
    and 3 before the rounding plateau; a remainder that vanishes (a
    polynomial of low degree) is flagged ``exact``, not given a slope.

    Args:
        function: Scalar function of a vector.
        x: Base point.
        direction: Direction ``v``.
        gradient: Gradient ``g`` at ``x`` (from a route independent of
            ``function``).
        second_derivative: Optional ``v'H(x)v``.
        levels: Exponents ``j`` of the steps ``2^-j``.
        rounding: Relative size below which a remainder counts as zero.

    Returns:
        A dict from the order (0, 1, and 2 when requested) to its table.

    Raises:
        ValueError: If the lengths differ.

    References:
        [REF-NOCEDAL-WRIGHT-2006]. No equation is evaluated beyond the Taylor
        expansion.

    """
    if not (len(x) == len(direction) == len(gradient)):
        raise ValueError("x, direction and gradient must have the same length")
    f0 = function(x)
    slope0 = math.fsum(g * v for g, v in zip(gradient, direction, strict=True))
    steps = tuple(2.0**-j for j in levels)
    values = [
        function([a + h * b for a, b in zip(x, direction, strict=True)]) for h in steps
    ]
    scale = max([abs(f0), *map(abs, values), 1e-300])
    tables: dict[int, RemainderTable] = {}
    models = {0: lambda h: 0.0, 1: lambda h: h * slope0}
    if second_derivative is not None:
        models[2] = lambda h: h * slope0 + 0.5 * h * h * second_derivative
    for order, model in models.items():
        rem = tuple(abs(v - f0 - model(h)) for v, h in zip(values, steps, strict=True))
        tables[order] = RemainderTable(
            order=order,
            steps=steps,
            remainders=rem,
            slopes=_slopes(rem),
            scale=scale,
            exact=all(r <= rounding * scale for r in rem),
        )
    return tables


def hessian_vector_scan(
    gradient: Callable[[Vector], Vector],
    x: Vector,
    direction: Vector,
    hessian_vector: Vector,
    *,
    levels: range = range(2, 12),
    rounding: float = 1e-12,
) -> RemainderTable:
    """Scan ``||g(x + h v) - g(x) - h H v||`` over ``h = 2^-j`` (slope 2).

    Args:
        gradient: Gradient callback.
        x: Base point.
        direction: Direction ``v``.
        hessian_vector: ``H(x) v`` from a route independent of ``gradient``.
        levels: Exponents of the steps.
        rounding: Relative size below which the remainder counts as zero.

    Returns:
        The remainder table (order 2 in the sense of the gradient remainder).

    References:
        [REF-NOCEDAL-WRIGHT-2006]. No equation is evaluated beyond the Taylor
        expansion of the gradient.

    """
    g0 = gradient(x)
    steps = tuple(2.0**-j for j in levels)
    rem = []
    scale = max([*map(abs, g0), 1e-300])
    for h in steps:
        gh = gradient([a + h * b for a, b in zip(x, direction, strict=True)])
        diff = [u - v - h * w for u, v, w in zip(gh, g0, hessian_vector, strict=True)]
        rem.append(math.hypot(*diff))
        scale = max(scale, *map(abs, gh))
    return RemainderTable(
        order=2,
        steps=steps,
        remainders=tuple(rem),
        slopes=_slopes(rem),
        scale=scale,
        exact=all(r <= rounding * scale for r in rem),
    )


# ---------------------------------------------------------------------------
# Wrong-transpose probe
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AdjointProbe:
    """Outcome of the dot-product test over several seeded vector pairs.

    Attributes:
        results: The library's :class:`~uncertis.numerics.linalg.AdjointTestResult` of
            every pair.
        worst_relative_error: Largest relative error.
        passed: Whether every pair passed.

    """

    results: tuple[AdjointTestResult, ...]
    worst_relative_error: float
    passed: bool


def adjoint_probe(
    operator: LinearOperator,
    *,
    trials: int = 5,
    seed: int = 0,
    tolerance: float = 1e-12,
) -> AdjointProbe:
    """Run :func:`~uncertis.numerics.linalg.adjoint_test` on seeded vector pairs.

    One pair is deterministic (``x = (1, 2, ..., n)``, ``y = (1, 2, ..., m)``)
    so a transpose that is only wrong on structured vectors is not missed by
    chance; the others are drawn from ``random.Random(seed)``.

    Args:
        operator: Operator under test.
        trials: Number of random pairs (at least 1).
        seed: Seed of the generator.
        tolerance: Pass threshold on the relative error.

    Returns:
        The :class:`AdjointProbe`.

    Raises:
        ValueError: If ``trials`` is below 1.

    References:
        [EQ-LINALG-OP-001].

    """
    if trials < 1:
        raise ValueError("trials must be at least 1")
    rows, cols = operator.shape
    rng = random.Random(seed)
    pairs = [([float(j + 1) for j in range(cols)], [float(i + 1) for i in range(rows)])]
    for _ in range(trials):
        pairs.append(
            (
                [rng.uniform(-1.0, 1.0) for _ in range(cols)],
                [rng.uniform(-1.0, 1.0) for _ in range(rows)],
            )
        )
    results = tuple(adjoint_test(operator, x, y, tolerance=tolerance) for x, y in pairs)
    return AdjointProbe(
        results,
        max(r.relative_error for r in results),
        all(r.passed for r in results),
    )


# ---------------------------------------------------------------------------
# Forbidden dense materialization
# ---------------------------------------------------------------------------


class DenseMaterializationError(AssertionError):
    """Raised when code under a guard calls ``materialize`` above the allowance."""


@dataclass
class DenseGuardRecord:
    """The calls of ``materialize`` seen while a guard was active.

    Attributes:
        calls: ``(rows, columns)`` of every call, refused or allowed.
        refused: The calls that were refused.
        patched_modules: Names of the modules whose ``materialize`` was
            replaced (to show that the guard covered the import names).

    """

    calls: list[tuple[int, int]] = field(default_factory=list)
    refused: list[tuple[int, int]] = field(default_factory=list)
    patched_modules: list[str] = field(default_factory=list)


@contextmanager
def no_dense_guard(*, allow_up_to: int = 0) -> Iterator[DenseGuardRecord]:
    """Forbid ``materialize`` of operators with more than ``allow_up_to`` entries.

    Every module of ``uncertis`` that holds the library's ``materialize`` under
    that name (the defining module, the package and any ``from ... import
    materialize``) has it replaced for the duration of the block and restored
    afterwards, also after an exception and also in a module that was first
    imported inside the block. Only calls of ``materialize`` are seen: a dense
    matrix built column by column through ``matvec`` or by ``to_dense`` is not.
    The replacement records the call and raises
    :class:`DenseMaterializationError` for an operator with ``rows * columns
    > allow_up_to``; smaller ones are forwarded to the original function.

    Args:
        allow_up_to: Largest ``rows * columns`` that may still be
            materialized (default 0: none).

    Yields:
        The :class:`DenseGuardRecord` of the block.

    References:
        [EQ-LINALG-OP-001]. No mathematical equation is evaluated.

    """
    original = operators.materialize
    record = DenseGuardRecord()

    def guarded(operator: LinearOperator, **kwargs: int) -> object:
        """Record the call and refuse it above the allowance."""
        rows, cols = operator.shape
        record.calls.append((rows, cols))
        if rows * cols > allow_up_to:
            record.refused.append((rows, cols))
            raise DenseMaterializationError(
                f"materialize({rows} x {cols}) is forbidden by the guard"
            )
        return original(operator, **kwargs)

    patched: list[tuple[ModuleType, str]] = []
    for name, module in list(sys.modules.items()):
        if module is None or not name.split(".")[0] == "uncertis":
            continue
        if getattr(module, "materialize", None) is original:
            module.materialize = guarded  # type: ignore[attr-defined]
            patched.append((module, name))
            record.patched_modules.append(name)
    try:
        yield record
    finally:
        for module, _ in reversed(patched):
            module.materialize = original  # type: ignore[attr-defined]
        # A module first imported inside the block bound the guarded function.
        for name, module in list(sys.modules.items()):
            if module is None or not name.split(".")[0] == "uncertis":
                continue
            if getattr(module, "materialize", None) is guarded:
                module.materialize = original  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Operator-call counts
# ---------------------------------------------------------------------------


def counted(operator: LinearOperator) -> CountingOperator:
    """Return a fresh counting wrapper of ``operator`` (counts start at zero).

    References:
        [EQ-LINALG-OP-001].

    """
    return CountingOperator(operator)


def assert_call_budget(
    wrapper: CountingOperator,
    *,
    max_forward: int | None = None,
    max_transpose: int | None = None,
) -> tuple[int, int]:
    """Check the forward and transpose counts of a counting wrapper.

    Args:
        wrapper: Counting wrapper that was used by the code under test.
        max_forward: Largest allowed number of ``matvec`` calls, if any.
        max_transpose: Largest allowed number of ``rmatvec`` calls, if any.

    Returns:
        ``(forward, transpose)``.

    Raises:
        AssertionError: If a count exceeds its budget.

    References:
        [EQ-LINALG-OP-001].

    """
    counts = wrapper.counts
    if max_forward is not None and counts.forward > max_forward:
        raise AssertionError(f"forward calls {counts.forward} > {max_forward}")
    if max_transpose is not None and counts.transpose > max_transpose:
        raise AssertionError(f"transpose calls {counts.transpose} > {max_transpose}")
    return counts.forward, counts.transpose


# ---------------------------------------------------------------------------
# Stale-cache check (document 12, MR-12-05)
# ---------------------------------------------------------------------------


class VacuousMutationError(AssertionError):
    """The mutation did not change what the check observes."""


@dataclass(frozen=True)
class StaleCacheReport:
    """Outcome of one stale-cache check.

    Attributes:
        name: Label of the checked mutation.
        before: Observation of the warmed object before the mutation.
        after: Observation of the same object after the mutation.
        expected: Observation of a fresh object with the same mutation applied.
        stale: ``True`` if ``after`` differs from ``expected`` (the cache was
            not invalidated).

    """

    name: str
    before: object
    after: object
    expected: object
    stale: bool


def _same(a: object, b: object, rel_tol: float) -> bool:
    """Compare observations: exact, or element-wise within ``rel_tol``."""
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if a == b or (a != a and b != b):
            return True
        return abs(a - b) <= rel_tol * max(abs(a), abs(b))
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(
            _same(x, y, rel_tol) for x, y in zip(a, b, strict=True)
        )
    return bool(a == b)


def stale_cache_check(
    build: Callable[[], object],
    observe: Callable[[object], object],
    mutate: Callable[[object], None],
    *,
    name: str = "mutation",
    rel_tol: float = 0.0,
) -> StaleCacheReport:
    """Mutate the input of a cached object and compare with a fresh object.

    The object is built, observed twice (so that a cache is filled and hit),
    mutated, and observed again. A second object is built, given the same
    mutation, and observed once without any earlier call: that is the value
    the cache must reproduce. The check is vacuous, and refuses to answer, if
    the mutation does not change the fresh observation compared with the
    first one (a mutation that changes nothing proves nothing about a cache).

    Args:
        build: Makes a new object in its initial state.
        observe: Returns a comparable observation (numbers, tuples of
            numbers) of an object; it must use the cached path.
        mutate: Changes what the observation depends on (an attribute, a key
            field) in place.
        name: Label for the report.
        rel_tol: Relative tolerance of the comparison (``0`` is exact).

    Returns:
        A :class:`StaleCacheReport`; ``stale`` is the verdict.

    Raises:
        VacuousMutationError: If the mutation leaves the fresh observation
            equal to the initial one.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    warmed = build()
    observe(warmed)
    before = observe(warmed)
    mutate(warmed)
    after = observe(warmed)
    fresh = build()
    mutate(fresh)
    expected = observe(fresh)
    if _same(before, expected, rel_tol):
        raise VacuousMutationError(f"{name}: the mutation does not change the output")
    return StaleCacheReport(
        name, before, after, expected, not _same(after, expected, rel_tol)
    )


def assert_cache_invalidated(
    build: Callable[[], object],
    observe: Callable[[object], object],
    mutate: Callable[[object], None],
    *,
    name: str = "mutation",
    rel_tol: float = 0.0,
) -> StaleCacheReport:
    """Run :func:`stale_cache_check` and raise if the cache served a stale value.

    Args:
        build: Makes a new object.
        observe: Returns a comparable observation.
        mutate: Changes the input in place.
        name: Label for the report.
        rel_tol: Relative tolerance of the comparison.

    Returns:
        The report (``stale`` is ``False``).

    Raises:
        AssertionError: If the object returned the pre-mutation observation or
            any value that differs from the fresh object's.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    report = stale_cache_check(build, observe, mutate, name=name, rel_tol=rel_tol)
    if report.stale:
        raise AssertionError(
            f"stale cache after {name}: got {report.after!r}, "
            f"a fresh object gives {report.expected!r}"
        )
    return report
