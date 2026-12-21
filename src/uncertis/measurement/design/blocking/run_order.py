"""Replicated run plans with a seeded randomized order.

Randomizing the run order protects the comparison of levels against an
unknown drift in time (instrument warm-up, ambient temperature): a drift
that is correlated with the order becomes confounded with the levels when
runs are made in standard order. :func:`randomized_run_order` shuffles
every replicate of every level with a reproducible seed;
:func:`standard_run_order` gives the confounded reference plan, and
:func:`order_level_correlation` measures how strongly a plan aligns the
levels with time (the Pearson correlation of level and run position,
[EQ-STAT-007]).

A plan is a proposal, not an executed experiment: executed settings are
recorded separately when the data arrive.

References:
    [REF-MONTGOMERY-2017].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, require_finite_real, resolve_stream


@dataclass(frozen=True)
class PlannedRun:
    """One run of a plan.

    Args:
        position: Zero-based position in the run order.
        run_id: Stable identifier ``"L<level index>-R<replicate>"``.
        level_index: Index of the level in the plan's level list.
        level: Value of the controlled factor.
        replicate: One-based replicate number of that level.

    References:
        [REF-MONTGOMERY-2017]. No mathematical equation is
        evaluated.

    """

    position: int
    run_id: str
    level_index: int
    level: float
    replicate: int


@dataclass(frozen=True)
class RunPlan:
    """An ordered, replicated plan over the levels of one factor.

    Args:
        levels: Distinct factor levels in declared order.
        replicates: Replicates per level.
        runs: Runs in execution order.
        randomized: Whether the order was randomized.
        seed: Integer seed of the randomization, ``None`` for standard
            order.

    References:
        [REF-MONTGOMERY-2017]. No mathematical
        equation is evaluated.

    """

    levels: tuple[float, ...]
    replicates: int
    runs: tuple[PlannedRun, ...]
    randomized: bool
    seed: int | None

    @_source("REF-MONTGOMERY-2017", where=None, relation="background")
    def to_rows(self) -> list[dict[str, object]]:
        """Return the plan as JSON-compatible rows in execution order.

        Returns:
            One mapping per run.

        References:
            [REF-MONTGOMERY-2017]. No mathematical equation is
            evaluated.

        """
        return [
            {
                "position": r.position,
                "run_id": r.run_id,
                "level_index": r.level_index,
                "level": r.level,
                "replicate": r.replicate,
            }
            for r in self.runs
        ]


@_source("REF-MONTGOMERY-2017", where=None, relation="background")
def _checked_levels(levels: Sequence[float], replicates: int) -> tuple[float, ...]:
    """Validate levels and the replicate count.

    Args:
        levels: Factor levels.
        replicates: Replicates per level.

    Returns:
        The levels as floats.

    Raises:
        ValueError: If levels are empty or repeat, or replicates is not
            positive.

    References:
        [REF-MONTGOMERY-2017]. No mathematical equation is
        evaluated.

    """
    values = tuple(require_finite_real(v, name="level") for v in levels)
    if not values or len(set(values)) != len(values):
        raise ValueError("levels must be non-empty and distinct")
    if isinstance(replicates, bool) or not isinstance(replicates, int):
        raise TypeError("replicates must be an integer")
    if replicates < 1:
        raise ValueError("replicates must be positive")
    return values


@_source("REF-MONTGOMERY-2017", where=None, relation="background")
def _plan(
    values: tuple[float, ...],
    replicates: int,
    order: Sequence[tuple[int, int]],
    randomized: bool,
    seed: int | None,
) -> RunPlan:
    """Assemble a plan from ``(level index, replicate)`` pairs.

    Args:
        values: Levels.
        replicates: Replicates per level.
        order: Pairs in execution order.
        randomized: Whether the order was randomized.
        seed: Seed of the randomization.

    Returns:
        The plan.

    References:
        [REF-MONTGOMERY-2017]. No mathematical equation is
        evaluated.

    """
    runs = tuple(
        PlannedRun(pos, f"L{i}-R{rep}", i, values[i], rep)
        for pos, (i, rep) in enumerate(order)
    )
    return RunPlan(values, replicates, runs, randomized, seed)


@_source("REF-MONTGOMERY-2017", where=None, relation="background")
@_scientific_method(
    "uncertis.standard_run_order", operation="measurement.design.run_order_plan"
)
def standard_run_order(levels: Sequence[float], replicates: int) -> RunPlan:
    """Return the unrandomized plan: all replicates of a level, level by level.

    This order confounds the levels with any drift in time; it is provided
    as the reference against which randomization is judged.

    Args:
        levels: Distinct factor levels.
        replicates: Positive number of replicates per level.

    Returns:
        The plan in standard order.

    References:
        [REF-MONTGOMERY-2017]. No mathematical equation is
        evaluated.

    """
    values = _checked_levels(levels, replicates)
    order = [(i, rep) for i in range(len(values)) for rep in range(1, replicates + 1)]
    return _plan(values, replicates, order, False, None)


@_source("REF-MONTGOMERY-2017", where=None, relation="background")
@_scientific_method(
    "uncertis.randomized_run_order", operation="measurement.design.run_order_plan"
)
def randomized_run_order(
    levels: Sequence[float], replicates: int, seed: int | RandomStream
) -> RunPlan:
    """Return a completely randomized order of all replicated runs.

    The runs of the standard order are permuted uniformly at random
    (Fisher-Yates shuffle of a child stream of ``seed``); the same seed
    gives the same order.

    Args:
        levels: Distinct factor levels.
        replicates: Positive number of replicates per level.
        seed: Integer seed or random stream (``None`` is not accepted:
            a plan must be reproducible).

    Returns:
        The randomized plan.

    Raises:
        TypeError: If ``seed`` is ``None``.

    References:
        [REF-MONTGOMERY-2017]. No
        mathematical equation is evaluated.

    """
    if seed is None:
        raise TypeError("a run plan needs an explicit seed")
    values = _checked_levels(levels, replicates)
    stream = resolve_stream(seed)
    order = [(i, rep) for i in range(len(values)) for rep in range(1, replicates + 1)]
    stream.child("run-order").generator().shuffle(order)
    return _plan(values, replicates, order, True, stream.seed)


@_equation("EQ-STAT-007")
@_source("REF-MONTGOMERY-2017", where=None, relation="background")
@_scientific_method(
    "uncertis.order_level_correlation",
    operation="measurement.design.run_order_confounding",
)
def order_level_correlation(plan: RunPlan) -> float:
    """Return the Pearson correlation of run position and level.

    Values near ``+1`` or ``-1`` mean the levels follow time and a linear
    drift would be confounded with the level effect.

    Args:
        plan: A plan with at least two distinct levels.

    Returns:
        The correlation in ``[-1, 1]``.

    Raises:
        ValueError: If the plan has a single level.

    References:
        [EQ-STAT-007], [REF-MONTGOMERY-2017].

    """
    if len(plan.levels) < 2:
        raise ValueError("a correlation needs at least two distinct levels")
    t = [float(r.position) for r in plan.runs]
    y = [r.level for r in plan.runs]
    n = len(t)
    mt, my = math.fsum(t) / n, math.fsum(y) / n
    stt = math.fsum((v - mt) ** 2 for v in t)
    syy = math.fsum((v - my) ** 2 for v in y)
    sty = math.fsum((a - mt) * (b - my) for a, b in zip(t, y, strict=True))
    return sty / math.sqrt(stt * syy)
