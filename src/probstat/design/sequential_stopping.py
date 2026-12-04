"""Stop a Monte Carlo mean at a target half-width without losing coverage.

A fixed-sample interval is valid at one sample size chosen before the data.
Looking at the interval after every batch and stopping when it is narrow
enough is optional stopping, and the nominal coverage is then not kept: the
run stops when the sample happens to understate the spread, so the final
interval misses the mean more often than its level says. This module stops
on a **confidence sequence**, an interval that covers the mean at all sample
sizes at once with probability at least ``1 - alpha``
[EQ-MEAS-PLAN-031], so its coverage holds at any data-dependent stopping time
[EQ-MLAB-MCSE-006].

:func:`sequential_bounded_mean` draws in batches from a caller-supplied
sampler whose draws lie in declared bounds ``[a, b]``, maps them to
``[0, 1]`` and evaluates the existing predictable plug-in confidence
sequences of :mod:`probstat.design.betting_sequences` (empirical-Bernstein or
Hoeffding) after every batch; it stops at the first batch with a half-width
no larger than the target (absolute, or relative to the sample mean) or at
the sample-size maximum. It contains no confidence-sequence arithmetic of
its own.

Limits. The caller must know bounds that every draw obeys, and a draw outside
them raises: a confidence sequence for bounded observations is not valid for
unbounded draws, and a normal interval would not be valid under stopping
either. The sequence is wider than a fixed-sample normal interval, so the run
needs more draws for the same width; that is the price of coverage that
survives stopping. Each look re-evaluates the sequence on all draws so far,
so the work is quadratic in the number of looks; use a larger ``batch_size``
for long runs. A relative target needs a sample mean away from zero, and the
run goes to the maximum otherwise.

References:
    [REF-WAUDBY-SMITH-RAMDAS-2024], [REF-HOWARD-ETAL-2021].

"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from probstat.foundations import require_finite_real

from .betting_sequences import (
    BettingSequence,
    empirical_bernstein_confidence_sequence,
    hoeffding_confidence_sequence,
)
from .confidence_sequences import _open_alpha
from .spending_cost import _count

__all__ = [
    "SequentialStoppingResult",
    "sequential_bounded_mean",
]

_METHODS = ("prpl-eb", "prpl-h")


@dataclass(frozen=True)
class SequentialStoppingResult:
    """The outcome of a confidence-sequence stopping run.

    Args:
        estimate: Sample mean of all draws.
        lower: Lower end of the confidence-sequence interval at stopping.
        upper: Upper end of the confidence-sequence interval at stopping.
        n: Number of draws used.
        target_met: Whether the half-width target was reached (``False``
            when the run ended at the maximum sample size).
        method: Name of the confidence sequence (``"prpl-eb"`` or
            ``"prpl-h"``).
        alpha: Miscoverage level of the sequence.
        bounds: The declared bounds ``(a, b)`` of the draws.
        target_half_width: The requested half-width (absolute, or the
            fraction of ``|estimate|`` when ``relative`` is true).
        relative: Whether the target was relative to the estimate.
        looks: Number of times the interval was evaluated.

    References:
        [EQ-MEAS-PLAN-031], [EQ-MLAB-MCSE-006].

    """

    estimate: float
    lower: float
    upper: float
    n: int
    target_met: bool
    method: str
    alpha: float
    bounds: tuple[float, float]
    target_half_width: float
    relative: bool
    looks: int

    @property
    def half_width(self) -> float:
        """Return half the width of the interval at stopping.

        Returns:
            ``(upper - lower) / 2``.

        References:
            [EQ-MLAB-MCSE-006].

        """
        return 0.5 * (self.upper - self.lower)


def _sequence(unit: list[float], alpha: float, method: str) -> BettingSequence:
    """Return the existing confidence sequence of the chosen family.

    Args:
        unit: Draws mapped to ``[0, 1]``, in time order.
        alpha: Level in ``(0, 1)``.
        method: ``"prpl-eb"`` or ``"prpl-h"``.

    Returns:
        The confidence sequence from
        :mod:`probstat.design.betting_sequences`.

    References:
        [EQ-MEAS-PLAN-031], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    if method == "prpl-eb":
        return empirical_bernstein_confidence_sequence(unit, alpha)
    return hoeffding_confidence_sequence(unit, alpha)


def sequential_bounded_mean(
    draw: Callable[[], float],
    *,
    bounds: tuple[float, float],
    target_half_width: float,
    max_samples: int,
    batch_size: int = 100,
    relative: bool = False,
    alpha: float = 0.05,
    method: str = "prpl-eb",
) -> SequentialStoppingResult:
    """Draw in batches until a confidence sequence is narrow enough.

    After each batch of ``batch_size`` draws (the last batch is shortened so
    that ``max_samples`` is not exceeded) the draws are mapped to ``[0, 1]``
    by ``(x - a) / (b - a)``, the predictable plug-in confidence sequence of
    :mod:`probstat.design.betting_sequences` is evaluated on all draws so
    far, and its last interval is mapped back by ``a + (b - a) y``
    [EQ-MLAB-MCSE-006]. The run stops at the first look at which half of the
    interval width is at most ``target_half_width`` (times ``|estimate|``
    when ``relative``), or when ``max_samples`` draws have been used. Because
    the sequence covers the mean at all sample sizes simultaneously, the
    interval at this data-dependent stopping time has coverage at least
    ``1 - alpha``. Repeating a fixed-sample (nominal) normal or Student
    interval after every batch and stopping at the first narrow one does not
    have this property: its coverage falls below the nominal level.

    Args:
        draw: Zero-argument sampler returning one finite real draw in
            ``[a, b]``. A seeded generator inside the closure makes the run
            deterministic.
        bounds: Declared bounds ``(a, b)`` with ``a < b`` that every draw
            must obey.
        target_half_width: Positive target for the half-width of the
            interval; a fraction of ``|estimate|`` when ``relative``.
        max_samples: Maximum number of draws, at least ``batch_size``.
        batch_size: Draws between looks, at least one.
        relative: Whether the target is relative to the sample mean.
        alpha: Miscoverage level in ``(0, 1)``.
        method: ``"prpl-eb"`` (empirical Bernstein, the default) or
            ``"prpl-h"`` (Hoeffding).

    Returns:
        The estimate, the interval at stopping, the number of draws, whether
        the target was met and the method name.

    Raises:
        ValueError: If an argument is out of range, ``max_samples`` is
            smaller than ``batch_size``, the method is unknown, or a draw is
            non-finite or outside ``bounds``.
        TypeError: If ``draw`` is not callable or an argument has the wrong
            type.

    References:
        [EQ-MEAS-PLAN-031], [EQ-MLAB-MCSE-006],
        [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    if not callable(draw):
        raise TypeError("draw must be callable")
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}")
    lo = require_finite_real(bounds[0], name="bounds[0]")
    hi = require_finite_real(bounds[1], name="bounds[1]")
    if not lo < hi:
        raise ValueError("bounds must satisfy a < b")
    target = require_finite_real(target_half_width, name="target_half_width")
    if target <= 0.0:
        raise ValueError("target_half_width must be positive")
    level = _open_alpha(alpha)
    batch = _count(batch_size, "batch_size", 1)
    maximum = _count(max_samples, "max_samples", 1)
    if maximum < batch:
        raise ValueError("max_samples must be at least batch_size")
    span = hi - lo
    unit: list[float] = []
    raw: list[float] = []
    looks = 0
    while True:
        want = min(batch, maximum - len(raw))
        for _ in range(want):
            value = require_finite_real(draw(), name="draw")
            if value < lo or value > hi:
                raise ValueError(
                    f"draw {value!r} lies outside the declared bounds [{lo}, {hi}]"
                )
            raw.append(value)
            unit.append((value - lo) / span)
        sequence = _sequence(unit, level, method)
        looks += 1
        low_unit, up_unit = sequence.interval()
        lower = lo + span * low_unit
        upper = lo + span * up_unit
        estimate = math.fsum(raw) / len(raw)
        goal = target * abs(estimate) if relative else target
        met = 0.5 * (upper - lower) <= goal
        if met or len(raw) >= maximum:
            return SequentialStoppingResult(
                estimate,
                lower,
                upper,
                len(raw),
                met,
                sequence.method,
                level,
                (lo, hi),
                target,
                relative,
                looks,
            )
