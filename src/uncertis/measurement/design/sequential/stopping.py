"""Stop a Monte Carlo mean at a target half-width without losing coverage.

A fixed-sample interval is valid at one sample size chosen before the data.
Looking at the interval after every batch and stopping when it is narrow
enough is optional stopping, and the nominal coverage is then not
guaranteed: the run can stop when the sample happens to understate the
spread. (In the benchmark ``benchmarks/sequential_stopping.py`` the nominal
rules fell below 0.95 in three of four cases and not detectably in the
fourth; classical results give the nominal level only asymptotically as the
goal shrinks, classical, not read.) This module stops
on a **confidence sequence**, an interval that covers the mean at all sample
sizes at once with probability at least ``1 - alpha``
[EQ-MEAS-PLAN-031], so its coverage holds at any data-dependent stopping time
[EQ-MLAB-MCSE-006], provided the draws are independent with a common mean.

:func:`sequential_bounded_mean` draws in batches from a caller-supplied
sampler whose draws lie in declared bounds ``[a, b]``, maps them to ``[0, 1]`` and
evaluates the existing predictable plug-in confidence sequences of
:mod:`uncertis.measurement.design.sequential.betting` (empirical-Bernstein or Hoeffding)
after every batch; it stops at the first batch with a half-width no larger than the
target (absolute, or relative to the sample mean) or at the sample-size maximum. It
contains no confidence-sequence arithmetic of its own.

Limits. The draws must be independent with a common mean (more generally,
a constant conditional mean given the past, as in [EQ-MEAS-PLAN-031]); an
MCMC chain or any other dependent or adaptive sampler is not covered, and
the helper cannot check it. If the intersection of the sequence ever
becomes empty, which under independent draws has probability at most
``alpha`` and otherwise signals draws that do not share one mean, the run
raises ``ValueError``. The caller must know bounds that every draw obeys, and
a draw outside them raises: a confidence sequence for bounded observations is
not valid for unbounded draws, and a normal interval would not be valid under
stopping either. The sequence is wider than a fixed-sample normal interval,
so the run needs more draws for the same width; that is the price of coverage
that survives stopping. Each look re-evaluates the sequence on all draws so
far, so the work is quadratic in the number of looks; use a larger
``batch_size`` for long runs. A relative target needs a sample mean away from
zero, and the run goes to the maximum otherwise. The sample mean returned as
``estimate`` need not lie inside the interval.

References:
    [REF-WAUDBY-SMITH-RAMDAS-2024], [REF-HOWARD-ETAL-2021].

"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import count_at_least as _count
from uncertis.measurement.design.sequential.betting import (
    BettingSequence,
    empirical_bernstein_confidence_sequence,
    hoeffding_confidence_sequence,
)
from uncertis.measurement.design.sequential.confidence_sequences import _open_alpha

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

    Note:
        ``estimate`` is the plain sample mean and need not lie inside
        ``[lower, upper]``: the interval is built from bet-weighted sums and
        is a running intersection (2 of 1000 stored replicates in each of
        two benchmark cases have the estimate outside).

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
    @_equation("EQ-MLAB-MCSE-006")
    def half_width(self) -> float:
        """Return half the width of the interval at stopping.

        Returns:
            ``(upper - lower) / 2``.

        References:
            [EQ-MLAB-MCSE-006].

        """
        return 0.5 * (self.upper - self.lower)


@_equation("EQ-MEAS-PLAN-031")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="Equations (11) to (16) and Remark 1",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
def _sequence(unit: list[float], alpha: float, method: str) -> BettingSequence:
    """Return the existing confidence sequence of the chosen family.

    Args:
        unit: Draws mapped to ``[0, 1]``, in time order.
        alpha: Level in ``(0, 1)``.
        method: ``"prpl-eb"`` or ``"prpl-h"``.

    Returns:
        The confidence sequence from
        :mod:`uncertis.measurement.design.sequential.betting`.

    References:
        [EQ-MEAS-PLAN-031], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    if method == "prpl-eb":
        return empirical_bernstein_confidence_sequence(unit, alpha)
    return hoeffding_confidence_sequence(unit, alpha)


@_equation("EQ-MEAS-PLAN-031")
@_equation("EQ-MLAB-MCSE-006")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Sections 3.1-3.2, Proposition 1 and Theorem 2",
    review="locator_checked",
    relation="background",
    note=(
        "Supplies the time-uniform intervals; batch width thresholds are a "
        "local stopping policy."
    ),
)
@_scientific_method(
    "uncertis.sequential_bounded_mean", operation="stats.inference.confidence_sequence"
)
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
    :mod:`uncertis.measurement.design.sequential.betting` is evaluated on all draws so
    far, and its last interval is mapped back by ``a + (b - a) y``
    [EQ-MLAB-MCSE-006]. The run stops at the first look at which half of the
    interval width is at most ``target_half_width`` (times ``|estimate|``
    when ``relative``), or when ``max_samples`` draws have been used. Because
    the sequence covers the mean at all sample sizes simultaneously, the
    interval at this data-dependent stopping time has coverage at least
    ``1 - alpha``, if the draws are independent with a common mean.
    Repeating a fixed-sample (nominal) normal or Student interval after every
    batch and stopping at the first narrow one does not have this property:
    its coverage is not guaranteed (in the benchmark it fell below 0.95 in
    three of four cases). Dependent draws, such as an MCMC chain, are not
    covered.

    Args:
        draw: Zero-argument sampler returning one finite real draw in
            ``[a, b]``, independent with a common mean. A seeded generator
            inside the closure makes the run deterministic.
        bounds: Exactly two finite numbers ``(a, b)`` with ``a < b`` and a
            finite span ``b - a``, which every draw must obey.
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
        ValueError: If an argument is out of range (``batch_size`` and
            ``max_samples`` must be integers of at least one, otherwise
            this error, not ``TypeError``), ``bounds`` is not a pair of
            finite numbers with a finite span, ``max_samples`` is smaller
            than ``batch_size``, the method is unknown, a draw is non-finite
            or outside ``bounds``, or the confidence sequence became empty.
        TypeError: If ``draw`` is not callable or a draw or numeric argument
            is not a real number.

    References:
        [EQ-MEAS-PLAN-031], [EQ-MLAB-MCSE-006],
        [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    if not callable(draw):
        raise TypeError("draw must be callable")
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}")
    if len(bounds) != 2:
        raise ValueError("bounds must have exactly two entries (a, b)")
    lo = require_finite_real(bounds[0], name="bounds[0]")
    hi = require_finite_real(bounds[1], name="bounds[1]")
    if not lo < hi:
        raise ValueError("bounds must satisfy a < b")
    if not math.isfinite(hi - lo):
        raise ValueError("the span b - a of the bounds must be finite")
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
        if low_unit > up_unit:
            raise ValueError(
                "the confidence sequence became empty after "
                f"{len(raw)} draws: the draws are not consistent with one "
                "common mean (independence is assumed)"
            )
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
