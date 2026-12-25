"""Futility boundaries, confidence sequences and power under dropout.

This module extends the prospective-planning tools of
:mod:`uncertis.measurement.design.power.sample_size` and
:mod:`uncertis.measurement.design.power.spending_cost`:

- group-sequential boundaries with a **futility** boundary from a beta
  (type II error) spending function next to the alpha-spending efficacy
  boundary, binding or non-binding, with the power, the type I error and the
  expected information computed by the same recursive Gauss-Legendre
  integration of the score process that the alpha-spending code uses
  [EQ-MEAS-PLAN-012];
- a **normal-mixture confidence sequence** for a mean with known variance,
  whose coverage holds at every sample size at once, its exact
  finite-horizon miscoverage by the same recursive integral and a seeded
  coverage simulation [EQ-MEAS-PLAN-013];
- **power under dropout** for the balanced one-way ANOVA and the two-arm
  cluster design: expected power and expected information when each
  planned unit is independently lost with a declared probability
  [EQ-MEAS-PLAN-014].

Power is a planning quantity; nothing here takes observed data. The
confidence sequence is the only function that reads observations, and it
returns an interval for the mean, not a power.

References:
    [REF-LAN-DEMETS-1983], [REF-POCOCK-1977], [REF-OBRIEN-FLEMING-1979],
    [REF-HOWARD-ETAL-2021], [REF-RAMDAS-ETAL-2023],
    [REF-HOENIG-HEISEY-2001].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import product

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real, require_probability
from uncertis.core._checks import count_at_least as _count
from uncertis.core._checks import non_negative_real as _nonneg
from uncertis.core._checks import seeded_generator
from uncertis.measurement.design.power.sample_size import (
    _NORMAL,
    _panel_nodes,
    noncentral_f_sf,
    sequential_crossing_probability,
)
from uncertis.measurement.design.power.spending_cost import (
    _fraction,
    obrien_fleming_spending,
    pocock_spending,
)
from uncertis.numerics.optimize import brent_root
from uncertis.stats.distributions import FisherF, StudentT
from uncertis.stats.inference import noncentral_t_cdf

__all__ = [
    "ConfidenceSequence",
    "ConfidenceSequenceCoverage",
    "DropoutPower",
    "FutilityDesign",
    "OperatingCharacteristics",
    "anova_power_with_dropout",
    "cluster_power_with_dropout",
    "confidence_sequence_horizon_miscoverage",
    "futility_boundaries",
    "group_sequential_operating_characteristics",
    "normal_mixture_confidence_sequence",
    "normal_mixture_radius",
    "simulate_confidence_sequence_coverage",
    "tune_prior_count",
]

_BOUND_CAP = 40.0
_Z_FLOOR = 9.0
_MAX_ENUMERATION = 250_000
_Density = tuple[list[float], list[float], list[float]]


# ---------------------------------------------------------------- engine


@_equation("EQ-MEAS-PLAN-012")
def _origin() -> _Density:
    """Return the point mass of the score process at information zero.

    Returns:
        ``([0], [1], [1])``: one node at ``B(0) = 0`` with unit weight and
        density, which makes the first look the same integral as the others.

    References:
        [EQ-MEAS-PLAN-012]. No mathematical equation is evaluated.

    """
    return [0.0], [1.0], [1.0]


@_equation("EQ-MEAS-PLAN-012")
def _tail_up(prev: _Density, level: float, dt: float, theta: float) -> float:
    """Return ``P(B(t) >= level)`` given the continuation density.

    Args:
        prev: ``(points, weights, density)`` at the previous look.
        level: Level on the Brownian-motion scale.
        dt: Information elapsed since the previous look.
        theta: Drift per unit information.

    Returns:
        The upper-tail probability of the transition integral.

    References:
        [EQ-MEAS-PLAN-012].

    """
    s = math.sqrt(dt)
    shift = theta * dt
    pts, wts, dens = prev
    return math.fsum(
        w * d * _NORMAL.cdf((u + shift - level) / s)
        for u, w, d in zip(pts, wts, dens, strict=True)
    )


@_equation("EQ-MEAS-PLAN-012")
def _tail_down(prev: _Density, level: float, dt: float, theta: float) -> float:
    """Return ``P(B(t) <= level)`` given the continuation density.

    Args:
        prev: ``(points, weights, density)`` at the previous look.
        level: Level on the Brownian-motion scale.
        dt: Information elapsed since the previous look.
        theta: Drift per unit information.

    Returns:
        The lower-tail probability of the transition integral.

    References:
        [EQ-MEAS-PLAN-012].

    """
    s = math.sqrt(dt)
    shift = theta * dt
    pts, wts, dens = prev
    return math.fsum(
        w * d * _NORMAL.cdf((level - u - shift) / s)
        for u, w, d in zip(pts, wts, dens, strict=True)
    )


@_equation("EQ-MEAS-PLAN-012")
def _between(
    prev: _Density, lower: float, upper: float, dt: float, theta: float
) -> float:
    """Return ``P(lower < B(t) < upper)`` given the continuation density.

    Args:
        prev: ``(points, weights, density)`` at the previous look.
        lower: Lower level on the Brownian-motion scale.
        upper: Upper level on the Brownian-motion scale.
        dt: Information elapsed since the previous look.
        theta: Drift per unit information.

    Returns:
        The probability of landing in the interval.

    References:
        [EQ-MEAS-PLAN-012].

    """
    s = math.sqrt(dt)
    shift = theta * dt
    pts, wts, dens = prev
    return math.fsum(
        w
        * d
        * (_NORMAL.cdf((upper - u - shift) / s) - _NORMAL.cdf((lower - u - shift) / s))
        for u, w, d in zip(pts, wts, dens, strict=True)
    )


@_equation("EQ-MEAS-PLAN-012")
def _look_masses(
    prev: _Density,
    futility: float | None,
    efficacy: float,
    t: float,
    dt: float,
    theta: float,
    sides: int,
) -> tuple[float, float]:
    """Return the efficacy and futility stopping probabilities of one look.

    Args:
        prev: Continuation density at the previous look.
        futility: Futility boundary on the Z scale, or ``None`` for none.
        efficacy: Efficacy boundary on the Z scale.
        t: Information fraction of the look.
        dt: Information elapsed since the previous look.
        theta: Drift per unit information.
        sides: 1 for ``Z >= b``, 2 for ``|Z| >= b``.

    Returns:
        ``(P(stop for efficacy), P(stop for futility))``, each jointly with
        having continued to this look.

    References:
        [EQ-MEAS-PLAN-012].

    """
    root = math.sqrt(t)
    up = efficacy * root
    if sides == 1:
        eff = _tail_up(prev, up, dt, theta)
        fut = 0.0 if futility is None else _tail_down(prev, futility * root, dt, theta)
    else:
        eff = _tail_up(prev, up, dt, theta) + _tail_down(prev, -up, dt, theta)
        if futility is None or futility <= 0.0:
            fut = 0.0
        else:
            fut = _between(prev, -futility * root, futility * root, dt, theta)
    return eff, fut


@_equation("EQ-MEAS-PLAN-012")
def _continuation(
    futility: float | None,
    efficacy: float,
    t: float,
    theta: float,
    sides: int,
) -> list[tuple[float, float]]:
    """Return the continuation intervals on the Brownian-motion scale.

    Args:
        futility: Futility boundary on the Z scale, or ``None``.
        efficacy: Efficacy boundary on the Z scale.
        t: Information fraction of the look.
        theta: Drift per unit information (sets the lower truncation of a
            one-sided region without futility).
        sides: 1 or 2.

    Returns:
        Disjoint intervals; empty when the futility boundary has reached the
        efficacy boundary.

    References:
        [EQ-MEAS-PLAN-012].

    """
    root = math.sqrt(t)
    up = efficacy * root
    if sides == 1:
        floor = min(theta * t, 0.0) - _Z_FLOOR * root
        low = floor if futility is None else max(futility * root, floor)
        return [(low, up)] if up > low else []
    low = 0.0 if futility is None else futility * root
    if low <= 0.0:
        return [(-up, up)]
    return [(-up, -low), (low, up)] if up > low else []


@_equation("EQ-MEAS-PLAN-012")
def _advance(
    prev: _Density,
    intervals: list[tuple[float, float]],
    dt: float,
    theta: float,
    panels: int,
) -> _Density:
    """Return the continuation density after one look.

    Args:
        prev: Density at the previous look.
        intervals: Continuation intervals of the new look.
        dt: Information elapsed since the previous look.
        theta: Drift per unit information.
        panels: Panels of 24 nodes for a single interval; two intervals
            share the same total.

    Returns:
        ``(points, weights, density)`` on the new continuation region.

    References:
        [EQ-MEAS-PLAN-012].

    """
    s = math.sqrt(dt)
    shift = theta * dt
    norm = 1.0 / math.sqrt(2.0 * math.pi)
    per = panels if len(intervals) <= 1 else max(1, -(-panels // 2))
    pts: list[float] = []
    wts: list[float] = []
    for low, high in intervals:
        p, w = _panel_nodes(low, high, per)
        pts.extend(p)
        wts.extend(w)
    ppts, pwts, pdens = prev
    dens = [
        norm
        / s
        * math.fsum(
            w * d * math.exp(-0.5 * ((b - u - shift) / s) ** 2)
            for u, w, d in zip(ppts, pwts, pdens, strict=True)
        )
        for b in pts
    ]
    return pts, wts, dens


@_equation("EQ-MEAS-PLAN-012")
@_source("REF-LAN-DEMETS-1983", where=None, relation="background")
def _solve_efficacy(
    prev: _Density, t: float, dt: float, increment: float, sides: int
) -> float:
    """Return the efficacy boundary that spends ``increment`` at this look.

    Args:
        prev: Null continuation density at the previous look.
        t: Information fraction of the look.
        dt: Information elapsed since the previous look.
        increment: Alpha to spend at this look.
        sides: 1 or 2.

    Returns:
        The boundary on the Z scale, by bisection to ``1e-13``.

    Raises:
        ValueError: If even a zero boundary spends less than ``increment``.

    References:
        [EQ-MEAS-PLAN-012], [REF-LAN-DEMETS-1983].

    """

    def mass(c: float) -> float:
        """Return the null efficacy probability at boundary ``c``.

        References:
            [EQ-MEAS-PLAN-012].

        """
        return _look_masses(prev, None, c, t, dt, 0.0, sides)[0]

    if mass(0.0) < increment:
        raise ValueError("the alpha to spend at a look exceeds what a boundary can")
    low, high = 0.0, _BOUND_CAP
    while high - low > 1e-13:
        mid = 0.5 * (low + high)
        if mass(mid) > increment:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


@_equation("EQ-MEAS-PLAN-012")
@_source("REF-LAN-DEMETS-1983", where=None, relation="background")
def _solve_futility(
    prev: _Density,
    efficacy: float,
    t: float,
    dt: float,
    increment: float,
    theta: float,
    sides: int,
) -> tuple[float | None, bool]:
    """Return the futility boundary that spends ``increment`` at this look.

    Args:
        prev: Alternative continuation density at the previous look.
        efficacy: Efficacy boundary of this look, an upper limit.
        t: Information fraction of the look.
        dt: Information elapsed since the previous look.
        increment: Type II error to spend at this look.
        theta: Drift under the alternative.
        sides: 1 or 2.

    Returns:
        ``(boundary, capped)``; ``None`` when nothing is to be spent, and
        ``capped`` when the efficacy boundary is returned because even that
        spends less than ``increment``.

    References:
        [EQ-MEAS-PLAN-012], [REF-LAN-DEMETS-1983].

    """
    if increment <= 0.0:
        return None, False

    def mass(a: float) -> float:
        """Return the alternative futility probability at boundary ``a``.

        References:
            [EQ-MEAS-PLAN-012].

        """
        return _look_masses(prev, a, efficacy, t, dt, theta, sides)[1]

    if mass(efficacy) <= increment:
        return efficacy, True
    low = -_Z_FLOOR if sides == 1 else 0.0
    if mass(low) >= increment:
        return None, False
    high = efficacy
    while high - low > 1e-12:
        mid = 0.5 * (low + high)
        if mass(mid) < increment:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high), False


@_equation("EQ-MEAS-PLAN-008")
@_equation("EQ-MEAS-PLAN-012")
def _efficacy_without_futility(
    t: tuple[float, ...], alpha_cum: list[float], sides: int, panels: int
) -> list[float]:
    """Return the efficacy boundaries that ignore any futility stopping.

    Args:
        t: Information fractions.
        alpha_cum: Cumulative alpha target at each look.
        sides: 1 or 2.
        panels: Quadrature panels.

    Returns:
        One boundary per look; with ``sides = 2`` they equal the boundaries
        of :func:`uncertis.measurement.design.alpha_spending_boundaries`.

    References:
        [EQ-MEAS-PLAN-012], [EQ-MEAS-PLAN-008].

    """
    prev = _origin()
    last = 0.0
    out: list[float] = []
    for k, tk in enumerate(t):
        dt = tk - last
        inc = alpha_cum[k] - (alpha_cum[k - 1] if k else 0.0)
        c = _solve_efficacy(prev, tk, dt, inc, sides)
        out.append(c)
        if k < len(t) - 1:
            prev = _advance(
                prev, _continuation(None, c, tk, 0.0, sides), dt, 0.0, panels
            )
        last = tk
    return out


@dataclass(frozen=True)
class _Solution:
    """Boundaries and alternative-hypothesis stopping probabilities.

    Args:
        efficacy: Efficacy boundaries on the Z scale.
        futility: Futility boundaries (``None`` where there is none); the
            last equals the last efficacy boundary.
        efficacy_h1: Efficacy stopping probability per look under the drift.
        futility_h1: Futility stopping probability per look under the drift.
        notes: Warnings raised while solving.

    References:
        [EQ-MEAS-PLAN-012].

    """

    efficacy: list[float]
    futility: list[float | None]
    efficacy_h1: list[float]
    futility_h1: list[float]
    notes: list[str]


@_equation("EQ-MEAS-PLAN-012")
@_source("REF-LAN-DEMETS-1983", where=None, relation="background")
def _solve_design(
    t: tuple[float, ...],
    alpha_cum: list[float],
    beta_cum: list[float],
    flags: list[bool],
    theta: float,
    sides: int,
    binding: bool,
    panels: int,
    fixed_efficacy: list[float] | None,
) -> _Solution:
    """Solve efficacy and futility boundaries look by look.

    At look ``k`` the efficacy boundary spends the alpha increment under the
    null (with the futility boundaries in place when binding); the futility
    boundary spends the beta increment under the drift, given the
    continuation density that earlier boundaries leave.

    Args:
        t: Information fractions.
        alpha_cum: Cumulative alpha target.
        beta_cum: Cumulative beta target.
        flags: Whether each look has a futility boundary.
        theta: Drift per unit information under the alternative.
        sides: 1 or 2.
        binding: Whether futility stopping enters the null integral.
        panels: Quadrature panels.
        fixed_efficacy: Precomputed boundaries for the non-binding case.

    Returns:
        The solution with the alternative stopping probabilities.

    References:
        [EQ-MEAS-PLAN-012], [REF-LAN-DEMETS-1983].

    """
    count = len(t)
    prev0, prev1 = _origin(), _origin()
    eff: list[float] = []
    fut: list[float | None] = []
    eff1: list[float] = []
    fut1: list[float] = []
    notes: list[str] = []
    spent = 0.0
    last = 0.0
    for k, tk in enumerate(t):
        dt = tk - last
        if fixed_efficacy is not None:
            c = fixed_efficacy[k]
        else:
            inc_a = alpha_cum[k] - (alpha_cum[k - 1] if k else 0.0)
            c = _solve_efficacy(prev0, tk, dt, inc_a, sides)
        a: float | None
        if k == count - 1:
            a = c
        elif flags[k]:
            a, capped = _solve_futility(
                prev1, c, tk, dt, max(beta_cum[k] - spent, 0.0), theta, sides
            )
            if capped:
                notes.append(f"look {k + 1}: futility boundary capped at efficacy")
        else:
            a = None
        e1, f1 = _look_masses(prev1, a, c, tk, dt, theta, sides)
        spent += f1
        eff.append(c)
        fut.append(a)
        eff1.append(e1)
        fut1.append(f1)
        if k < count - 1:
            prev1 = _advance(
                prev1, _continuation(a, c, tk, theta, sides), dt, theta, panels
            )
            if fixed_efficacy is None:
                a0 = a if binding else None
                prev0 = _advance(
                    prev0, _continuation(a0, c, tk, 0.0, sides), dt, 0.0, panels
                )
        last = tk
    return _Solution(eff, fut, eff1, fut1, notes)


# ---------------------------------------------------- operating results


@dataclass(frozen=True)
class OperatingCharacteristics:
    """Stopping probabilities of a group-sequential design under one drift.

    Args:
        drift: Drift ``theta`` of the score process per unit information
            (the mean of ``Z`` at full information).
        information_fractions: Look times.
        efficacy_stop: Probability of stopping for efficacy at each look.
        futility_stop: Probability of stopping at each look because the
            futility boundary is reached; at the last look it is the
            probability of ending without rejection.
        rejection_probability: Sum of ``efficacy_stop``.
        expected_information_fraction: ``sum_k t_k (efficacy_k + futility_k)``,
            the expected share of the maximum information used.
        total_probability: Sum of all stopping probabilities; it falls short
            of one only by the truncated normal tail.

    References:
        [EQ-MEAS-PLAN-012].

    """

    drift: float
    information_fractions: tuple[float, ...]
    efficacy_stop: tuple[float, ...]
    futility_stop: tuple[float, ...]
    rejection_probability: float
    expected_information_fraction: float
    total_probability: float

    @_equation("EQ-MEAS-PLAN-012")
    def expected_sample_size(self, maximum_sample_size: float) -> float:
        """Return the expected sample size for a given maximum.

        Args:
            maximum_sample_size: Sample size at information fraction one.

        Returns:
            ``maximum_sample_size * expected_information_fraction``.

        Raises:
            ValueError: If the maximum is not positive.

        References:
            [EQ-MEAS-PLAN-012].

        """
        n = require_finite_real(maximum_sample_size, name="maximum_sample_size")
        if n <= 0.0:
            raise ValueError("maximum_sample_size must be positive")
        return n * self.expected_information_fraction


@_equation("EQ-MEAS-PLAN-012")
def _characteristics(
    efficacy: Sequence[float],
    futility: Sequence[float | None],
    t: tuple[float, ...],
    theta: float,
    sides: int,
    panels: int,
) -> OperatingCharacteristics:
    """Return the operating characteristics of fixed boundaries.

    Args:
        efficacy: Efficacy boundaries, one per look.
        futility: Futility boundaries (``None`` for none); the last entry is
            replaced by the last efficacy boundary.
        t: Information fractions.
        theta: Drift.
        sides: 1 or 2.
        panels: Quadrature panels.

    Returns:
        The stopping probabilities by look.

    References:
        [EQ-MEAS-PLAN-012].

    """
    count = len(t)
    prev = _origin()
    last = 0.0
    eff: list[float] = []
    fut: list[float] = []
    for k, tk in enumerate(t):
        dt = tk - last
        a = efficacy[k] if k == count - 1 else futility[k]
        e, f = _look_masses(prev, a, efficacy[k], tk, dt, theta, sides)
        eff.append(e)
        fut.append(f)
        if k < count - 1:
            prev = _advance(
                prev, _continuation(a, efficacy[k], tk, theta, sides), dt, theta, panels
            )
        last = tk
    stop = [e + f for e, f in zip(eff, fut, strict=True)]
    return OperatingCharacteristics(
        theta,
        t,
        tuple(eff),
        tuple(fut),
        math.fsum(eff),
        math.fsum(tk * s for tk, s in zip(t, stop, strict=True)),
        math.fsum(stop),
    )


@_equation("EQ-MEAS-PLAN-012")
def _check_sides(sides: int) -> int:
    """Validate the number of sides of the efficacy region.

    Args:
        sides: Candidate value.

    Returns:
        ``1`` or ``2``.

    Raises:
        ValueError: If it is neither.

    References:
        [EQ-MEAS-PLAN-012]. No mathematical equation is evaluated.

    """
    if isinstance(sides, bool) or sides not in (1, 2):
        raise ValueError("sides must be 1 or 2")
    return sides


@_equation("EQ-MEAS-PLAN-012")
def _fractions(values: Sequence[float]) -> tuple[float, ...]:
    """Validate increasing information fractions in ``(0, 1]``.

    Args:
        values: Candidate look times.

    Returns:
        The looks as a tuple.

    Raises:
        ValueError: If empty or not strictly increasing.

    References:
        [EQ-MEAS-PLAN-012]. No mathematical equation is evaluated.

    """
    t = tuple(_fraction(v) for v in values)
    if not t or any(b <= a for a, b in zip(t, t[1:], strict=False)):
        raise ValueError("information fractions must be non-empty and increase")
    return t


@_equation("EQ-MEAS-PLAN-005")
@_equation("EQ-MEAS-PLAN-012")
@_scientific_method(
    "uncertis.group_sequential_operating_characteristics",
    operation="measurement.design.sequential_operating_characteristics",
)
def group_sequential_operating_characteristics(
    efficacy_boundaries: Sequence[float],
    information_fractions: Sequence[float],
    *,
    futility_boundaries: Sequence[float | None] | None = None,
    drift: float = 0.0,
    sides: int = 1,
    panels: int = 8,
) -> OperatingCharacteristics:
    """Return the stopping probabilities of given boundaries under a drift.

    The score process ``B(t)`` has drift ``theta``; at look ``k`` the design
    stops for efficacy when ``Z_k = B(t_k)/sqrt(t_k)`` reaches ``c_k`` (or
    ``|Z_k|`` with two sides) and for futility when ``Z_k`` falls to ``a_k``
    (``|Z_k| <= a_k`` with two sides, an inner wedge). The last look has no
    continuation: everything that has not rejected ends there. The densities
    are propagated look by look with composite Gauss-Legendre quadrature
    [EQ-MEAS-PLAN-012].

    Args:
        efficacy_boundaries: Positive boundaries on the Z scale.
        information_fractions: Increasing looks in ``(0, 1]``.
        futility_boundaries: Futility boundaries per look, ``None`` entries
            for looks without one; ``None`` for no futility at all. The
            last entry is ignored.
        drift: Drift ``theta`` per unit information; zero gives the null.
        sides: 1 (``Z >= c``) or 2 (``|Z| >= c``).
        panels: Quadrature panels of 24 nodes per look.

    Returns:
        The efficacy and futility stopping probabilities, the rejection
        probability and the expected information fraction.

    Raises:
        ValueError: If the inputs are inconsistent.

    References:
        [EQ-MEAS-PLAN-012], [EQ-MEAS-PLAN-005].

    """
    t = _fractions(information_fractions)
    side = _check_sides(sides)
    n_panels = _count(panels, "panels", 2)
    theta = require_finite_real(drift, name="drift")
    if len(efficacy_boundaries) != len(t):
        raise ValueError("one efficacy boundary per look is required")
    eff = [
        require_finite_real(c, name="efficacy boundary") for c in efficacy_boundaries
    ]
    if any(c <= 0.0 for c in eff):
        raise ValueError("efficacy boundaries must be positive")
    if futility_boundaries is None:
        fut: list[float | None] = [None] * len(t)
    else:
        if len(futility_boundaries) != len(t):
            raise ValueError("one futility entry per look is required")
        fut = [
            None if a is None else require_finite_real(a, name="futility boundary")
            for a in futility_boundaries
        ]
        if any(
            a is not None and a >= c for a, c in zip(fut[:-1], eff[:-1], strict=True)
        ):
            raise ValueError("a futility boundary must lie below its efficacy boundary")
    return _characteristics(eff, fut, t, theta, side, n_panels)


@dataclass(frozen=True)
class FutilityDesign:
    """Group-sequential design with efficacy and futility boundaries.

    Args:
        sides: 1 (one-sided, ``Z >= b``) or 2 (``|Z| >= b``, futility an
            inner wedge ``|Z| <= a``).
        binding: Whether the futility boundary is part of the null
            calculation of the efficacy boundary.
        information_fractions: Look times.
        alpha: Total efficacy error spent (one-sided for ``sides = 1``,
            two-sided for ``sides = 2``).
        target_power: Requested power; ``1 - power`` is the total beta
            spent by the futility spending function.
        drift: Drift ``theta`` of the score process under the alternative
            (the mean of ``Z`` at full information), given or solved.
        efficacy_boundaries: Boundaries on the Z scale.
        futility_boundaries: Boundaries on the Z scale, ``None`` at looks
            without one; the last equals the last efficacy boundary.
        cumulative_alpha: Target cumulative alpha at each look.
        cumulative_beta: Target cumulative beta at each look.
        null: Stopping probabilities under zero drift with the futility
            boundary obeyed.
        alternative: Stopping probabilities under ``drift``.
        type_i_error: Rejection probability under the null with the
            futility boundary obeyed.
        type_i_error_ignoring_futility: Rejection probability under the null
            when the futility boundary is ignored (equal to ``alpha`` for a
            non-binding design).
        power: Rejection probability under the alternative.
        inflation_factor: ``(drift / (z_(1-alpha/sides) + z_power))^2``, the
            factor by which the maximum information exceeds that of the
            fixed-sample test of the same level and power.
        warnings: Notes raised while solving, such as a capped boundary.

    References:
        [EQ-MEAS-PLAN-012], [REF-LAN-DEMETS-1983].

    """

    sides: int
    binding: bool
    information_fractions: tuple[float, ...]
    alpha: float
    target_power: float
    drift: float
    efficacy_boundaries: tuple[float, ...]
    futility_boundaries: tuple[float | None, ...]
    cumulative_alpha: tuple[float, ...]
    cumulative_beta: tuple[float, ...]
    null: OperatingCharacteristics
    alternative: OperatingCharacteristics
    type_i_error: float
    type_i_error_ignoring_futility: float
    power: float
    inflation_factor: float
    warnings: tuple[str, ...]


@_equation("EQ-MEAS-PLAN-008")
@_equation("EQ-MEAS-PLAN-012")
def _spending(
    spec: str | Callable[[float], float], level: float, label: str
) -> Callable[[float], float]:
    """Return a cumulative spending function from a name or a callable.

    Args:
        spec: ``"obrien-fleming"``, ``"pocock"`` or a callable.
        level: Total error of the named functions.
        label: ``"efficacy"`` or ``"futility"``, for the error message.

    Returns:
        The cumulative spending function of the information fraction.

    Raises:
        ValueError: If the specification is not recognized.

    References:
        [EQ-MEAS-PLAN-012], [EQ-MEAS-PLAN-008].

    """
    if spec == "obrien-fleming":

        def named_of(x: float) -> float:
            """Return the O'Brien-Fleming-type spending at ``x``.

            References:
                [EQ-MEAS-PLAN-008], [REF-LAN-DEMETS-1983].

            """
            return obrien_fleming_spending(x, level)

        return named_of
    if spec == "pocock":

        def named_pocock(x: float) -> float:
            """Return the Pocock-type spending at ``x``.

            References:
                [EQ-MEAS-PLAN-008], [REF-LAN-DEMETS-1983].

            """
            return pocock_spending(x, level)

        return named_pocock
    if callable(spec):
        return spec
    raise ValueError(
        f"{label} spending must be 'obrien-fleming', 'pocock' or a callable"
    )


@_equation("EQ-MEAS-PLAN-012")
@_source("REF-LAN-DEMETS-1983", where=None, relation="background")
@_scientific_method(
    "uncertis.futility_boundaries", operation="measurement.design.sequential_boundaries"
)
def futility_boundaries(
    information_fractions: Sequence[float],
    *,
    alpha: float = 0.05,
    power: float = 0.9,
    drift: float | None = None,
    sides: int = 1,
    binding: bool = False,
    efficacy_spending: str | Callable[[float], float] = "obrien-fleming",
    futility_spending: str | Callable[[float], float] = "obrien-fleming",
    futility_looks: Sequence[int] | None = None,
    panels: int = 8,
) -> FutilityDesign:
    """Solve efficacy and futility boundaries from two spending functions.

    The efficacy boundary spends the alpha increment of ``efficacy_spending``
    under the null; the futility boundary spends the beta increment of
    ``futility_spending`` (total ``1 - power``) under the alternative drift.
    At the last look the futility boundary is the efficacy boundary, so
    every path ends. Without futility looks the efficacy boundaries are those
    of :func:`uncertis.measurement.design.alpha_spending_boundaries` (``sides = 2``)
    [EQ-MEAS-PLAN-012].

    Non-binding: the efficacy boundaries ignore futility stopping, so the
    type I error is ``alpha`` whether or not the futility boundary is obeyed.
    Binding: the null integral stops at the futility boundary, which gives
    smaller efficacy boundaries and a type I error of ``alpha`` only if the
    futility boundary is obeyed.

    Args:
        information_fractions: Increasing looks ``0 < t_1 < ... <= 1``.
        alpha: Total efficacy error (one-sided for ``sides = 1``).
        power: Requested power in ``(0, 1)``.
        drift: ``theta``, the mean of ``Z`` at full information under the
            alternative; ``None`` solves it so that the achieved power equals
            ``power``.
        sides: 1 or 2.
        binding: Whether futility stopping enters the null integral.
        efficacy_spending: ``"obrien-fleming"``, ``"pocock"`` or a cumulative
            callable ``a(t)`` with ``a(t_K) = alpha``.
        futility_spending: As above for the beta spent; named functions use
            total ``1 - power``.
        futility_looks: Zero-based indices of the interim looks with a
            futility boundary; ``None`` for every interim look, an empty
            sequence for none.
        panels: Quadrature panels of 24 nodes per look.

    Returns:
        The boundaries with the null and alternative operating
        characteristics.

    Raises:
        ValueError: If an argument is invalid, a binding design is requested
            with a custom drift that cannot be bracketed, or the requested
            power cannot be reached for a drift in ``(0, 15]``.

    References:
        [EQ-MEAS-PLAN-012], [REF-LAN-DEMETS-1983].

    """
    t = _fractions(information_fractions)
    side = _check_sides(sides)
    level = require_probability(alpha, name="alpha")
    target = require_probability(power, name="power")
    n_panels = _count(panels, "panels", 2)
    count = len(t)
    if futility_looks is None:
        flags = [k < count - 1 for k in range(count)]
    else:
        flags = [False] * count
        for index in futility_looks:
            if isinstance(index, bool) or not isinstance(index, int):
                raise ValueError("futility_looks must be integers")
            if not 0 <= index < count - 1:
                raise ValueError("futility_looks must index interim looks")
            flags[index] = True
    a_fun = _spending(efficacy_spending, level, "efficacy")
    alpha_cum = [require_finite_real(a_fun(x), name="spent alpha") for x in t]
    increments = [b - a for a, b in zip([0.0, *alpha_cum[:-1]], alpha_cum, strict=True)]
    if any(v <= 0.0 for v in increments) or alpha_cum[-1] >= 1.0:
        raise ValueError("the spending function must increase strictly over the looks")
    b_fun = _spending(futility_spending, 1.0 - target, "futility")
    beta_cum = [require_finite_real(b_fun(x), name="spent beta") for x in t]
    if any(b < a for a, b in zip(beta_cum, beta_cum[1:], strict=False)):
        raise ValueError("the futility spending function must be nondecreasing")
    fixed = (
        None if binding else _efficacy_without_futility(t, alpha_cum, side, n_panels)
    )

    def solve(theta: float) -> _Solution:
        """Solve the design for one drift.

        References:
            [EQ-MEAS-PLAN-012].

        """
        return _solve_design(
            t, alpha_cum, beta_cum, flags, theta, side, binding, n_panels, fixed
        )

    fixed_drift = _NORMAL.inv_cdf(1.0 - level / side) + _NORMAL.inv_cdf(target)
    if drift is None:

        def gap(theta: float) -> float:
            """Return achieved power minus the target at drift ``theta``.

            References:
                [EQ-MEAS-PLAN-012].

            """
            try:
                return math.fsum(solve(theta).efficacy_h1) - target
            except ValueError:
                # With a binding futility boundary, a drift so large that the
                # beta increments force high boundaries leaves no null
                # probability to spend later: treat it as "too much power".
                return target

        low, high = 0.5 * fixed_drift, 3.0 * fixed_drift
        if gap(low) > 0.0 or gap(high) < 0.0:
            raise ValueError(
                "the requested power cannot be reached for a drift between "
                "0.5 and 3 times the fixed-sample drift"
            )
        theta_used = brent_root(gap, low, high, tolerance=1e-10).root
    else:
        theta_used = require_finite_real(drift, name="drift")
        if theta_used <= 0.0:
            raise ValueError("drift must be positive")
    sol = solve(theta_used)
    null = _characteristics(sol.efficacy, sol.futility, t, 0.0, side, n_panels)
    alt = _characteristics(sol.efficacy, sol.futility, t, theta_used, side, n_panels)
    ignoring = _characteristics(
        sol.efficacy, [None] * count, t, 0.0, side, n_panels
    ).rejection_probability
    return FutilityDesign(
        side,
        binding,
        t,
        level,
        target,
        theta_used,
        tuple(sol.efficacy),
        tuple(sol.futility),
        tuple(alpha_cum),
        tuple(beta_cum),
        null,
        alt,
        null.rejection_probability,
        ignoring,
        alt.rejection_probability,
        (theta_used / fixed_drift) ** 2,
        tuple(sol.notes),
    )


# ------------------------------------------------- confidence sequences


@_equation("EQ-MEAS-PLAN-013")
@_source(
    "REF-HOWARD-ETAL-2021",
    where="arXiv:1810.08240, Section 3.2, Eq. (14)",
    review="equation_read",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_scientific_method(
    "uncertis.normal_mixture_radius", operation="stats.inference.confidence_sequence"
)
def normal_mixture_radius(
    n: int, sigma: float, alpha: float, prior_count: float
) -> float:
    """Return the half-width of the normal-mixture confidence sequence.

    Mixing the martingale ``exp(lambda S_n - lambda^2 n sigma^2 / 2)`` over
    ``lambda ~ N(0, 1 / (m sigma^2))`` and applying Ville's inequality gives
    the half-width ``(sigma / n) sqrt((n + m)(2 ln(1/alpha) + ln(1 + n/m)))``
    for the mean, valid at all ``n`` at once [EQ-MEAS-PLAN-013].

    Args:
        n: Number of observations, at least one.
        sigma: Known standard deviation (or sub-Gaussian scale).
        alpha: Miscoverage level, so the sequence covers with probability at
            least ``1 - alpha`` simultaneously over all ``n``.
        prior_count: ``m > 0``, the mixing precision in units of
            observations.

    Returns:
        The half-width of the interval around the running mean.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-013],
        [REF-HOWARD-ETAL-2021, arXiv:1810.08240, Section 3.2, Eq. (14)].

    """
    count = _count(n, "n", 1)
    s = require_finite_real(sigma, name="sigma")
    m = require_finite_real(prior_count, name="prior_count")
    level = require_probability(alpha, name="alpha")
    if s <= 0.0 or m <= 0.0:
        raise ValueError("sigma and prior_count must be positive")
    log_inverse = math.log(1.0 / level)
    return (
        s / count * math.sqrt((count + m) * (2.0 * log_inverse + math.log1p(count / m)))
    )


@_equation("EQ-MEAS-PLAN-013")
@_scientific_method(
    "uncertis.tune_prior_count", operation="stats.inference.confidence_sequence"
)
def tune_prior_count(target_n: float, alpha: float) -> float:
    """Return the mixing count that minimizes the half-width at ``target_n``.

    Setting the derivative of ``(n + m)(2 ln(1/alpha) + ln(1 + n/m))`` with
    respect to ``m`` to zero gives ``ln(1 + x) - x = -2 ln(1/alpha)`` with
    ``x = n/m``, solved by Brent's method [EQ-MEAS-PLAN-013]. The target
    sample size must be declared in advance; it tunes the width, not the
    coverage.

    Args:
        target_n: Sample size at which the sequence should be tightest.
        alpha: Miscoverage level.

    Returns:
        ``m = target_n / x``.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-013].

    """
    n0 = require_finite_real(target_n, name="target_n")
    level = require_probability(alpha, name="alpha")
    if n0 <= 0.0:
        raise ValueError("target_n must be positive")
    two_l = 2.0 * math.log(1.0 / level)

    def stationarity(x: float) -> float:
        """Return ``ln(1 + x) - x + 2 ln(1/alpha)``.

        References:
            [EQ-MEAS-PLAN-013].

        """
        return math.log1p(x) - x + two_l

    x = brent_root(stationarity, 1e-12, 1e12, tolerance=1e-12).root
    return n0 / x


@dataclass(frozen=True)
class ConfidenceSequence:
    """Running confidence intervals for a mean, valid at every sample size.

    Args:
        sigma: Known standard deviation.
        alpha: Miscoverage level of the whole sequence.
        prior_count: Mixing count ``m`` that was declared.
        counts: ``1, ..., n``.
        means: Running means.
        radii: Half-widths of the normal-mixture sequence.
        lower: Reported lower end (the running maximum of the raw ends when
            ``intersect`` is true).
        upper: Reported upper end (the running minimum of the raw ends when
            ``intersect`` is true).
        intersect: Whether the intervals were intersected over time.

    References:
        [EQ-MEAS-PLAN-013], [REF-HOWARD-ETAL-2021].

    """

    sigma: float
    alpha: float
    prior_count: float
    counts: tuple[int, ...]
    means: tuple[float, ...]
    radii: tuple[float, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    intersect: bool


@_equation("EQ-MEAS-PLAN-013")
@_source(
    "REF-HOWARD-ETAL-2021",
    where="arXiv:1810.08240, Section 3.2, Eq. (14)",
    review="equation_read",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_scientific_method(
    "uncertis.normal_mixture_confidence_sequence",
    operation="stats.inference.confidence_sequence",
)
def normal_mixture_confidence_sequence(
    observations: Sequence[float],
    sigma: float,
    *,
    alpha: float = 0.05,
    prior_count: float | None = None,
    target_n: float | None = None,
    intersect: bool = True,
) -> ConfidenceSequence:
    """Return the confidence sequence of the mean of known-variance data.

    Exactly one of ``prior_count`` and ``target_n`` must be declared before
    the data are seen. The intervals may be read at any stopping time,
    including a time chosen by looking at them, and cover the true mean at
    all times with probability at least ``1 - alpha`` for independent
    normal (or sub-Gaussian) observations with the stated ``sigma``
    [EQ-MEAS-PLAN-013].

    Args:
        observations: Observations in the order collected.
        sigma: Known standard deviation.
        alpha: Miscoverage level of the whole sequence.
        prior_count: Mixing count ``m``.
        target_n: Sample size at which to be tightest; sets ``m`` by
            :func:`tune_prior_count`.
        intersect: Whether to report the running intersection of the
            intervals, which stays valid and never widens.

    Returns:
        Running means, half-widths and interval ends.

    Raises:
        ValueError: If no or both of the tuning arguments are given, or an
            argument is out of range.

    References:
        [EQ-MEAS-PLAN-013],
        [REF-HOWARD-ETAL-2021, arXiv:1810.08240, Section 3.2, Eq. (14)].

    """
    if (prior_count is None) == (target_n is None):
        raise ValueError("declare exactly one of prior_count and target_n")
    level = require_probability(alpha, name="alpha")
    if prior_count is not None:
        m = require_finite_real(prior_count, name="prior_count")
    else:
        assert target_n is not None
        m = tune_prior_count(target_n, level)
    values = [require_finite_real(x, name="observation") for x in observations]
    if not values:
        raise ValueError("at least one observation is required")
    total = 0.0
    counts: list[int] = []
    means: list[float] = []
    radii: list[float] = []
    lower: list[float] = []
    upper: list[float] = []
    low_run, high_run = -math.inf, math.inf
    for n, x in enumerate(values, start=1):
        total += x
        mean = total / n
        r = normal_mixture_radius(n, sigma, level, m)
        lo, hi = mean - r, mean + r
        if intersect:
            low_run, high_run = max(low_run, lo), min(high_run, hi)
            lo, hi = low_run, high_run
        counts.append(n)
        means.append(mean)
        radii.append(r)
        lower.append(lo)
        upper.append(hi)
    return ConfidenceSequence(
        float(sigma),
        level,
        m,
        tuple(counts),
        tuple(means),
        tuple(radii),
        tuple(lower),
        tuple(upper),
        intersect,
    )


@_equation("EQ-MEAS-PLAN-005")
@_equation("EQ-MEAS-PLAN-013")
@_scientific_method(
    "uncertis.confidence_sequence_horizon_miscoverage",
    operation="stats.inference.confidence_sequence",
)
def confidence_sequence_horizon_miscoverage(
    horizon: int, *, alpha: float, prior_count: float, panels: int = 6
) -> float:
    """Return the exact probability that the sequence ever misses by ``horizon``.

    With ``Z_k = S_k / (sigma sqrt(k))`` the boundary of the sequence at look
    ``k`` is ``c_k = sqrt((k + m)(2 ln(1/alpha) + ln(1 + k/m)) / k)``, the
    same for every ``sigma``. The probability that ``|Z_k|`` reaches ``c_k``
    for some ``k <= horizon`` is the recursive integral of
    :func:`uncertis.measurement.design.sequential_crossing_probability` at information
    fractions ``k / horizon`` [EQ-MEAS-PLAN-013]. It is at most ``alpha``.

    Args:
        horizon: Largest sample size considered, at least one.
        alpha: Miscoverage level.
        prior_count: Mixing count ``m``.
        panels: Quadrature panels of 24 nodes per look.

    Returns:
        The null crossing probability up to the horizon.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-013], [EQ-MEAS-PLAN-005].

    """
    n_max = _count(horizon, "horizon", 1)
    level = require_probability(alpha, name="alpha")
    m = require_finite_real(prior_count, name="prior_count")
    if m <= 0.0:
        raise ValueError("prior_count must be positive")
    two_l = 2.0 * math.log(1.0 / level)
    bounds = [
        math.sqrt((k + m) * (two_l + math.log1p(k / m)) / k)
        for k in range(1, n_max + 1)
    ]
    fractions = [k / n_max for k in range(1, n_max + 1)]
    return sequential_crossing_probability(bounds, fractions, panels=panels)


@dataclass(frozen=True)
class ConfidenceSequenceCoverage:
    """Result of a seeded coverage simulation of the confidence sequence.

    Args:
        horizon: Largest sample size per replication.
        replications: Number of simulated sequences.
        alpha: Miscoverage level of the sequence.
        prior_count: Mixing count ``m``.
        seed: Seed of the generator.
        misses: Replications in which the true mean left the interval at
            some ``n <= horizon``.
        miscoverage: ``misses / replications``.
        mcse: Binomial Monte Carlo standard error of ``miscoverage``.
        final_misses: Replications that missed at ``n = horizon`` alone (the
            fixed-sample miscoverage of the sequence at that size).

    References:
        [EQ-MEAS-PLAN-013].

    """

    horizon: int
    replications: int
    alpha: float
    prior_count: float
    seed: int
    misses: int
    miscoverage: float
    mcse: float
    final_misses: int


@_equation("EQ-MEAS-PLAN-010")
@_equation("EQ-MEAS-PLAN-013")
@_scientific_method(
    "uncertis.simulate_confidence_sequence_coverage",
    operation="stats.inference.confidence_sequence_coverage",
)
def simulate_confidence_sequence_coverage(
    horizon: int,
    *,
    alpha: float,
    prior_count: float,
    replications: int,
    seed: int,
    mean: float = 0.0,
    sigma: float = 1.0,
) -> ConfidenceSequenceCoverage:
    """Simulate how often the confidence sequence ever misses the true mean.

    Args:
        horizon: Sample size per replication.
        alpha: Miscoverage level.
        prior_count: Mixing count ``m``.
        replications: Number of independent sequences.
        seed: Seed of the ``random.Random`` generator.
        mean: True mean of the simulated normal data.
        sigma: Standard deviation of the data and of the sequence.

    Returns:
        Counts, the miscoverage and its binomial Monte Carlo standard error.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-013], [EQ-MEAS-PLAN-010].

    """
    n_max = _count(horizon, "horizon", 1)
    reps = _count(replications, "replications", 1)
    level = require_probability(alpha, name="alpha")
    mu = require_finite_real(mean, name="mean")
    s = require_finite_real(sigma, name="sigma")
    m = require_finite_real(prior_count, name="prior_count")
    rng = seeded_generator(seed)
    radii = [normal_mixture_radius(n, s, level, m) for n in range(1, n_max + 1)]
    misses = final = 0
    for _ in range(reps):
        total = 0.0
        missed = False
        for n, r in enumerate(radii, start=1):
            total += rng.gauss(mu, s)
            if abs(total / n - mu) > r:
                missed = True
                if n == n_max:
                    final += 1
        misses += missed
    p = misses / reps
    return ConfidenceSequenceCoverage(
        n_max, reps, level, m, seed, misses, p, math.sqrt(p * (1.0 - p) / reps), final
    )


# ------------------------------------------------------ dropout designs


@dataclass(frozen=True)
class DropoutPower:
    """Power of a balanced design when planned units are independently lost.

    Args:
        design: ``"one-way-anova"`` or ``"two-arm-cluster"``.
        dropout_rate: Probability that a planned unit is lost.
        planned_power: Power with no dropout.
        plug_in_power: Power at the expected retained counts (possibly
            fractional), the usual shortcut; ``nan`` when the expected counts
            leave fewer than one degree of freedom.
        expected_power: Expected power over the binomial retention, counting
            a result that cannot be analysed as power zero.
        expected_information_fraction: Expected information (noncentrality)
            relative to the planned design.
        expected_retained_fraction: Expected share of planned units kept.
        analysis_failure_probability: Probability that the retained data
            cannot be analysed (an empty arm or group, or no residual
            degree of freedom).
        enumerated_probability: Total retention probability enumerated,
            ``1`` up to rounding.

    References:
        [EQ-MEAS-PLAN-014], [REF-HOENIG-HEISEY-2001].

    """

    design: str
    dropout_rate: float
    planned_power: float
    plug_in_power: float
    expected_power: float
    expected_information_fraction: float
    expected_retained_fraction: float
    analysis_failure_probability: float
    enumerated_probability: float


@_equation("EQ-MEAS-PLAN-014")
def _binomial_pmf(n: int, keep: float) -> list[float]:
    """Return the ``Binomial(n, keep)`` probabilities of ``0..n`` retained.

    Args:
        n: Planned units.
        keep: Retention probability.

    Returns:
        The probabilities, computed from log factorials.

    References:
        [EQ-MEAS-PLAN-014].

    """
    if keep <= 0.0:
        return [1.0] + [0.0] * n
    if keep >= 1.0:
        return [0.0] * n + [1.0]
    lk, lq = math.log(keep), math.log1p(-keep)
    return [
        math.exp(
            math.lgamma(n + 1.0)
            - math.lgamma(r + 1.0)
            - math.lgamma(n - r + 1.0)
            + r * lk
            + (n - r) * lq
        )
        for r in range(n + 1)
    ]


@_equation("EQ-MEAS-PLAN-014")
def _check_rate(rate: float) -> float:
    """Validate a dropout rate in ``[0, 1)``.

    Args:
        rate: Candidate probability of losing a unit.

    Returns:
        The rate as a float.

    Raises:
        ValueError: If outside ``[0, 1)``.

    References:
        [EQ-MEAS-PLAN-014]. No mathematical equation is evaluated.

    """
    value = require_finite_real(rate, name="dropout_rate")
    if not 0.0 <= value < 1.0:
        raise ValueError("dropout_rate must lie in [0, 1)")
    return value


@_equation("EQ-MEAS-PLAN-001")
@_equation("EQ-MEAS-PLAN-014")
@_scientific_method(
    "uncertis.anova_power_with_dropout", operation="stats.design.power_with_dropout"
)
def anova_power_with_dropout(
    means: Sequence[float],
    n_per_group: int,
    sigma: float,
    dropout_rate: float,
    *,
    alpha: float = 0.05,
) -> DropoutPower:
    """Return the power of the one-way ANOVA when subjects drop out.

    Each of the ``n`` planned observations per group is kept independently
    with probability ``1 - delta``. For retained counts ``n_g`` the F test
    has ``(k - 1, N - k)`` degrees of freedom and noncentrality
    ``sum n_g (mu_g - mu_w)^2 / sigma^2`` with the retained-weighted mean
    ``mu_w``; the expected power is the sum over all binomial outcomes, with
    an unanalysable outcome counting as power zero [EQ-MEAS-PLAN-014].
    Dropout is assumed independent of the outcome (missing completely at
    random).

    Args:
        means: Group means under the alternative, at least two.
        n_per_group: Planned observations per group, at least two.
        sigma: Common within-group standard deviation.
        dropout_rate: Probability that an observation is lost, in ``[0, 1)``.
        alpha: Significance level.

    Returns:
        Planned, plug-in and expected power and the expected information.

    Raises:
        ValueError: If an argument is out of range or the enumeration would
            exceed 250000 outcomes.

    References:
        [EQ-MEAS-PLAN-014], [EQ-MEAS-PLAN-001].

    """
    if len(means) < 2:
        raise ValueError("at least two group means are required")
    n = _count(n_per_group, "n_per_group", 2)
    mu = [require_finite_real(v, name="mean") for v in means]
    s = require_finite_real(sigma, name="sigma")
    if s <= 0.0:
        raise ValueError("sigma must be positive")
    level = require_probability(alpha, name="alpha")
    rate = _check_rate(dropout_rate)
    k = len(mu)
    if (n + 1) ** k > _MAX_ENUMERATION:
        raise ValueError("too many retention outcomes to enumerate")
    pmf = _binomial_pmf(n, 1.0 - rate)
    critical: dict[int, float] = {}

    def power_at(counts: Sequence[float], df2: float) -> tuple[float, float]:
        """Return the F power and noncentrality for retained counts.

        References:
            [EQ-MEAS-PLAN-014], [EQ-MEAS-PLAN-001].

        """
        total = math.fsum(counts)
        centre = math.fsum(c * m for c, m in zip(counts, mu, strict=True)) / total
        lam = (
            math.fsum(c * (m - centre) ** 2 for c, m in zip(counts, mu, strict=True))
            / s**2
        )
        key = round(df2 * 1e6)
        if key not in critical:
            critical[key] = float(FisherF(k - 1, df2).quantile(1.0 - level))
        return noncentral_f_sf(critical[key], k - 1, df2, lam), lam

    planned, planned_lam = power_at([float(n)] * k, float(k * (n - 1)))
    expected = information = failure = mass = kept = 0.0
    for counts in product(range(n + 1), repeat=k):
        p = math.prod(pmf[c] for c in counts)
        if p <= 0.0:
            continue
        mass += p
        kept += p * sum(counts)
        total = sum(counts)
        if min(counts) < 1 or total - k < 1:
            failure += p
            continue
        pw, lam = power_at([float(c) for c in counts], float(total - k))
        expected += p * pw
        information += p * lam
    df_plug = k * ((1.0 - rate) * n - 1.0)
    if df_plug > 0.0:
        plug = power_at([(1.0 - rate) * n] * k, df_plug)[0]
    else:
        plug = math.nan
    return DropoutPower(
        "one-way-anova",
        rate,
        planned,
        plug,
        expected,
        information / planned_lam if planned_lam > 0.0 else math.nan,
        kept / (k * n),
        failure,
        mass,
    )


@_equation("EQ-MEAS-PLAN-009")
@_equation("EQ-MEAS-PLAN-014")
@_scientific_method(
    "uncertis.cluster_power_with_dropout",
    operation="measurement.design.power_under_dropout",
)
def cluster_power_with_dropout(
    clusters_per_arm: int,
    replicates: int,
    sigma_between: float,
    sigma_within: float,
    effect: float,
    dropout_rate: float,
    *,
    alpha: float = 0.05,
) -> DropoutPower:
    """Return the power of the two-arm cluster design when clusters drop out.

    Each planned cluster is kept independently with probability
    ``1 - delta``. With ``a_1`` and ``a_2`` clusters left, the pooled t test
    on cluster means has ``a_1 + a_2 - 2`` degrees of freedom and
    noncentrality ``effect / sqrt(V (1/a_1 + 1/a_2))`` with
    ``V = sigma_b^2 + sigma_w^2 / m``. The information is the reciprocal of
    the variance of the difference. At ``delta = 0`` the power equals
    :func:`uncertis.measurement.design.cluster_treatment_power` [EQ-MEAS-PLAN-014].
    Dropout of single replicates inside a cluster is not modelled.

    Args:
        clusters_per_arm: Planned clusters per arm, at least 2.
        replicates: Replicates per cluster, at least 1.
        sigma_between: Between-cluster standard deviation.
        sigma_within: Within-cluster standard deviation, positive.
        effect: True difference between the arm means.
        dropout_rate: Probability that a cluster is lost, in ``[0, 1)``.
        alpha: Two-sided level.

    Returns:
        Planned, plug-in and expected power and the expected information.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-014], [EQ-MEAS-PLAN-009].

    """
    a = _count(clusters_per_arm, "clusters_per_arm", 2)
    m = _count(replicates, "replicates", 1)
    sb = _nonneg(sigma_between, "sigma_between")
    sw = require_finite_real(sigma_within, name="sigma_within")
    if sw <= 0.0:
        raise ValueError("sigma_within must be positive")
    delta = require_finite_real(effect, name="effect")
    level = require_probability(alpha, name="alpha")
    rate = _check_rate(dropout_rate)
    var = sb**2 + sw**2 / m

    def power_at(a1: float, a2: float) -> tuple[float, float]:
        """Return the t-test power and information for retained clusters.

        References:
            [EQ-MEAS-PLAN-014], [EQ-MEAS-PLAN-009].

        """
        df = a1 + a2 - 2.0
        info = 1.0 / (var * (1.0 / a1 + 1.0 / a2))
        nc = abs(delta) * math.sqrt(info)
        crit = float(StudentT(df).quantile(1.0 - level / 2.0))
        return (
            min(
                1.0,
                1.0 - noncentral_t_cdf(crit, df, nc) + noncentral_t_cdf(-crit, df, nc),
            ),
            info,
        )

    planned, planned_info = power_at(float(a), float(a))
    pmf = _binomial_pmf(a, 1.0 - rate)
    expected = information = failure = mass = kept = 0.0
    for a1, a2 in product(range(a + 1), repeat=2):
        p = pmf[a1] * pmf[a2]
        if p <= 0.0:
            continue
        mass += p
        kept += p * (a1 + a2)
        if a1 < 1 or a2 < 1 or a1 + a2 - 2 < 1:
            failure += p
            continue
        pw, info = power_at(float(a1), float(a2))
        expected += p * pw
        information += p * info
    kept_expected = (1.0 - rate) * a
    plug = (
        power_at(kept_expected, kept_expected)[0]
        if 2 * kept_expected - 2 >= 1
        else math.nan
    )
    return DropoutPower(
        "two-arm-cluster",
        rate,
        planned,
        plug,
        expected,
        information / planned_info,
        kept / (2 * a),
        failure,
        mass,
    )
