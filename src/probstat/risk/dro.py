"""Worst-case expectations over finite-scenario ambiguity sets of probabilities.

A loss vector ``L`` on ``n`` scenarios and nominal probabilities ``p`` are given;
the ambiguity set contains the probability vectors ``q`` near ``p``. The worst
case is ``sup_q sum_i q_i L_i`` (larger loss is worse). Two sets are provided:

* the L1 (total-variation) ball ``||q - p||_1 <= rho``, solved by a greedy mass
  transfer whose optimality is proved in EQ-RISK-DRO-001, and
* the Kullback-Leibler ball ``KL(q || p) <= rho``, solved through its scalar
  dual in EQ-RISK-DRO-002, with the worst probabilities, a feasible primal value
  and a dual upper bound, so the pair brackets the worst case.

The radius is a modelling input. Nothing here calibrates it, and an arbitrary
radius is not a confidence level for the data-generating distribution.

Conventions:

* The L1 radius ``rho`` is the sum of absolute differences; the total-variation
  distance is ``rho / 2``. ``convention="tv"`` accepts the latter.
* The L1 ball lives on the listed scenarios: a scenario of probability zero may
  receive mass. The KL ball needs ``q`` absolutely continuous with respect to
  ``p``, so zero-probability scenarios cannot carry mass; they are refused by
  default or, on request, removed and reported.
* Worst probabilities are not unique when losses tie; the value is.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from probstat.foundations import require_finite_real

from .measures import value_at_risk
from .optimization import _scenarios

TV_CONVENTIONS = ("l1", "tv")
ZERO_WEIGHT_POLICIES = ("refuse", "restrict")


@dataclass(frozen=True, slots=True)
class TotalVariationWorstCase:
    """Worst-case expectation over an L1 ball around the nominal probabilities.

    Args:
        value: ``max { q . L : q in the simplex, ||q - p||_1 <= radius_l1 }``.
        weights: Worst probabilities ``q`` (input order); one of possibly many
            when losses tie.
        nominal_value: ``p . L``.
        radius_l1: The L1 radius used.
        radius_tv: ``radius_l1 / 2``, the largest total-variation distance.
        moved_mass: Probability mass moved from the lowest to the highest
            losses, ``min(radius_tv, 1 - mass at the highest loss)``.
        l1_distance: ``||q - p||_1`` of the returned weights.
        dual_bound: A weak-duality upper bound on the worst case, the
            conditional-value-at-risk form of EQ-RISK-DRO-001 at one ``eta``.
        dual_gap: ``dual_bound - value``; zero up to rounding.
        saturated: ``True`` when the radius reaches the whole simplex or the
            whole mass below the highest loss was moved, so a larger radius
            would change nothing.

    References:
        [EQ-RISK-DRO-001].

    """

    value: float
    weights: tuple[float, ...]
    nominal_value: float
    radius_l1: float
    radius_tv: float
    moved_mass: float
    l1_distance: float
    dual_bound: float
    dual_gap: float
    saturated: bool


@dataclass(frozen=True, slots=True)
class KLWorstCase:
    """Worst-case expectation over a Kullback-Leibler ball.

    The ``value`` is attained by feasible probabilities (``kl <= radius`` up to
    rounding) and ``dual_value`` is an upper bound by weak duality, so the worst
    case lies in ``[value, dual_value]``.

    Args:
        value: ``q . L`` for the returned feasible weights.
        weights: Worst probabilities ``q`` (input order; zero on removed
            scenarios), the exponential tilt of ``p`` unless a limit applies.
        nominal_value: ``p . L`` over the support.
        radius: The KL radius ``rho`` (nats).
        kl: ``KL(q || p)`` of the returned weights.
        eta: Dual variable at the returned weights; ``None`` for a constant
            loss, ``math.inf`` for radius zero, and ``0.0`` in the maximum-loss
            limit.
        dual_value: ``inf_eta eta rho + eta log sum_i p_i exp(L_i / eta)``
            evaluated at the bracket of the solution.
        dual_gap: ``dual_value - value``; zero up to the bisection tolerance.
        regime: ``"interior"``, ``"nominal"`` (radius zero), ``"max_loss_limit"``
            (radius at least ``-log`` of the probability of the highest loss, so
            the worst case is that loss) or ``"constant_loss"``.
        max_loss_radius: ``-log(P(L = max L))``, the smallest radius whose worst
            case is the highest loss; ``math.inf`` when ``L`` is constant.
        converged: ``False`` when the bisection hit its cap before the bracket
            closed (the gap then states the remaining uncertainty).
        iterations: Bisection steps.
        removed: Indices of the zero-probability scenarios that were removed.

    References:
        [EQ-RISK-DRO-002].

    """

    value: float
    weights: tuple[float, ...]
    nominal_value: float
    radius: float
    kl: float
    eta: float | None
    dual_value: float
    dual_gap: float
    regime: str
    max_loss_radius: float
    converged: bool
    iterations: int
    removed: tuple[int, ...]


def worst_case_expectation_tv(
    losses: Iterable[float],
    weights: Iterable[float] | None,
    radius: float,
    *,
    convention: str = "l1",
) -> TotalVariationWorstCase:
    """Return the worst expectation over an L1 ball by greedy mass transfer.

    The mass ``min(rho / 2, 1)`` is taken from the scenarios of lowest loss,
    lowest first, and given to the scenarios of highest loss; ties inside a
    level are split in proportion to their probability (equally when those
    probabilities are zero).

    Args:
        losses: Non-empty finite scenario losses (larger is worse).
        weights: Nominal probabilities (normalized internally) or ``None`` for
            equal probabilities.
        radius: Non-negative finite radius in the stated convention.
        convention: ``"l1"`` if ``radius`` bounds ``||q - p||_1`` or ``"tv"``
            if it bounds the total-variation distance (half the L1 norm).

    Returns:
        A :class:`TotalVariationWorstCase`.

    Raises:
        ValueError: If an input is invalid or the convention is unknown.

    Equation:
        [EQ-RISK-DRO-001].

    References:
        [EQ-RISK-DRO-001]. The greedy rule and its proof are derived here.

    """
    if convention not in TV_CONVENTIONS:
        raise ValueError(f"convention must be one of {TV_CONVENTIONS}")
    size = require_finite_real(radius, name="radius")
    if size < 0.0:
        raise ValueError("radius must be non-negative")
    radius_l1 = size if convention == "l1" else 2.0 * size
    values, probabilities = _scenarios(losses, weights)
    top = max(values)
    top_group = [i for i, v in enumerate(values) if v == top]
    top_mass = math.fsum(probabilities[i] for i in top_group)
    available = max(0.0, 1.0 - top_mass)
    wanted = min(radius_l1 / 2.0, 1.0)
    moved = min(wanted, available)
    removal = [0.0] * len(values)
    remaining = moved
    below = sorted((i for i, v in enumerate(values) if v < top), key=values.__getitem__)
    position = 0
    while remaining > 0.0 and position < len(below):
        level = values[below[position]]
        group = [i for i in below[position:] if values[i] == level]
        group_mass = math.fsum(probabilities[i] for i in group)
        if remaining >= group_mass:
            for i in group:
                removal[i] = probabilities[i]
            remaining -= group_mass
        else:
            for i in group:
                removal[i] = probabilities[i] * remaining / group_mass
            remaining = 0.0
        position += len(group)
    taken = math.fsum(removal)
    worst = list(probabilities)
    for i, r in enumerate(removal):
        worst[i] -= r
    for i in top_group:
        share = probabilities[i] / top_mass if top_mass > 0.0 else 1.0 / len(top_group)
        worst[i] += taken * share
    value = math.fsum(q * v for q, v in zip(worst, values, strict=True))
    nominal = math.fsum(p * v for p, v in zip(probabilities, values, strict=True))
    dual = _tv_dual_bound(values, probabilities, wanted)
    return TotalVariationWorstCase(
        value=value,
        weights=tuple(worst),
        nominal_value=nominal,
        radius_l1=radius_l1,
        radius_tv=radius_l1 / 2.0,
        moved_mass=taken,
        l1_distance=math.fsum(
            abs(q - p) for q, p in zip(worst, probabilities, strict=True)
        ),
        dual_bound=dual,
        dual_gap=dual - value,
        saturated=radius_l1 / 2.0 >= available,
    )


def _tv_dual_bound(
    values: tuple[float, ...], probabilities: tuple[float, ...], mass: float
) -> float:
    """Return the weak-duality upper bound of EQ-RISK-DRO-001.

    Args:
        values: Scenario losses.
        probabilities: Normalized nominal probabilities.
        mass: Transferred mass ``m = min(rho / 2, 1)`` in ``[0, 1]``.

    Returns:
        ``m max L + (1 - m) eta + E[(L - eta)^+]`` at ``eta`` equal to the
        lower ``m`` quantile of the nominal law (``min L`` over the support at
        ``m = 0`` and ``max L`` at ``m = 1``); an upper bound at every ``eta``.

    References:
        [EQ-RISK-DRO-001]. The bound is derived here.

    """
    top = max(values)
    if mass >= 1.0:
        eta = top
    elif mass <= 0.0:
        eta = min(v for v, p in zip(values, probabilities, strict=True) if p > 0.0)
    else:
        eta = value_at_risk(values, mass, weights=probabilities)
    excess = math.fsum(
        p * (v - eta) for v, p in zip(values, probabilities, strict=True) if v > eta
    )
    return mass * top + (1.0 - mass) * eta + excess


def _logsumexp(terms: list[float]) -> float:
    """Return ``log sum exp(terms)`` without overflow.

    Args:
        terms: Non-empty finite or ``-inf`` numbers, at least one finite.

    Returns:
        The logarithm of the sum of exponentials.

    References:
        [EQ-RISK-DRO-002]. The identity is elementary.

    """
    peak = max(terms)
    return peak + math.log(math.fsum(math.exp(t - peak) for t in terms))


def _tilt(
    log_p: list[float], shifted: list[float], s: float
) -> tuple[list[float], float, float]:
    """Return the exponential tilt of ``p`` and its Kullback-Leibler divergence.

    Args:
        log_p: Logarithms of the support probabilities.
        shifted: ``(L_i - max L) / (max L - min L)`` in ``[-1, 0]``.
        s: Tilt strength ``s = (max L - min L) / eta`` at least zero.

    Returns:
        The tilted probabilities ``q_i`` proportional to ``p_i exp(s x_i)``,
        ``KL(q || p) = s sum_i q_i x_i - log sum_j p_j exp(s x_j)`` and that
        log-sum-exp.

    References:
        [EQ-RISK-DRO-002]. The identity is derived here.

    """
    exponents = [lp + s * x for lp, x in zip(log_p, shifted, strict=True)]
    lse = _logsumexp(exponents)
    q = [math.exp(e - lse) for e in exponents]
    kl = s * math.fsum(w * x for w, x in zip(q, shifted, strict=True)) - lse
    return q, max(kl, 0.0), lse


def kl_dual_objective(
    eta: float,
    losses: Iterable[float],
    weights: Iterable[float] | None,
    radius: float,
) -> float:
    """Return ``eta rho + eta log sum_i p_i exp(L_i / eta)`` stably.

    Args:
        eta: Positive finite dual variable.
        losses: Non-empty finite scenario losses.
        weights: Nominal probabilities (normalized internally) or ``None``;
            scenarios of probability zero do not enter the sum.
        radius: Non-negative KL radius.

    Returns:
        The dual objective, an upper bound on the worst case over the KL ball
        for every positive ``eta``; computed as ``eta rho + max L + eta log
        sum_i p_i exp((L_i - max L) / eta)``.

    Raises:
        ValueError: If an input is invalid or ``eta`` is not positive.

    Equation:
        [EQ-RISK-DRO-002].

    References:
        [EQ-RISK-DRO-002]. The bound is the Gibbs variational inequality,
        proved in the ADR.

    """
    scale = require_finite_real(eta, name="eta")
    if scale <= 0.0:
        raise ValueError("eta must be positive")
    rho = require_finite_real(radius, name="radius")
    if rho < 0.0:
        raise ValueError("radius must be non-negative")
    values, probabilities = _scenarios(losses, weights)
    top = max(v for v, p in zip(values, probabilities, strict=True) if p > 0.0)
    terms = [
        math.log(p) + (v - top) / scale
        for v, p in zip(values, probabilities, strict=True)
        if p > 0.0
    ]
    return scale * rho + top + scale * _logsumexp(terms)


def worst_case_expectation_kl(
    losses: Iterable[float],
    weights: Iterable[float] | None,
    radius: float,
    *,
    zero_weights: str = "refuse",
    max_iterations: int = 300,
) -> KLWorstCase:
    """Return the worst expectation over a Kullback-Leibler ball.

    The worst probabilities are the exponential tilt ``q_i proportional to
    p_i exp(L_i / eta)`` whose divergence from ``p`` equals the radius; the
    tilt strength ``s = (max L - min L) / eta`` is found by bisection on the
    divergence, which is strictly increasing in ``s``. The limits are explicit:
    radius zero returns the nominal law, a radius of at least ``-log P(L = max
    L)`` returns the nominal law conditioned on the highest loss, and a
    constant loss returns the nominal law.

    Args:
        losses: Non-empty finite scenario losses (larger is worse).
        weights: Nominal probabilities (normalized internally) or ``None``.
        radius: Non-negative finite KL radius in nats.
        zero_weights: ``"refuse"`` raises when a probability is zero;
            ``"restrict"`` removes those scenarios, gives them probability
            zero in the answer and lists them in ``removed``.
        max_iterations: Cap on bisection steps for the bracket and the root.

    Returns:
        A :class:`KLWorstCase` with the worst weights, a feasible primal value
        and a dual upper bound.

    Raises:
        ValueError: If an input is invalid, the policy is unknown, or a
            probability is zero under ``"refuse"``.

    Equation:
        [EQ-RISK-DRO-002].

    References:
        [EQ-RISK-DRO-002]. The dual, the tilt and the limits are derived here.

    """
    if zero_weights not in ZERO_WEIGHT_POLICIES:
        raise ValueError(f"zero_weights must be one of {ZERO_WEIGHT_POLICIES}")
    rho = require_finite_real(radius, name="radius")
    if rho < 0.0:
        raise ValueError("radius must be non-negative")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
        raise TypeError("max_iterations must be an integer")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least one")
    all_values, all_probabilities = _scenarios(losses, weights)
    removed = tuple(i for i, p in enumerate(all_probabilities) if p == 0.0)
    if removed and zero_weights == "refuse":
        raise ValueError(
            "scenarios of probability zero cannot carry mass in a KL ball; "
            f"indices {list(removed)}; pass zero_weights='restrict' to remove them"
        )
    keep = [i for i in range(len(all_values)) if i not in removed]
    values = [all_values[i] for i in keep]
    probabilities = [all_probabilities[i] for i in keep]
    total = math.fsum(probabilities)
    probabilities = [p / total for p in probabilities]
    nominal = math.fsum(p * v for p, v in zip(probabilities, values, strict=True))

    def expand(support: list[float]) -> tuple[float, ...]:
        """Return support weights on the full scenario list.

        Args:
            support: Weights of the retained scenarios.

        Returns:
            Weights of every input scenario, zero on removed ones.

        References:
            [EQ-RISK-DRO-002]. No equation is evaluated.

        """
        full = [0.0] * len(all_values)
        for position, index in enumerate(keep):
            full[index] = support[position]
        return tuple(full)

    top = max(values)
    low = min(values)
    spread = top - low
    top_group = [i for i, v in enumerate(values) if v == top]
    top_mass = math.fsum(probabilities[i] for i in top_group)
    max_loss_radius = math.inf if spread == 0.0 else -math.log(top_mass)

    def done(
        q: list[float],
        regime: str,
        eta: float | None,
        dual: float,
        converged: bool,
        iterations: int,
    ) -> KLWorstCase:
        """Assemble the result from feasible weights.

        Args:
            q: Feasible weights on the retained scenarios.
            regime: Name of the regime.
            eta: Dual variable to report.
            dual: Dual upper bound.
            converged: Whether the bracket closed.
            iterations: Bisection steps used.

        Returns:
            The result record.

        References:
            [EQ-RISK-DRO-002]. No equation is evaluated.

        """
        value = math.fsum(w * v for w, v in zip(q, values, strict=True))
        divergence = math.fsum(
            w * math.log(w / p)
            for w, p in zip(q, probabilities, strict=True)
            if w > 0.0
        )
        return KLWorstCase(
            value=value,
            weights=expand(q),
            nominal_value=nominal,
            radius=rho,
            kl=max(divergence, 0.0),
            eta=eta,
            dual_value=dual,
            dual_gap=dual - value,
            regime=regime,
            max_loss_radius=max_loss_radius,
            converged=converged,
            iterations=iterations,
            removed=removed,
        )

    if spread == 0.0:
        return done(list(probabilities), "constant_loss", None, nominal, True, 0)
    if rho == 0.0:
        return done(list(probabilities), "nominal", math.inf, nominal, True, 0)
    if rho >= max_loss_radius:
        limit = [
            probabilities[i] / top_mass if i in top_group else 0.0
            for i in range(len(values))
        ]
        return done(limit, "max_loss_limit", 0.0, top, True, 0)

    log_p = [math.log(p) for p in probabilities]
    shifted = [(v - top) / spread for v in values]

    def residual(s: float) -> float:
        """Return ``KL(q_s || p) - rho``, increasing in ``s``.

        Args:
            s: Tilt strength.

        Returns:
            The signed distance of the divergence to the radius.

        References:
            [EQ-RISK-DRO-002].

        """
        return _tilt(log_p, shifted, s)[1] - rho

    lower = 0.0
    upper = 1.0
    steps = 0
    while residual(upper) < 0.0 and steps < max_iterations and upper <= 1e15:
        lower = upper
        upper *= 2.0
        steps += 1
    bracketed = residual(upper) >= 0.0
    if not bracketed:
        lower = upper
    while bracketed and steps < max_iterations:
        if upper - lower <= 4.0 * math.ulp(upper):
            break
        middle = 0.5 * (lower + upper)
        if residual(middle) <= 0.0:
            lower = middle
        else:
            upper = middle
        steps += 1
    converged = bracketed and upper - lower <= 4.0 * math.ulp(upper)
    strength = lower if lower > 0.0 else upper
    q, _, _ = _tilt(log_p, shifted, strength)
    dual_candidates: list[float] = []
    for s in (lower, upper):
        if s > 0.0:
            dual_candidates.append(
                kl_dual_objective(spread / s, values, probabilities, rho)
            )
    result = done(
        q,
        "interior",
        spread / strength,
        min(dual_candidates),
        converged,
        steps,
    )
    return result


__all__ = [
    "TV_CONVENTIONS",
    "ZERO_WEIGHT_POLICIES",
    "KLWorstCase",
    "TotalVariationWorstCase",
    "kl_dual_objective",
    "worst_case_expectation_kl",
    "worst_case_expectation_tv",
]
