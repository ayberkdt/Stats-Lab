"""Worst-case expectations over finite-scenario ambiguity sets of probabilities.

A loss vector ``L`` on ``n`` scenarios and nominal probabilities ``p`` are given;
the ambiguity set contains the probability vectors ``q`` near ``p``. The worst
case is ``sup_q sum_i q_i L_i`` (larger loss is worse). Two sets are provided:

* the L1 (total-variation) ball ``||q - p||_1 <= rho``, solved by a greedy mass
  transfer whose optimality is proved in EQ-RISK-DRO-001, and
* the Kullback-Leibler ball ``KL(q || p) <= rho``, solved through its scalar
  dual in EQ-RISK-DRO-002, with the worst probabilities, a feasible primal value
  and a dual upper bound; the pair brackets the worst case when the result
  says it converged.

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
from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.engineering.risk.measures._shared import exact_fraction as _exact
from uncertis.engineering.risk.measures.cvar_optimization import _scenarios
from uncertis.engineering.risk.measures.loss_measures import value_at_risk

TV_CONVENTIONS = ("l1", "tv")
ZERO_WEIGHT_POLICIES = ("refuse", "restrict")
_SERIES_LIMIT = 0.5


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

    The ``value`` is attained by the returned weights, whose divergence
    ``kl`` is at most ``radius`` (recomputed directly from the weights, and
    repaired or replaced by the nominal law if necessary). ``dual_value`` is an
    upper bound on the worst case: by weak duality, or, when ``dual_source`` is
    ``"pinsker_range"``, by Pinsker's inequality and the range of the losses.
    When ``converged`` is ``True`` the worst case lies in ``[value,
    dual_value]``; when it is ``False`` the bracketing was not established (the
    iteration cap was hit or the computed dual had to be replaced) and only
    ``value <= worst case <= dual_value`` as stated by the bound used holds.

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
        dual_gap: ``dual_value - value``, never negative; small when
            ``converged`` is ``True`` (the width of the bracket of the tilt
            strength and rounding), large when only the fallback bound holds.
        regime: ``"interior"``, ``"nominal"`` (radius zero), ``"max_loss_limit"``
            (radius at least ``-log`` of the probability of the highest loss, so
            the worst case is that loss) or ``"constant_loss"``.
        max_loss_radius: ``-log(P(L = max L))``, the smallest radius whose worst
            case is the highest loss; ``math.inf`` when ``L`` is constant.
        converged: ``False`` when the bisection hit its cap before the bracket
            closed or the dual had to be replaced by the fallback bound.
        dual_source: ``"dual"`` (weak duality at the bracket), ``"exact"``
            (limits and constant loss, where the bound is the worst case
            itself) or ``"pinsker_range"`` (fallback bound).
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
    dual_source: str


@_equation("EQ-RISK-DRO-001")
@_scientific_method(
    "uncertis.worst_case_expectation_tv",
    operation="engineering.risk.worst_case_expectation",
)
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
        ValueError: If an input is invalid, the convention is unknown or the loss
            range overflows.

    Equation:
        [EQ-RISK-DRO-001].

    References:
        [EQ-RISK-DRO-001]. The greedy rule is a fractional knapsack
        (classical, not read); the proof is derived here.

    """
    if convention not in TV_CONVENTIONS:
        raise ValueError(f"convention must be one of {TV_CONVENTIONS}")
    size = require_finite_real(radius, name="radius")
    if size < 0.0:
        raise ValueError("radius must be non-negative")
    radius_l1 = size if convention == "l1" else 2.0 * size
    values, probabilities = _scenarios(losses, weights)
    top = max(values)
    if not math.isfinite(top - min(values)):
        raise ValueError("the loss range max L - min L overflows; rescale the losses")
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


@_equation("EQ-RISK-DRO-001")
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


@_equation("EQ-RISK-DRO-002")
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


@_equation("EQ-RISK-DRO-002")
def _expm1_minus_argument(u: float) -> float:
    """Return ``expm1(u) - u`` without cancellation for small ``u``.

    Args:
        u: Finite real number.

    Returns:
        The Taylor series ``sum_(k >= 2) u^k / k!`` (23 terms) for ``|u| < 0.5``
        and the difference of the two library values otherwise, where the
        result is at least 0.1 and nothing cancels.

    References:
        [EQ-RISK-DRO-002]. The series is elementary.

    """
    if abs(u) < _SERIES_LIMIT:
        term = u * u / 2.0
        total = term
        for k in range(3, 24):
            term *= u / k
            total += term
        return total
    return math.expm1(u) - u


@_equation("EQ-RISK-DRO-002")
def _kl_term(delta: float) -> float:
    """Return ``(1 + delta) log(1 + delta) - delta`` without cancellation.

    Args:
        delta: Relative change ``(q - p) / p`` of a probability, at least -1.

    Returns:
        The nonnegative term ``h(delta)`` with ``KL(q || p) = sum_i p_i
        h(delta_i)`` for probability vectors; ``1`` at ``delta = -1``. The
        series ``sum_(k >= 2) (-delta)^k / (k (k - 1))`` is used for ``|delta|
        < 0.1``.

    References:
        [EQ-RISK-DRO-002]. The identity is derived here.

    """
    if delta <= -1.0:
        return 1.0
    if abs(delta) < 0.1:
        total = 0.0
        power = delta * delta
        sign = 1.0
        for k in range(2, 16):
            total += sign * power / (k * (k - 1))
            power *= delta
            sign = -sign
        return total
    return (1.0 + delta) * math.log1p(delta) - delta


@_equation("EQ-RISK-DRO-002")
def _kl_direct(q: list[float], p: list[float]) -> float:
    """Return ``KL(q || p)`` of two probability vectors, accurate for small gaps.

    Args:
        q: Probabilities.
        p: Positive nominal probabilities of the same length.

    Returns:
        ``sum_i p_i h((q_i - p_i) / p_i)``; the linear term cancels analytically
        instead of by rounding, so a divergence of ``1e-30`` is resolved.

    References:
        [EQ-RISK-DRO-002]. The identity is derived here.

    """
    return math.fsum(pi * _kl_term((qi - pi) / pi) for qi, pi in zip(q, p, strict=True))


@dataclass(frozen=True, slots=True)
class _Support:
    """Scaled description of a nominal law and its losses (internal).

    Args:
        p: Positive probabilities summing to one.
        log_p: Their logarithms.
        centred: ``(L_i - mean) / spread`` with ``sum_i p_i centred_i`` removed
            by one correction pass.
        shifted: ``(L_i - max L) / spread`` in ``[-1, 0]``.
        mean: Nominal mean ``p . L``.
        top: ``max L``.
        spread: ``max L - min L``, positive and finite.
        variance: ``sum_i p_i centred_i^2``.
        mean_centred: Residual ``sum_i p_i centred_i`` after the correction.
        largest: ``max_i |centred_i|``.

    References:
        [EQ-RISK-DRO-002]. No equation is evaluated.

    """

    p: list[float]
    log_p: list[float]
    centred: list[float]
    shifted: list[float]
    mean: float
    top: float
    spread: float
    variance: float
    mean_centred: float
    largest: float


@_equation("EQ-RISK-DRO-002")
def _state(support: _Support, rho: float, s: float) -> tuple[list[float], float, float]:
    """Return the tilted law, its divergence and the dual value at strength ``s``.

    For ``s * max|centred| <= 1`` the quantities are evaluated around the nominal
    mean with ``expm1`` and ``log1p`` (EQ-RISK-DRO-002): ``Z = 1 + E`` with ``E
    = s m + sum p r``, ``r = expm1(s c) - s c``; ``KL = s (m + s V + sum p c r)
    / Z - log1p(E)``; the dual is ``mean + (spread / s)(rho + log1p(E))``. Both
    terms of the divergence are of order ``s^2`` so nothing cancels to the
    point of losing the leading digit. Otherwise the maximum-shifted
    log-sum-exp form is used.

    Args:
        support: The scaled problem.
        rho: Radius.
        s: Tilt strength ``spread / eta``, positive.

    Returns:
        The tilted probabilities, ``KL(q || p)`` (at least zero) and the value
        of the dual objective at ``eta = spread / s``.

    References:
        [EQ-RISK-DRO-002]. The identities are derived here.

    """
    p = support.p
    if s * support.largest <= 1.0:
        residues = [_expm1_minus_argument(s * c) for c in support.centred]
        total = s * support.mean_centred + math.fsum(
            pi * r for pi, r in zip(p, residues, strict=True)
        )
        cross = math.fsum(
            pi * c * r for pi, c, r in zip(p, support.centred, residues, strict=True)
        )
        normaliser = 1.0 + total
        q = [
            pi * (1.0 + s * c + r) / normaliser
            for pi, c, r in zip(p, support.centred, residues, strict=True)
        ]
        log_norm = math.log1p(total)
        kl = (
            s * (support.mean_centred + s * support.variance + cross) / normaliser
            - log_norm
        )
        dual = support.mean + support.spread / s * (rho + log_norm)
        return q, max(kl, 0.0), dual
    exponents = [
        lp + s * x for lp, x in zip(support.log_p, support.shifted, strict=True)
    ]
    lse = _logsumexp(exponents)
    q = [math.exp(e - lse) for e in exponents]
    kl = s * math.fsum(w * x for w, x in zip(q, support.shifted, strict=True)) - lse
    dual = support.top + support.spread / s * (rho + lse)
    return q, max(kl, 0.0), dual


@_equation("EQ-RISK-DRO-002")
@_scientific_method(
    "uncertis.kl_dual_objective", operation="engineering.risk.worst_case_expectation"
)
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
        for every positive ``eta``. For ``max |L_i - mean| / eta <= 1`` it is
        computed around the nominal mean as ``eta rho + mean + eta log1p(sum_i
        p_i expm1((L_i - mean) / eta))`` (no loss of the leading digits when
        ``eta`` is large), otherwise as ``eta rho + max L + eta log sum_i p_i
        exp((L_i - max L) / eta)``. The result carries the rounding error of
        the nominal mean, about ``1e-16`` times the largest ``|L_i|``.

    Raises:
        ValueError: If an input is invalid or ``eta`` is not positive.

    Equation:
        [EQ-RISK-DRO-002].

    References:
        [EQ-RISK-DRO-002]. The bound is the Gibbs variational inequality
        (classical, not read; derived here in the ADR).

    """
    scale = require_finite_real(eta, name="eta")
    if scale <= 0.0:
        raise ValueError("eta must be positive")
    rho = require_finite_real(radius, name="radius")
    if rho < 0.0:
        raise ValueError("radius must be non-negative")
    values, probabilities = _scenarios(losses, weights)
    pairs = [(v, p) for v, p in zip(values, probabilities, strict=True) if p > 0.0]
    mean = math.fsum(p * v for v, p in pairs)
    offsets = [(v - mean) / scale for v, _ in pairs]
    if all(abs(u) <= 1.0 for u in offsets):
        total = math.fsum(p * u for (_, p), u in zip(pairs, offsets, strict=True))
        total += math.fsum(
            p * _expm1_minus_argument(u)
            for (_, p), u in zip(pairs, offsets, strict=True)
        )
        return scale * rho + mean + scale * math.log1p(total)
    top = max(v for v, _ in pairs)
    terms = [math.log(p) + (v - top) / scale for v, p in pairs]
    return scale * rho + top + scale * _logsumexp(terms)


@_equation("EQ-RISK-DRO-002")
@_scientific_method(
    "uncertis.worst_case_expectation_kl",
    operation="engineering.risk.worst_case_expectation",
)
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
    divergence, which is strictly increasing in ``s``, started from the
    small-radius estimate ``s = sqrt(2 rho / V)`` and bracketed geometrically.
    The limits are explicit: radius zero returns the nominal law, a radius of
    at least ``-log P(L = max L)`` returns the nominal law conditioned on the
    highest loss, and a constant loss returns the nominal law.

    The returned weights are always feasible: the divergence of the final
    weights is recomputed directly (accurate for gaps far below ``1e-16``), the
    strength is reduced until it is at most the radius and, failing that, the
    nominal law is returned. The dual value is a valid upper bound; if the
    computed dual falls below the primal value by more than rounding, the
    bound ``min(max L, mean + spread sqrt(rho / 2))`` (Pinsker's inequality
    and the range; classical, not read) is returned instead, labelled in
    ``dual_source``, and ``converged`` is ``False``.

    Args:
        losses: Non-empty finite scenario losses (larger is worse); the range
            ``max L - min L`` must be finite.
        weights: Nominal probabilities (normalized internally) or ``None``.
        radius: Non-negative finite KL radius in nats.
        zero_weights: ``"refuse"`` raises when a probability is zero (or
            underflows to zero on normalization); ``"restrict"`` removes those
            scenarios, gives them probability zero in the answer and lists them
            in ``removed``.
        max_iterations: Cap on the steps of the bracket and the bisection; if
            it is reached the feasible end of the bracket is returned and
            ``converged`` is ``False``.

    Returns:
        A :class:`KLWorstCase` with the worst weights, a feasible primal value
        and a valid dual upper bound.

    Raises:
        ValueError: If an input is invalid, the policy is unknown, the loss
            range overflows, or a probability is zero under ``"refuse"``.

    Equation:
        [EQ-RISK-DRO-002].

    References:
        [EQ-RISK-DRO-002]. The dual, the tilt and the limits are derived here
        (the duality is classical, not read).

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
            "scenarios of probability zero (or underflowing to zero on "
            f"normalization) cannot carry mass in a KL ball; indices "
            f"{list(removed)}; pass zero_weights='restrict' to remove them"
        )
    keep = [i for i in range(len(all_values)) if i not in removed]
    values = [all_values[i] for i in keep]
    probabilities = [all_probabilities[i] for i in keep]
    total = math.fsum(probabilities)
    probabilities = [p / total for p in probabilities]
    nominal = math.fsum(p * v for p, v in zip(probabilities, values, strict=True))

    def expand(support_weights: list[float]) -> tuple[float, ...]:
        """Return support weights on the full scenario list.

        Args:
            support_weights: Weights of the retained scenarios.

        Returns:
            Weights of every input scenario, zero on removed ones.

        References:
            [EQ-RISK-DRO-002]. No equation is evaluated.

        """
        full = [0.0] * len(all_values)
        for position, index in enumerate(keep):
            full[index] = support_weights[position]
        return tuple(full)

    top = max(values)
    low = min(values)
    spread = top - low
    if not math.isfinite(spread):
        raise ValueError("the loss range max L - min L overflows; rescale the losses")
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
        dual_source: str = "dual",
    ) -> KLWorstCase:
        """Assemble the result from feasible weights.

        Args:
            q: Feasible weights on the retained scenarios.
            regime: Name of the regime.
            eta: Dual variable to report.
            dual: Dual upper bound.
            converged: Whether the certificate was established.
            iterations: Bisection steps used.
            dual_source: Origin of the bound.

        Returns:
            The result record.

        References:
            [EQ-RISK-DRO-002]. No equation is evaluated.

        """
        value = math.fsum(w * v for w, v in zip(q, values, strict=True))
        return KLWorstCase(
            value=value,
            weights=expand(q),
            nominal_value=nominal,
            radius=rho,
            kl=_kl_direct(q, probabilities),
            eta=eta,
            dual_value=dual,
            dual_gap=dual - value,
            regime=regime,
            max_loss_radius=max_loss_radius,
            converged=converged,
            iterations=iterations,
            removed=removed,
            dual_source=dual_source,
        )

    if spread == 0.0:
        return done(
            list(probabilities), "constant_loss", None, nominal, True, 0, "exact"
        )
    if rho == 0.0:
        return done(list(probabilities), "nominal", math.inf, nominal, True, 0, "exact")
    if rho >= max_loss_radius:
        limit = [
            probabilities[i] / top_mass if i in top_group else 0.0
            for i in range(len(values))
        ]
        return done(limit, "max_loss_limit", 0.0, top, True, 0, "exact")

    centred = [(v - nominal) / spread for v in values]
    correction = math.fsum(p * c for p, c in zip(probabilities, centred, strict=True))
    centred = [c - correction for c in centred]
    support = _Support(
        p=probabilities,
        log_p=[math.log(p) for p in probabilities],
        centred=centred,
        shifted=[(v - top) / spread for v in values],
        mean=nominal,
        top=top,
        spread=spread,
        variance=math.fsum(
            p * c * c for p, c in zip(probabilities, centred, strict=True)
        ),
        mean_centred=math.fsum(
            p * c for p, c in zip(probabilities, centred, strict=True)
        ),
        largest=max(abs(c) for c in centred),
    )

    def residual(s: float) -> float:
        """Return ``KL(q_s || p) - rho``, increasing in ``s``.

        Args:
            s: Tilt strength.

        Returns:
            The signed distance of the divergence to the radius.

        References:
            [EQ-RISK-DRO-002].

        """
        return _state(support, rho, s)[1] - rho

    guess = math.sqrt(2.0 * rho / support.variance)
    lower = 0.0
    upper = math.inf
    steps = 0
    if residual(guess) <= 0.0:
        lower = guess
    else:
        upper = guess
    while steps < max_iterations and (lower == 0.0 or upper == math.inf):
        steps += 1
        if upper == math.inf:
            trial = 2.0 * lower
            if trial > 1e15:
                break
            if residual(trial) >= 0.0:
                upper = trial
            else:
                lower = trial
        else:
            trial = 0.5 * upper
            if trial < 1e-300:
                break
            if residual(trial) <= 0.0:
                lower = trial
            else:
                upper = trial
    bracketed = upper < math.inf
    while bracketed and steps < max_iterations:
        if upper - lower <= 4.0 * math.ulp(upper):
            break
        middle = 0.5 * (lower + upper)
        if residual(middle) <= 0.0:
            lower = middle
        else:
            upper = middle
        steps += 1
    closed = bracketed and lower > 0.0 and upper - lower <= 4.0 * math.ulp(upper)

    strength = lower
    q = list(probabilities)
    divergence = 0.0
    for _ in range(8):
        if strength <= 0.0:
            q, divergence = list(probabilities), 0.0
            break
        q = _state(support, rho, strength)[0]
        divergence = _kl_direct(q, probabilities)
        if divergence <= rho:
            break
        strength *= math.sqrt(rho / divergence) * (1.0 - 1e-13)
    else:
        strength = 0.0
        q, divergence = list(probabilities), 0.0

    value = math.fsum(w * v for w, v in zip(q, values, strict=True))
    bound = min(top, nominal + spread * math.sqrt(rho / 2.0))
    candidates = [
        _state(support, rho, s)[2] for s in (lower, upper) if 0.0 < s < math.inf
    ]
    dual = min(candidates) if candidates else bound
    source = "dual" if candidates else "pinsker_range"
    if bound < dual:
        dual, source = bound, "pinsker_range"
    certified = closed
    if dual < value:
        if value - dual <= 64.0 * 2.220446049250313e-16 * (abs(value) + spread):
            dual = value
        else:
            dual, source, certified = max(bound, value), "pinsker_range", False
    return done(
        q,
        "interior",
        spread / strength if strength > 0.0 else math.inf,
        dual,
        certified,
        steps,
        source,
    )


@dataclass(frozen=True, slots=True)
class SimplexProjection:
    """Euclidean projection of a vector onto a scaled probability simplex.

    Attributes:
        point: The projection ``w`` (floats, rounded from ``point_exact``).
        point_exact: The projection as exact fractions: the exact projection
            of the exact rationals that the float inputs denote.
        threshold: The multiplier ``theta`` of ``sum w = radius``: ``w_i =
            max(v_i - theta, 0)`` (a float rounding of ``threshold_exact``).
        threshold_exact: ``theta`` as an exact fraction. For ``radius > 0`` it
            is the unique root of ``sum_i max(v_i - theta, 0) = radius``; for
            ``radius = 0`` it is ``max_i v_i`` (any larger number also works).
        radius: The sum the point must have (``1`` for the probability simplex).
        support_size: Number of entries of ``point_exact`` that are positive.
        kkt_violation: Largest violation, in exact arithmetic, of the
            optimality conditions of ``min (1/2) |w - v|^2`` over the simplex
            (feasibility, sign of the multipliers ``mu_i = w_i - v_i + theta``
            and complementarity ``mu_i w_i = 0``), as a float; zero when the
            conditions hold exactly.
        method: ``"sort_threshold"``.

    References:
        [EQ-RISK-DRO-004].

    """

    point: tuple[float, ...]
    point_exact: tuple[Fraction, ...]
    threshold: float
    threshold_exact: Fraction
    radius: float
    support_size: int
    kkt_violation: float
    method: str

    @property
    @_equation("EQ-RISK-DRO-004")
    def optimal(self) -> bool:
        """Return ``True`` when the optimality conditions hold exactly.

        Returns:
            Whether ``kkt_violation`` is zero.

        References:
            [EQ-RISK-DRO-004]. No equation is evaluated.

        """
        return self.kkt_violation == 0.0


@_equation("EQ-RISK-DRO-004")
def _simplex_kkt_violation(
    values: list[Fraction], point: list[Fraction], theta: Fraction, radius: Fraction
) -> Fraction:
    """Return the largest exact violation of the simplex-projection conditions.

    Args:
        values: The vector ``v`` being projected.
        point: The candidate projection ``w``.
        theta: The candidate multiplier.
        radius: The required sum.

    Returns:
        The largest of ``|sum w - radius|``, ``max(-w_i, 0)``,
        ``max(-mu_i, 0)`` and ``|mu_i w_i|`` with ``mu_i = w_i - v_i + theta``.

    References:
        [EQ-RISK-DRO-004]. Evaluates the optimality conditions of the
        projection, derived here.

    """
    worst = abs(sum(point, Fraction(0)) - radius)
    for v, w in zip(values, point, strict=True):
        mu = w - v + theta
        worst = max(worst, -w, -mu, abs(mu * w))
    return worst


@_equation("EQ-RISK-DRO-004")
@_scientific_method(
    "uncertis.project_onto_simplex", operation="engineering.risk.simplex_projection"
)
def project_onto_simplex(
    values: Iterable[float | Fraction], radius: float | Fraction = 1.0
) -> SimplexProjection:
    """Project a vector onto ``{w >= 0, sum w = radius}`` in the Euclidean norm.

    The point ``w`` closest to ``v`` solves ``min (1/2) |w - v|^2`` subject to
    ``w >= 0`` and ``sum w = radius`` (the probability simplex for ``radius =
    1``; the factor ``1/2`` does not change the minimizer and makes ``theta``
    the multiplier of the sum constraint). The problem is strictly convex, so
    the projection is unique, and its optimality conditions are ``w_i =
    max(v_i - theta, 0)`` (EQ-RISK-DRO-004). With ``u_1 >= ... >= u_n`` the
    sorted entries and ``S_k = u_1 + ... + u_k``, the support is the largest
    ``k`` with ``u_k > (S_k - radius) / k`` and ``theta = (S_k - radius) / k``.
    All arithmetic is exact (the float inputs are the rationals they denote),
    so the returned point is the exact projection and satisfies the optimality
    conditions with zero violation.

    Args:
        values: Finite real entries of ``v`` (floats, ints or ``Fraction``);
            at least one.
        radius: Finite sum ``z >= 0`` of the point (``z = 0`` gives the zero
            vector).

    Returns:
        A :class:`SimplexProjection`.

    Raises:
        TypeError: If an entry is not a real number.
        ValueError: If the vector is empty, an entry is not finite or
            ``radius`` is negative.

    Equation:
        [EQ-RISK-DRO-004].

    References:
        [EQ-RISK-DRO-004]. The threshold rule is derived here from the
        optimality conditions; sorting-based algorithms of this kind are
        published (Held, Wolfe and Crowder 1974; Duchi et al. 2008; Condat
        2016), classical, not read.

    """
    v = [_exact(x, name="values") for x in values]
    if not v:
        raise ValueError("values must not be empty")
    z = _exact(radius, name="radius")
    if z < 0:
        raise ValueError("radius must be non-negative")
    if z == 0:
        theta = max(v)
        point = [Fraction(0)] * len(v)
    else:
        running = Fraction(0)
        theta = Fraction(0)
        for k, u in enumerate(sorted(v, reverse=True), start=1):
            running += u
            candidate = (running - z) / k
            if u > candidate:
                theta = candidate
        point = [max(x - theta, Fraction(0)) for x in v]
    violation = _simplex_kkt_violation(v, point, theta, z)
    return SimplexProjection(
        point=tuple(float(w) for w in point),
        point_exact=tuple(point),
        threshold=float(theta),
        threshold_exact=theta,
        radius=float(z),
        support_size=sum(1 for w in point if w > 0),
        kkt_violation=float(violation),
        method="sort_threshold",
    )


__all__ = [
    "TV_CONVENTIONS",
    "ZERO_WEIGHT_POLICIES",
    "KLWorstCase",
    "SimplexProjection",
    "TotalVariationWorstCase",
    "kl_dual_objective",
    "project_onto_simplex",
    "worst_case_expectation_kl",
    "worst_case_expectation_tv",
]
