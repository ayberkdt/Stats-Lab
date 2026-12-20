"""Optimization forms of the conditional value-at-risk and mean-variance risk.

For a finite set of scenarios with probabilities ``p_i`` and losses ``L_i`` the
Rockafellar-Uryasev function is
``F(eta) = eta + sum_i p_i (L_i - eta)^+ / (1 - alpha)``; its minimum over
``eta`` is the conditional value-at-risk and a minimizer is the value-at-risk.
This module exposes that representation so that a loss that depends on a
design can be minimized through ``(x, eta)`` jointly, and it reports what the
optimizer needs: the minimizer interval of ``eta`` (not a single point when the
level falls on a plateau of the distribution function), a subgradient of the
risk with respect to every scenario loss that splits an atom at the quantile
by fractional mass, and the derivative interval of ``F`` at ``eta``.

The definition of the conditional value-at-risk stays in
:func:`uncertis.engineering.risk.conditional_value_at_risk`; every value returned here
is checked against it (the field ``representation_gap``) and never replaces it.

Conventions:

* Losses are oriented so that larger is worse; weights are normalized to
  probabilities.
* The softplus form ``eta + tau sum_i p_i softplus((L_i - eta) / tau) / (1 -
  alpha)`` is an approximation. It lies above ``F`` and at most ``tau log 2 /
  (1 - alpha)`` above it, so the minimum of the smooth form exceeds the
  conditional value-at-risk by an amount in ``[0, tau log 2 / (1 - alpha)]``.
* The mean-variance objective ``E[L] + lambda Var[L]`` uses the variance of the
  scenario law (``sum_i p_i (L_i - mean)^2``, divisor ``n`` for equal
  weights) or, for an equally weighted
  independent sample, the unbiased sample variance (divisor ``n - 1``); the two
  are selected explicitly because they give different gradients.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import coerce_finite_sample, require_finite_real
from uncertis.engineering.risk.measures.loss_measures import (
    _require_level,
    conditional_value_at_risk,
    value_at_risk,
)

_CUMULATIVE_TOLERANCE = 1e-10
_FILL_TOLERANCE_PER_SCENARIO = 1e-15
VARIANCE_CONVENTIONS = ("scenario", "sample")


@dataclass(frozen=True, slots=True)
class CVaRRepresentation:
    """Rockafellar-Uryasev representation of a discrete conditional value-at-risk.

    Args:
        alpha: Level in ``(0, 1)``.
        value: Conditional value-at-risk from
            :func:`uncertis.engineering.risk.conditional_value_at_risk` (the only
            definition).
        eta: The lower ``alpha`` quantile (a minimizer of the function).
        eta_interval: The ``(lower, upper)`` ends of the set of minimizers;
            the ends differ when the distribution function equals ``alpha`` on a
            plateau, where "equals" is within the cumulative tolerance ``1e-10`` of
            :mod:`uncertis.engineering.risk.measures.loss_measures` (a mass of at most
            ``1e-10`` past ``alpha`` still counts as a plateau).
        objective_at_eta: The function value ``F(eta)``.
        representation_gap: ``|F(eta) - value|``; rounding only.
        tail_mean: ``sum_i t_i L_i / (1 - alpha)`` for the tail masses below;
            an independent route to the same number.
        tail_weights: Tail mass ``t_i`` of every scenario (input order),
            ``0 <= t_i <= p_i`` and ``sum_i t_i = 1 - alpha``; the atom at the
            quantile is split by the fraction that completes ``1 - alpha``.
        loss_subgradient: ``t_i / (1 - alpha)``, a subgradient of the risk
            with respect to the loss vector; it is the gradient unless
            ``quantile_tie`` and one of many subgradients otherwise.
        derivative_interval: ``(left, right)`` derivatives of ``F`` at
            ``eta``; zero lies in the closed interval at a minimizer.
        quantile_tie: ``True`` when several scenarios share the loss at the
            boundary of the tail and the tail takes only part of their mass
            (parts below the fill tolerance ``1e-15 n`` count as zero or
            full);
            which of them carries the fractional mass is then arbitrary and
            ``loss_subgradient`` is one of many subgradients.

    References:
        [EQ-RISK-CVAROPT-001], [EQ-RISK-CVAR-001].

    """

    alpha: float
    value: float
    eta: float
    eta_interval: tuple[float, float]
    objective_at_eta: float
    representation_gap: float
    tail_mean: float
    tail_weights: tuple[float, ...]
    loss_subgradient: tuple[float, ...]
    derivative_interval: tuple[float, float]
    quantile_tie: bool


@dataclass(frozen=True, slots=True)
class SmoothedCVaR:
    """Softplus-smoothed conditional value-at-risk (approximate).

    Args:
        alpha: Level in ``(0, 1)``.
        tau: Smoothing scale, positive, in loss units.
        eta: Minimizer of the smooth function.
        value: Minimum of the smooth function; an approximation of the
            conditional value-at-risk, never below it.
        exact_value: Conditional value-at-risk of
            :func:`uncertis.engineering.risk.conditional_value_at_risk`.
        bias: ``value - exact_value``; it is at least zero (up to rounding)
            for every ``eta``, and at most ``bias_bound`` only when
            ``converged`` is ``True``.
        bias_bound: ``tau log 2 / (1 - alpha)``.
        loss_gradient: ``p_i sigmoid((L_i - eta) / tau) / (1 - alpha)``, the
            gradient of the smooth risk with respect to the losses (envelope
            theorem); it is smooth in the losses, unlike the subgradient of
            the exact risk.
        iterations: Bisection steps used for ``eta``.
        converged: ``True`` when the bracket of ``eta`` closed to a few units
            in the last place; ``False`` when ``max_iterations`` stopped the
            bisection first, in which case the upper bias bound is not claimed.

    References:
        [EQ-RISK-CVAROPT-002].

    """

    alpha: float
    tau: float
    eta: float
    value: float
    exact_value: float
    bias: float
    bias_bound: float
    loss_gradient: tuple[float, ...]
    iterations: int
    converged: bool


@dataclass(frozen=True, slots=True)
class MeanVarianceObjective:
    """Mean-variance objective ``E[L] + lambda Var[L]`` and its loss gradient.

    Args:
        risk_aversion: Non-negative ``lambda``.
        convention: ``"scenario"`` (variance of the scenario law) or
            ``"sample"`` (unbiased variance of an equally weighted sample).
        mean: ``E[L]``.
        variance: The variance in the stated convention.
        value: ``mean + risk_aversion * variance``.
        loss_gradient: Derivative of ``value`` with respect to every loss
            ``L_i``; contract it with the scenario gradients through
            :func:`combine_scenario_gradients`.

    References:
        [EQ-RISK-CVAROPT-003].

    """

    risk_aversion: float
    convention: str
    mean: float
    variance: float
    value: float
    loss_gradient: tuple[float, ...]


@_equation("EQ-RISK-CVAROPT-001")
def _scenarios(
    losses: Iterable[float], weights: Iterable[float] | None
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Validate scenario losses and normalize the weights, in input order.

    Args:
        losses: Non-empty finite losses.
        weights: Optional non-negative finite weights with a positive sum.

    Returns:
        The losses and the probabilities, both in the order given.

    Raises:
        ValueError: If the lengths differ, a weight is negative, or the
            weights sum to zero.

    References:
        [EQ-RISK-CVAROPT-001]. No equation is evaluated.

    """
    values = coerce_finite_sample(losses, name="losses")
    size = len(values)
    if weights is None:
        return values, (1.0 / size,) * size
    raw = coerce_finite_sample(weights, name="weights")
    if len(raw) != size:
        raise ValueError("weights must have the same length as losses")
    if any(weight < 0.0 for weight in raw):
        raise ValueError("weights must be non-negative")
    total = math.fsum(raw)
    if total <= 0.0:
        raise ValueError("weights must have a positive sum")
    return values, tuple(weight / total for weight in raw)


@_equation("EQ-RISK-CVAROPT-001")
@_source("REF-ROCKAFELLAR-URYASEV-2000", where=None, relation="background")
@_source("REF-ROCKAFELLAR-URYASEV-2002", where=None, relation="background")
@_scientific_method(
    "uncertis.cvar_ru_objective", operation="engineering.risk.cvar_minimization"
)
def cvar_ru_objective(
    eta: float,
    losses: Iterable[float],
    alpha: float,
    *,
    weights: Iterable[float] | None = None,
) -> float:
    """Return ``F(eta) = eta + E[(L - eta)^+] / (1 - alpha)``.

    Args:
        eta: Finite auxiliary variable.
        losses: Non-empty finite scenario losses.
        alpha: Level strictly inside ``(0, 1)``.
        weights: Optional non-negative weights (normalized internally).

    Returns:
        The Rockafellar-Uryasev function, convex and piecewise linear in
        ``eta`` with minimum equal to the conditional value-at-risk.

    Raises:
        ValueError: If the inputs are invalid.

    Equation:
        [EQ-RISK-CVAROPT-001].

    References:
        [REF-ROCKAFELLAR-URYASEV-2000], [REF-ROCKAFELLAR-URYASEV-2002].

    """
    level = _require_level(alpha)
    center = require_finite_real(eta, name="eta")
    values, probabilities = _scenarios(losses, weights)
    excess = math.fsum(
        p * (v - center)
        for v, p in zip(values, probabilities, strict=True)
        if v > center
    )
    return center + excess / (1.0 - level)


@_equation("EQ-RISK-CVAROPT-001")
@_source("REF-ROCKAFELLAR-URYASEV-2002", where=None, relation="background")
@_scientific_method(
    "uncertis.cvar_ru_derivative_interval",
    operation="engineering.risk.cvar_minimization",
)
def cvar_ru_derivative_interval(
    eta: float,
    losses: Iterable[float],
    alpha: float,
    *,
    weights: Iterable[float] | None = None,
) -> tuple[float, float]:
    """Return the left and right derivatives of ``F`` at ``eta``.

    Args:
        eta: Finite auxiliary variable.
        losses: Non-empty finite scenario losses.
        alpha: Level strictly inside ``(0, 1)``.
        weights: Optional non-negative weights.

    Returns:
        ``(1 - P(L >= eta) / (1 - alpha), 1 - P(L > eta) / (1 - alpha))``.
        The subdifferential of ``F`` at ``eta`` is the closed interval between
        them, and ``eta`` minimizes ``F`` exactly when it contains zero.

    Raises:
        ValueError: If the inputs are invalid.

    Equation:
        [EQ-RISK-CVAROPT-001].

    References:
        [REF-ROCKAFELLAR-URYASEV-2002].

    """
    level = _require_level(alpha)
    center = require_finite_real(eta, name="eta")
    values, probabilities = _scenarios(losses, weights)
    above = math.fsum(
        p for v, p in zip(values, probabilities, strict=True) if v > center
    )
    at_or_above = math.fsum(
        p for v, p in zip(values, probabilities, strict=True) if v >= center
    )
    return 1.0 - at_or_above / (1.0 - level), 1.0 - above / (1.0 - level)


@_equation("EQ-RISK-CVAROPT-001")
def _upper_quantile(
    values: Sequence[float], probabilities: Sequence[float], level: float
) -> float:
    """Return the upper end of the set of minimizers of ``F``.

    Args:
        values: Scenario losses in input order.
        probabilities: Normalized probabilities aligned with ``values``.
        level: Level in ``(0, 1)``.

    Returns:
        The smallest loss whose cumulative probability exceeds ``level`` by more than
        ``1e-10`` (the tolerance of the lower quantile of
        :mod:`uncertis.engineering.risk.measures.loss_measures`); the largest loss if
        none does.

    References:
        [EQ-RISK-CVAROPT-001]. The set of minimizers is derived here.

    """
    order = sorted(range(len(values)), key=values.__getitem__)
    cumulative = 0.0
    position = 0
    while position < len(order):
        loss = values[order[position]]
        while position < len(order) and values[order[position]] == loss:
            cumulative += probabilities[order[position]]
            position += 1
        if cumulative > level + _CUMULATIVE_TOLERANCE:
            return loss
    return values[order[-1]]


@_equation("EQ-RISK-CVAROPT-001")
@_source("REF-ROCKAFELLAR-URYASEV-2000", where=None, relation="background")
@_source("REF-ROCKAFELLAR-URYASEV-2002", where=None, relation="background")
@_scientific_method(
    "uncertis.cvar_representation", operation="uq.risk.conditional_value_at_risk"
)
def cvar_representation(
    losses: Iterable[float],
    alpha: float,
    *,
    weights: Iterable[float] | None = None,
) -> CVaRRepresentation:
    """Return the Rockafellar-Uryasev representation of a discrete CVaR.

    The tail masses fill ``1 - alpha`` from the largest loss downward; the atom
    that straddles the quantile contributes only the fraction needed, so ties
    are neither dropped nor counted twice. Equal losses are filled in input
    order, which does not change the value, only which of the tied scenarios
    carries the fractional mass in the subgradient.

    Args:
        losses: Non-empty finite scenario losses (larger is worse).
        alpha: Level strictly inside ``(0, 1)``.
        weights: Optional non-negative weights (normalized internally).

    Returns:
        A :class:`CVaRRepresentation` whose ``value`` is
        :func:`uncertis.engineering.risk.conditional_value_at_risk` of the same inputs.

    Raises:
        ValueError: If ``alpha`` or the scenarios are invalid.

    Equation:
        [EQ-RISK-CVAROPT-001].

    References:
        [REF-ROCKAFELLAR-URYASEV-2000], [REF-ROCKAFELLAR-URYASEV-2002].

    """
    level = _require_level(alpha)
    values, probabilities = _scenarios(losses, weights)
    value = conditional_value_at_risk(values, level, weights=probabilities)
    eta = value_at_risk(values, level, weights=probabilities)
    upper = max(eta, _upper_quantile(values, probabilities, level))
    objective = cvar_ru_objective(eta, values, level, weights=probabilities)
    tail_mass = 1.0 - level
    remaining = tail_mass
    fill_tolerance = _FILL_TOLERANCE_PER_SCENARIO * len(values)
    tail = [0.0] * len(values)
    for index in sorted(range(len(values)), key=lambda i: -values[i]):
        take = min(probabilities[index], remaining)
        tail[index] = take
        remaining -= take
        if remaining <= fill_tolerance:
            break
    tail_mean = math.fsum(t * v for t, v in zip(tail, values, strict=True)) / tail_mass
    boundary = max(
        (index for index, t in enumerate(tail) if t > fill_tolerance),
        key=lambda index: (-values[index], index),
    )
    group = [index for index, v in enumerate(values) if v == values[boundary]]
    split = len(group) > 1 and any(
        tail[index] < probabilities[index] - fill_tolerance for index in group
    )
    return CVaRRepresentation(
        alpha=level,
        value=value,
        eta=eta,
        eta_interval=(eta, upper),
        objective_at_eta=objective,
        representation_gap=abs(objective - value),
        tail_mean=tail_mean,
        tail_weights=tuple(tail),
        loss_subgradient=tuple(t / tail_mass for t in tail),
        derivative_interval=cvar_ru_derivative_interval(
            eta, values, level, weights=probabilities
        ),
        quantile_tie=split,
    )


@_equation("EQ-RISK-CVAROPT-002")
def _softplus(argument: float) -> float:
    """Return ``log(1 + exp(argument))`` without overflow.

    Args:
        argument: Finite real number.

    Returns:
        The softplus, computed as ``max(u, 0) + log1p(exp(-|u|))``.

    References:
        [EQ-RISK-CVAROPT-002]. The identity is elementary.

    """
    return max(argument, 0.0) + math.log1p(math.exp(-abs(argument)))


@_equation("EQ-RISK-CVAROPT-002")
def _sigmoid(argument: float) -> float:
    """Return the logistic function ``1 / (1 + exp(-argument))`` stably.

    Args:
        argument: Finite real number.

    Returns:
        The logistic function; the derivative of the softplus.

    References:
        [EQ-RISK-CVAROPT-002]. The identity is elementary.

    """
    if argument >= 0.0:
        return 1.0 / (1.0 + math.exp(-argument))
    shrink = math.exp(argument)
    return shrink / (1.0 + shrink)


@_equation("EQ-RISK-CVAROPT-002")
@_source("REF-ROCKAFELLAR-URYASEV-2002", where=None, relation="background")
@_scientific_method(
    "uncertis.smoothed_cvar_objective", operation="engineering.risk.cvar_minimization"
)
def smoothed_cvar_objective(
    eta: float,
    losses: Iterable[float],
    alpha: float,
    tau: float,
    *,
    weights: Iterable[float] | None = None,
) -> float:
    """Return the softplus form of the Rockafellar-Uryasev function.

    Args:
        eta: Finite auxiliary variable.
        losses: Non-empty finite scenario losses.
        alpha: Level strictly inside ``(0, 1)``.
        tau: Positive smoothing scale in loss units.
        weights: Optional non-negative weights.

    Returns:
        ``eta + tau E[softplus((L - eta) / tau)] / (1 - alpha)``, a smooth,
        strictly convex approximation of :func:`cvar_ru_objective` that lies
        in ``[F, F + tau log 2 / (1 - alpha)]``.

    Raises:
        ValueError: If the inputs are invalid or ``tau`` is not positive.

    Equation:
        [EQ-RISK-CVAROPT-002].

    References:
        [REF-ROCKAFELLAR-URYASEV-2002]. The smoothing and its bound are derived
        here.

    """
    level = _require_level(alpha)
    center = require_finite_real(eta, name="eta")
    scale = _require_tau(tau)
    values, probabilities = _scenarios(losses, weights)
    smooth = math.fsum(
        p * scale * _softplus((v - center) / scale)
        for v, p in zip(values, probabilities, strict=True)
    )
    return center + smooth / (1.0 - level)


@_equation("EQ-RISK-CVAROPT-002")
def _require_tau(tau: object) -> float:
    """Validate the smoothing scale.

    Args:
        tau: Candidate scale.

    Returns:
        The scale as a positive float.

    Raises:
        ValueError: If ``tau`` is not positive.

    References:
        [EQ-RISK-CVAROPT-002]. No equation is evaluated.

    """
    scale = require_finite_real(tau, name="tau")
    if scale <= 0.0:
        raise ValueError("tau must be positive")
    return scale


@_equation("EQ-RISK-CVAROPT-002")
@_source("REF-ROCKAFELLAR-URYASEV-2002", where=None, relation="background")
@_scientific_method(
    "uncertis.smoothed_cvar", operation="uq.risk.conditional_value_at_risk"
)
def smoothed_cvar(
    losses: Iterable[float],
    alpha: float,
    tau: float,
    *,
    weights: Iterable[float] | None = None,
    max_iterations: int = 200,
) -> SmoothedCVaR:
    """Minimize the softplus form over ``eta`` and report its bias bound.

    The derivative ``1 - E[sigmoid((L - eta) / tau)] / (1 - alpha)`` is strictly
    increasing in ``eta``, negative far to the left and equal to one far to the
    right, so the minimizer is the root found here by bisection.

    Args:
        losses: Non-empty finite scenario losses.
        alpha: Level strictly inside ``(0, 1)``.
        tau: Positive smoothing scale in loss units.
        weights: Optional non-negative weights.
        max_iterations: Bisection steps (default 200).

    Returns:
        A :class:`SmoothedCVaR`; its ``value`` is an approximation of the
        conditional value-at-risk, never below it, and within the stated bias
        bound of it when ``converged`` is ``True``.

    Raises:
        ValueError: If the inputs are invalid, ``1 - alpha`` rounds to one
            (``alpha`` below about ``1.1e-16``, where the smooth function has
            no finite minimizer in floating point), or the minimizer cannot be
            bracketed.

    Equation:
        [EQ-RISK-CVAROPT-002].

    References:
        [REF-ROCKAFELLAR-URYASEV-2002]. The smoothing and its bound are derived
        here.

    """
    level = _require_level(alpha)
    scale = _require_tau(tau)
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
        raise TypeError("max_iterations must be an integer")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least one")
    values, probabilities = _scenarios(losses, weights)
    tail_mass = 1.0 - level
    if tail_mass >= 1.0:
        raise ValueError(
            "alpha is too small: 1 - alpha rounds to one, so the smooth "
            "function has no finite minimizer in floating point"
        )

    def slope(center: float) -> float:
        """Return the derivative of the smooth function at ``center``.

        Args:
            center: Value of ``eta``.

        Returns:
            ``1 - sum_i p_i sigmoid((L_i - center) / tau) / (1 - alpha)``.

        References:
            [EQ-RISK-CVAROPT-002].

        """
        return (
            1.0
            - math.fsum(
                p * _sigmoid((v - center) / scale)
                for v, p in zip(values, probabilities, strict=True)
            )
            / tail_mass
        )

    low = min(values) - scale
    high = max(values) + scale
    reach = scale
    while slope(low) >= 0.0:
        reach *= 2.0
        low = min(values) - reach
        if reach > 1e300:
            raise ValueError("the minimizer of the smooth function cannot be bracketed")
    reach = scale
    while slope(high) <= 0.0:
        reach *= 2.0
        high = max(values) + reach
        if reach > 1e300:
            raise ValueError("the minimizer of the smooth function cannot be bracketed")
    steps = 0
    while steps < max_iterations and high - low > 4.0 * math.ulp(
        max(abs(low), abs(high))
    ):
        middle = 0.5 * (low + high)
        if slope(middle) < 0.0:
            low = middle
        else:
            high = middle
        steps += 1
    converged = high - low <= 4.0 * math.ulp(max(abs(low), abs(high)))
    eta = 0.5 * (low + high)
    exact = conditional_value_at_risk(values, level, weights=probabilities)
    value = smoothed_cvar_objective(eta, values, level, scale, weights=probabilities)
    return SmoothedCVaR(
        alpha=level,
        tau=scale,
        eta=eta,
        value=value,
        exact_value=exact,
        bias=value - exact,
        bias_bound=scale * math.log(2.0) / tail_mass,
        loss_gradient=tuple(
            p * _sigmoid((v - eta) / scale) / tail_mass
            for v, p in zip(values, probabilities, strict=True)
        ),
        iterations=steps,
        converged=converged,
    )


@_equation("EQ-RISK-CVAROPT-003")
@_scientific_method(
    "uncertis.mean_variance_objective",
    operation="engineering.risk.mean_variance_minimization",
)
def mean_variance_objective(
    losses: Iterable[float],
    risk_aversion: float,
    *,
    weights: Iterable[float] | None = None,
    variance: str = "scenario",
) -> MeanVarianceObjective:
    """Return ``E[L] + lambda Var[L]`` and its gradient with respect to the losses.

    Args:
        losses: Non-empty finite scenario losses.
        risk_aversion: Non-negative finite ``lambda``.
        weights: Optional non-negative weights (normalized internally).
        variance: ``"scenario"`` for the variance of the scenario law
            ``sum_i p_i (L_i - mean)^2``, or ``"sample"`` for the unbiased
            variance ``sum_i (L_i - mean)^2 / (n - 1)`` of an equally weighted
            independent sample (``weights`` must then be omitted or equal and
            ``n >= 2``).

    Returns:
        A :class:`MeanVarianceObjective`. The loss gradient is
        ``p_i (1 + 2 lambda (L_i - mean))`` for the scenario law (the
        dependence of the mean cancels because ``sum_i p_i (L_i - mean) = 0``)
        and ``1/n + 2 lambda (L_i - mean) / (n - 1)`` for the sample variance.
        Contract it with the scenario gradients to obtain the gradient with
        respect to a design, ``2 E[(L - E L) grad L]`` in the variance part.

    Raises:
        ValueError: If an input is invalid or the convention is unknown or
            incompatible with the weights.

    Equation:
        [EQ-RISK-CVAROPT-003].

    References:
        [EQ-RISK-CVAROPT-003]. The gradient is derived here.

    """
    penalty = require_finite_real(risk_aversion, name="risk_aversion")
    if penalty < 0.0:
        raise ValueError("risk_aversion must be non-negative")
    if variance not in VARIANCE_CONVENTIONS:
        raise ValueError(f"variance must be one of {VARIANCE_CONVENTIONS}")
    values, probabilities = _scenarios(losses, weights)
    size = len(values)
    mean = math.fsum(p * v for v, p in zip(values, probabilities, strict=True))
    deviations = [v - mean for v in values]
    if variance == "scenario":
        spread = math.fsum(
            p * d * d for d, p in zip(deviations, probabilities, strict=True)
        )
        gradient = tuple(
            p * (1.0 + 2.0 * penalty * d)
            for d, p in zip(deviations, probabilities, strict=True)
        )
    else:
        if size < 2:
            raise ValueError("the sample variance needs at least two scenarios")
        if max(probabilities) - min(probabilities) > 1e-12:
            raise ValueError("the sample variance needs equal weights")
        spread = math.fsum(d * d for d in deviations) / (size - 1)
        gradient = tuple(
            1.0 / size + 2.0 * penalty * d / (size - 1) for d in deviations
        )
    return MeanVarianceObjective(
        risk_aversion=penalty,
        convention=variance,
        mean=mean,
        variance=spread,
        value=mean + penalty * spread,
        loss_gradient=gradient,
    )


@_equation("EQ-RISK-CVAROPT-003")
@_scientific_method(
    "uncertis.combine_scenario_gradients",
    operation="engineering.risk.risk_objective_gradient",
)
def combine_scenario_gradients(
    coefficients: Sequence[float], gradients: Sequence[Sequence[float]]
) -> tuple[float, ...]:
    """Return ``sum_i c_i grad L_i`` for scenario gradients.

    Args:
        coefficients: One coefficient per scenario, for example the
            ``loss_subgradient`` of a :class:`CVaRRepresentation` or the
            ``loss_gradient`` of a :class:`MeanVarianceObjective`.
        gradients: One gradient of the scenario loss with respect to the
            design variables per scenario, all of the same length.

    Returns:
        The chain-rule contraction, one entry per design variable, summed with
        :func:`math.fsum`.

    Raises:
        ValueError: If the numbers of coefficients and gradients differ, the
            gradients are ragged, or an entry is not finite.

    Equation:
        [EQ-RISK-CVAROPT-003].

    References:
        [EQ-RISK-CVAROPT-003]. This is the chain rule.

    """
    coeffs = coerce_finite_sample(coefficients, name="coefficients")
    if len(gradients) != len(coeffs):
        raise ValueError("one gradient per coefficient is required")
    rows = [coerce_finite_sample(row, name="gradients") for row in gradients]
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("all scenario gradients must have the same length")
    return tuple(
        math.fsum(c * row[k] for c, row in zip(coeffs, rows, strict=True))
        for k in range(width)
    )


__all__ = [
    "VARIANCE_CONVENTIONS",
    "CVaRRepresentation",
    "MeanVarianceObjective",
    "SmoothedCVaR",
    "combine_scenario_gradients",
    "cvar_representation",
    "cvar_ru_derivative_interval",
    "cvar_ru_objective",
    "mean_variance_objective",
    "smoothed_cvar",
    "smoothed_cvar_objective",
]
