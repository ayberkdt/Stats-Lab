"""Two-phase importance sampling with a cheap model and a sampled expensive one.

Experimental (added in 0.28).

Every importance draw ``z ~ q`` is run through a cheap model ``L``. The
expensive model ``H`` is run only on a random subset: each draw is selected
independently with a known probability ``s(z)`` (the indicator ``B``). The
per-draw term is ``w (L + B (H - L) / s)`` with ``w = p / q``. Dividing the
correction by ``s`` makes the term unbiased for ``E_p[H]`` whenever ``s`` is
positive wherever ``H - L`` is not zero; the derivation is in ADR-0346.

Main entry points:
    ``estimate_two_phase_importance``: the estimator, with the standard
        error from independent draws and the number of expensive calls.
    ``two_phase_contribution``: the per-draw term, for hand enumeration.
    ``check_selection_support``: refuses ``s = 0`` where ``H != L``.
    ``defensive_mixture``: the proposal ``q = alpha p + (1 - alpha) r`` whose
        weights satisfy ``w <= 1 / alpha``.

Assumptions:
    The draws are independent. ``L`` and ``H`` are deterministic functions of
    the draw (a stochastic simulator is not covered; in particular the check
    of a declared zero-selection point evaluates both models once and then
    uses ``w L`` at every later draw of that point). The selection
    probability is a function of the draw only (not of ``H``), the same
    function in every replicate, and chosen before any ``H`` value is seen.
    The standard error is the plug-in sample standard error of the terms and
    treats them as independent and identically distributed with a finite
    second moment; it includes the selection randomness.

Common pitfalls:
    - Without the factor ``1 / s`` the term ``w (L + B (H - L))`` has
      expectation ``E_q[w (L + s (H - L))]``, which is biased
      in general and unbiased when ``s = 1`` wherever ``p (H - L)`` is not
      zero.
    - A selection probability of zero where ``H`` differs from ``L`` cannot be
      corrected and is refused; a floor on ``s`` is the caller's choice.
    - The correction can increase the variance compared with running ``H`` on
      every draw; compare the cost-normalized efficiency before using it.
    - A weight-only effective sample size is not the uncertainty of the
      estimate. The standard error here is a plug-in value: it is unreliable
      with few non-zero terms and it is exactly 0 when every term is equal
      (for example when no rare draw has occurred), which is a degenerate
      value and not a statement that the uncertainty is zero.
    - ``estimate.evaluations`` adds the cheap and the expensive calls with
      equal weight; it is a call count, not a cost, and must not be used in
      ``compare_efficiency`` against another method. Use
      ``TwoPhaseImportanceResult.cost`` with unit costs of both models.

References:
    [EQ-MC-IS-001], [EQ-MC-IS-002], [EQ-MC-IS-003], [REF-OWEN-2013,
    Chapter 9].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import TypeVar

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import seeded_generator
from uncertis.core.validation import (
    require_finite_real,
    require_non_negative_finite_real,
    require_non_negative_integer,
    require_probability,
)
from uncertis.uq.monte_carlo.estimation import MonteCarloEstimate, estimate_mean

_Point = TypeVar("_Point")


@dataclass(frozen=True, slots=True)
class TwoPhaseImportanceResult:
    """A two-phase importance-sampling estimate with its cost accounting.

    Args:
        estimate: Mean of the per-draw terms with variance, standard error
            and normal interval. Its ``evaluations`` is the unweighted sum of
            cheap and expensive calls, including the support check (it must
            be at least ``sample_size``, which rules out the expensive count
            alone); it is not a cost. Use :meth:`cost` for a weighted cost.
        cheap_evaluations: Calls of the cheap model (every draw plus the
            support-check points).
        expensive_evaluations: Calls of the expensive model (selected draws
            plus the support-check points).
        selected_count: Draws on which the expensive model ran.
        max_weight: Largest importance weight ``p / q`` among the draws.
        min_selection_probability: Smallest selection probability among the
            draws.

    References:
        [EQ-MC-IS-002], [REF-OWEN-2013, Chapter 9].

    """

    estimate: MonteCarloEstimate
    cheap_evaluations: int
    expensive_evaluations: int
    selected_count: int
    max_weight: float
    min_selection_probability: float

    @_equation("EQ-MC-IS-002")
    def __post_init__(self) -> None:
        """Validate the nested estimate and the counts.

        Raises:
            TypeError: If a field has an invalid type.
            ValueError: If a count or a diagnostic is outside its domain.

        References:
            [EQ-MC-IS-002]. No new equation is evaluated.

        """
        if not isinstance(self.estimate, MonteCarloEstimate):
            raise TypeError("estimate must be a MonteCarloEstimate")
        cheap = require_non_negative_integer(
            self.cheap_evaluations, name="cheap_evaluations"
        )
        expensive = require_non_negative_integer(
            self.expensive_evaluations, name="expensive_evaluations"
        )
        selected = require_non_negative_integer(
            self.selected_count, name="selected_count"
        )
        if selected > expensive:
            raise ValueError("selected_count must not exceed expensive_evaluations")
        max_weight = require_non_negative_finite_real(
            self.max_weight, name="max_weight"
        )
        floor = require_probability(
            self.min_selection_probability, name="min_selection_probability"
        )
        object.__setattr__(self, "cheap_evaluations", cheap)
        object.__setattr__(self, "expensive_evaluations", expensive)
        object.__setattr__(self, "selected_count", selected)
        object.__setattr__(self, "max_weight", max_weight)
        object.__setattr__(self, "min_selection_probability", floor)

    @_equation("EQ-MC-IS-002")
    def cost(self, cheap_unit_cost: float, expensive_unit_cost: float) -> float:
        """Return the weighted cost of the run.

        Args:
            cheap_unit_cost: Non-negative cost of one cheap-model call.
            expensive_unit_cost: Non-negative cost of one expensive call.

        Returns:
            ``cheap_unit_cost * cheap_evaluations + expensive_unit_cost *
            expensive_evaluations``, for example the input of a
            cost-normalized comparison ``standard_error**2 * cost``.

        Raises:
            TypeError: If a unit cost has an invalid type.
            ValueError: If a unit cost is negative or not finite.

        References:
            [EQ-MC-IS-002]. The weighted sum of call counts is evaluated.

        """
        cheap = require_non_negative_finite_real(
            cheap_unit_cost, name="cheap_unit_cost"
        )
        expensive = require_non_negative_finite_real(
            expensive_unit_cost, name="expensive_unit_cost"
        )
        return cheap * self.cheap_evaluations + expensive * self.expensive_evaluations


@dataclass(frozen=True, slots=True)
class DefensiveMixture:
    """The proposal ``q = alpha p + (1 - alpha) r`` with a bounded weight.

    Args:
        alpha: Mixing weight of the target in ``(0, 1]``.
        target_density: Normalized target density ``p``.
        target_sampler: Draw from ``p`` given a random generator.
        auxiliary_density: Normalized auxiliary density ``r``.
        auxiliary_sampler: Draw from ``r`` given a random generator.

    References:
        [EQ-MC-IS-003], [REF-OWEN-2013, Chapter 9].

    """

    alpha: float
    target_density: Callable[[float], float]
    target_sampler: Callable[[random.Random], float]
    auxiliary_density: Callable[[float], float]
    auxiliary_sampler: Callable[[random.Random], float]

    @_equation("EQ-MC-IS-003")
    def __post_init__(self) -> None:
        """Validate the mixing weight and the callables.

        Raises:
            TypeError: If a callable is not callable or ``alpha`` is invalid.
            ValueError: If ``alpha`` is not in ``(0, 1]``.

        References:
            [EQ-MC-IS-003]. No new equation is evaluated.

        """
        alpha = require_probability(self.alpha, name="alpha")
        if alpha == 0.0:
            raise ValueError("alpha must be positive")
        for name in (
            "target_density",
            "target_sampler",
            "auxiliary_density",
            "auxiliary_sampler",
        ):
            if not callable(getattr(self, name)):
                raise TypeError(f"{name} must be callable")
        object.__setattr__(self, "alpha", alpha)

    @property
    @_equation("EQ-MC-IS-003")
    def weight_bound(self) -> float:
        """Return the bound ``1 / alpha`` on ``p / q``.

        Returns:
            The reciprocal of the mixing weight.

        References:
            [EQ-MC-IS-003]. The bound follows from ``q >= alpha p``.

        """
        return 1.0 / self.alpha

    @_equation("EQ-MC-IS-003")
    def density(self, x: float) -> float:
        """Evaluate the mixture density ``alpha p(x) + (1 - alpha) r(x)``.

        Args:
            x: Point at which both densities are evaluated.

        Returns:
            The non-negative mixture density.

        Raises:
            TypeError: If a density returns an invalid type.
            ValueError: If a density is negative or not finite.

        References:
            [EQ-MC-IS-003]. The mixture is a convex combination of densities.

        """
        target = require_non_negative_finite_real(
            self.target_density(x), name="target_density"
        )
        auxiliary = require_non_negative_finite_real(
            self.auxiliary_density(x), name="auxiliary_density"
        )
        return self.alpha * target + (1.0 - self.alpha) * auxiliary

    @_equation("EQ-MC-IS-003")
    def sample(self, generator: random.Random) -> float:
        """Draw from the mixture: from ``p`` with probability ``alpha``.

        One uniform from ``generator`` chooses the component and the chosen
        sampler then receives the same generator.

        Args:
            generator: Random generator that supplies every random number.

        Returns:
            One draw from the mixture law.

        References:
            [EQ-MC-IS-003]. No new equation is evaluated.

        """
        if generator.random() < self.alpha:
            return self.target_sampler(generator)
        return self.auxiliary_sampler(generator)


@_equation("EQ-MC-IS-003")
@_source(
    "REF-OWEN-2013",
    where="Section 9.10, Eqs. (9.22)-(9.23)",
    review="equation_read",
    relation="background",
    note=(
        "Includes the target as one proposal component to bound "
        "target-to-proposal weights."
    ),
)
def defensive_mixture(
    alpha: float,
    target_density: Callable[[float], float],
    target_sampler: Callable[[random.Random], float],
    auxiliary_density: Callable[[float], float],
    auxiliary_sampler: Callable[[random.Random], float],
) -> DefensiveMixture:
    """Build the defensive-mixture proposal ``q = alpha p + (1 - alpha) r``.

    Because ``q >= alpha p``, every weight ``p / q`` is at most ``1 / alpha``
    wherever ``p`` is positive, whatever the auxiliary density ``r`` is. The
    bound is a guarantee on the weights, not on the variance of the estimate.

    Args:
        alpha: Mixing weight of the target in ``(0, 1]``.
        target_density: Normalized target density ``p``.
        target_sampler: Draw from ``p`` given a random generator.
        auxiliary_density: Normalized auxiliary density ``r``.
        auxiliary_sampler: Draw from ``r`` given a random generator.

    Returns:
        The mixture, with ``density``, ``sample`` and ``weight_bound``.

    Raises:
        TypeError: If an argument has an invalid type.
        ValueError: If ``alpha`` is not in ``(0, 1]``.

    Equation:
        [EQ-MC-IS-003].

    References:
        [EQ-MC-IS-003], [REF-OWEN-2013, Chapter 9].

    """
    return DefensiveMixture(
        alpha, target_density, target_sampler, auxiliary_density, auxiliary_sampler
    )


@_equation("EQ-MC-IS-002")
@_source(
    "REF-OWEN-2013",
    where="Chapter 9",
    review="pending",
    relation="background",
    note=(
        "Chapter 9 gives ordinary proposal reweighting. No matching"
        " inverse-inclusion discrepancy term was located."
    ),
)
@_scientific_method(
    "uncertis.two_phase_contribution",
    operation="uq.monte_carlo.two_phase_estimator_term",
)
def two_phase_contribution(
    weight: float,
    low: float,
    high: float,
    selected: bool,
    selection_probability: float,
) -> float:
    """Return the per-draw term ``w (L + B (H - L) / s)``.

    Args:
        weight: Non-negative importance weight ``p / q``.
        low: Cheap-model value ``L`` at the draw.
        high: Expensive-model value ``H`` at the draw; read only when
            ``selected`` is true.
        selected: The indicator ``B`` of the Bernoulli selection.
        selection_probability: Known selection probability ``s`` in
            ``(0, 1]``.

    Returns:
        ``w L`` when not selected and ``w (L + (H - L) / s)`` when selected.

    Raises:
        TypeError: If an argument has an invalid type.
        ValueError: If the weight is negative or ``s`` is outside ``(0, 1]``.

    Equation:
        [EQ-MC-IS-002].

    References:
        [EQ-MC-IS-002], [REF-OWEN-2013, Chapter 9].

    """
    checked_weight = require_non_negative_finite_real(weight, name="weight")
    checked_low = require_finite_real(low, name="low")
    probability = _selection_in_unit_interval(selection_probability)
    if probability == 0.0:
        raise ValueError("selection_probability must be positive")
    if not isinstance(selected, bool):
        raise TypeError("selected must be a bool")
    if not selected:
        return checked_weight * checked_low
    checked_high = require_finite_real(high, name="high")
    return checked_weight * (checked_low + (checked_high - checked_low) / probability)


@_equation("EQ-MC-IS-002")
@_source(
    "REF-OWEN-2013",
    where="Chapter 9",
    review="pending",
    relation="background",
    note=(
        "Section 9.1 gives support for changing proposal density. Its"
        " condition does not establish this second-stage inclusion"
        " condition on H minus L."
    ),
)
@_scientific_method(
    "uncertis.check_selection_support",
    operation="uq.monte_carlo.selection_support_check",
)
def check_selection_support(
    points: Iterable[_Point],
    low_fidelity: Callable[[_Point], float],
    high_fidelity: Callable[[_Point], float],
    selection_probability: Callable[[_Point], float],
) -> int:
    """Refuse a selection probability of zero where ``H - L`` is not zero.

    For each declared point ``z`` the selection probability must lie in
    ``[0, 1]``. When it is zero, both models are evaluated at ``z`` and they
    must agree exactly (``H(z) == L(z)``), because the correction term
    ``(H - L) / s`` cannot represent a nonzero difference there. Both models
    are called, which is an expensive call that the count returned includes.

    Args:
        points: Declared support points, for example every state of a finite
            support or the points where the user knows ``H = L``.
        low_fidelity: Cheap model ``L``.
        high_fidelity: Expensive model ``H``.
        selection_probability: Selection probability ``s``.

    Returns:
        The number of points at which the models were evaluated.

    Raises:
        TypeError: If a callable or a returned value has an invalid type.
        ValueError: If ``s`` is outside ``[0, 1]`` or ``s = 0`` with
            ``H != L`` at a point.

    Equation:
        [EQ-MC-IS-002].

    References:
        [EQ-MC-IS-002], [REF-OWEN-2013, Chapter 9].

    """
    for name, function in (
        ("low_fidelity", low_fidelity),
        ("high_fidelity", high_fidelity),
        ("selection_probability", selection_probability),
    ):
        if not callable(function):
            raise TypeError(f"{name} must be callable")
    evaluated = 0
    for point in points:
        probability = _selection_in_unit_interval(selection_probability(point))
        if probability > 0.0:
            continue
        low = require_finite_real(low_fidelity(point), name="low_fidelity")
        high = require_finite_real(high_fidelity(point), name="high_fidelity")
        evaluated += 1
        if high != low:
            raise ValueError(
                f"selection probability is 0 at {point!r} where H - L = "
                f"{high - low!r}; the correction is undefined there"
            )
    return evaluated


@_equation("EQ-MC-IS-001")
@_equation("EQ-MC-IS-002")
@_source(
    "REF-OWEN-2013",
    where="Section 9.1, Eqs. (9.1)-(9.3)",
    review="locator_checked",
    relation="background",
    note=(
        "Supports the outer target-to-proposal reweighting. It does not supply "
        "the randomized second-phase discrepancy correction."
    ),
)
@_scientific_method(
    "uncertis.estimate_two_phase_importance",
    operation="uq.importance.two_phase_estimate",
)
def estimate_two_phase_importance(
    low_fidelity: Callable[[float], float],
    high_fidelity: Callable[[float], float],
    target_density: Callable[[float], float],
    proposal_density: Callable[[float], float],
    proposal_sampler: Callable[[random.Random], float],
    selection_probability: Callable[[float], float],
    *,
    sample_size: int,
    seed: int | None = None,
    confidence: float = 0.95,
    zero_selection_points: Iterable[float] = (),
) -> TwoPhaseImportanceResult:
    """Estimate ``E_p[H]`` with ``L`` on every draw and ``H`` on a subset.

    For each of ``sample_size`` independent draws ``z ~ q`` the weight is
    ``w = p(z) / q(z)`` and the selection probability is ``s(z)``. One
    uniform ``u`` from the same generator decides ``B = (u < s)``, so the
    random stream is the draw followed by ``u`` for every draw, whatever
    ``s`` is. The term is ``w (L + B (H - L) / s)``; ``H`` is called only when
    ``B`` is true. The estimate is the mean of the terms and the standard
    error is the sample standard error of the terms.

    Selection probabilities outside ``[0, 1]`` are refused. A zero is refused
    at any draw unless the draw equals one of ``zero_selection_points``,
    which are checked first by :func:`check_selection_support` (there ``H``
    must equal ``L``). At such a draw the term is ``w L``.

    Args:
        low_fidelity: Cheap model ``L(z)``.
        high_fidelity: Expensive model ``H(z)``.
        target_density: Normalized target density ``p``.
        proposal_density: Normalized proposal density ``q``, positive at
            every draw.
        proposal_sampler: Callable receiving the generator and returning one
            draw from ``q``.
        selection_probability: Known selection probability ``s(z)``.
        sample_size: Number of independent draws, at least two.
        seed: Optional seed of the call-local generator; ``None`` is not
            reproducible.
        confidence: Nominal normal-approximation confidence in ``(0, 1)``.
        zero_selection_points: Declared points where ``s`` may be zero.

    Returns:
        The estimate with standard error, the counts of cheap and expensive
        calls, the number of selected draws, the largest weight and the
        smallest selection probability.

    Raises:
        TypeError: If an argument or a callable result has an invalid type.
        ValueError: If a size or confidence is invalid, ``q`` is zero at a
            draw, ``s`` is outside ``[0, 1]``, or ``s = 0`` at a draw that is
            not a declared point (or ``H != L`` at a declared point).

    Equation:
        [EQ-MC-IS-001], [EQ-MC-IS-002].

    References:
        [EQ-MC-IS-001], [EQ-MC-IS-002], [REF-OWEN-2013, Chapter 9].

    """
    for name, function in (
        ("low_fidelity", low_fidelity),
        ("high_fidelity", high_fidelity),
        ("target_density", target_density),
        ("proposal_density", proposal_density),
        ("proposal_sampler", proposal_sampler),
        ("selection_probability", selection_probability),
    ):
        if not callable(function):
            raise TypeError(f"{name} must be callable")
    checked_size = require_non_negative_integer(sample_size, name="sample_size")
    if checked_size < 2:
        raise ValueError("sample_size must be at least two")
    declared = tuple(zero_selection_points)
    support_calls = check_selection_support(
        declared, low_fidelity, high_fidelity, selection_probability
    )
    generator = seeded_generator(seed)
    contributions: list[float] = []
    weights: list[float] = []
    floor = 1.0
    selected_count = 0
    for index in range(checked_size):
        draw = require_finite_real(
            proposal_sampler(generator), name=f"proposal_sampler(draw {index})"
        )
        target = require_non_negative_finite_real(
            target_density(draw), name=f"target_density(draw {index})"
        )
        proposal = require_non_negative_finite_real(
            proposal_density(draw), name=f"proposal_density(draw {index})"
        )
        if proposal == 0.0:
            raise ValueError("proposal density must be positive at every draw")
        weight = target / proposal
        probability = _selection_in_unit_interval(selection_probability(draw))
        uniform = generator.random()
        low = require_finite_real(
            low_fidelity(draw), name=f"low_fidelity(draw {index})"
        )
        if probability == 0.0:
            if draw not in declared:
                raise ValueError(
                    f"selection probability is 0 at draw {draw!r}, which is not "
                    "a declared zero_selection_points entry; H - L cannot be "
                    "shown to be zero there"
                )
            contribution = weight * low
            selected = False
        else:
            selected = uniform < probability
            high = high_fidelity(draw) if selected else low
            contribution = two_phase_contribution(
                weight, low, high, selected, probability
            )
        selected_count += int(selected)
        floor = min(floor, probability)
        weights.append(weight)
        contributions.append(
            require_finite_real(contribution, name=f"contribution {index}")
        )
    cheap = checked_size + support_calls
    expensive = selected_count + support_calls
    estimate = replace(
        estimate_mean(contributions, confidence=confidence),
        evaluations=cheap + expensive,
    )
    return TwoPhaseImportanceResult(
        estimate, cheap, expensive, selected_count, max(weights), floor
    )


@_equation("EQ-MC-IS-002")
def _selection_in_unit_interval(value: object) -> float:
    """Validate a selection probability in the closed interval ``[0, 1]``.

    Args:
        value: Candidate selection probability.

    Returns:
        The probability as a float.

    Raises:
        TypeError: If ``value`` is not a real number.
        ValueError: If ``value`` is not finite or outside ``[0, 1]``.

    References:
        [EQ-MC-IS-002]. No mathematical equation is evaluated.

    """
    probability = require_finite_real(value, name="selection_probability")
    if not 0.0 <= probability <= 1.0 or math.isnan(probability):
        raise ValueError("selection_probability must lie in [0, 1]")
    return probability
