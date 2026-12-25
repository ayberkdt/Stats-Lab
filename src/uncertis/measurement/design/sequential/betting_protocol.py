"""A betting sequence and a one-sided plan declared in the protocol fingerprint.

:func:`uncertis.measurement.design.attach_sequential_plan` writes a two-sided
group-sequential plan into the analysis text of an
:class:`~uncertis.measurement.design.ExperimentProtocol`, so the fingerprint changes
with any boundary. This module does the same for a without-replacement betting sequence
(:mod:`uncertis.measurement.design.sequential.betting_without_replacement`) and the
one-sided plan with a conditional-power futility rule of
:func:`uncertis.measurement.design.one_sided_futility_plan`: a :class:`BettingPlan`
records the inputs of the sequence (population size, level, bet strategy,
truncation, grid), the efficacy and futility boundaries of the plan, and the
seed of the random sampling order, in canonical JSON [EQ-MEAS-PLAN-053].
Attached before registration, the record is part of the protocol text, so
the fingerprint is stable across runs and changes with every setting.

The look times and boundaries of the one-sided plan are recorded as
declared; they are not used to stop the betting sequence, which is valid at
every sample size on its own. A plan is read back with
:func:`betting_plan_of`, which rejects text that is not canonical or whose
futility boundaries no longer follow from the declared drift and threshold.

References:
    [EQ-MEAS-PLAN-053], [EQ-MEAS-PLAN-044], [EQ-MEAS-PLAN-052],
    [REF-WAUDBY-SMITH-RAMDAS-2024].

"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import count_at_least as _count
from uncertis.core._checks import seeded_generator
from uncertis.measurement.design.blocking.protocols import (
    ExperimentProtocol,
    _canonical_json,
    _checked_seed,
    _sha256,
    _shuffled,
)
from uncertis.measurement.design.sequential.betting import (
    BettingSequence,
    _truncation,
    _unit_sample,
)
from uncertis.measurement.design.sequential.betting_without_replacement import (
    wor_confidence_sequence,
    wor_hedged_confidence_sequence,
)
from uncertis.measurement.design.sequential.confidence_sequences import _open_alpha
from uncertis.measurement.design.sequential.wald import (
    FutilityPlan,
    conditional_power_futility_boundaries,
)

__all__ = [
    "BettingPlan",
    "attach_betting_plan",
    "betting_plan",
    "betting_plan_of",
    "run_betting_plan",
]

_BETTING_MARKER = "Betting plan: "
_SEQUENTIAL_MARKER = "\nSequential plan: "
_SCHEMA = 1
_METHODS = ("hedged", "agrapa", "grapa")
_DECIMALS = 10
_REPRODUCE_TOLERANCE = 1e-9


@dataclass(frozen=True)
class BettingPlan:
    """Declared inputs, boundaries and seed of a without-replacement sequence.

    Args:
        population_size: Population size ``N``.
        alpha: Miscoverage level.
        method: ``"hedged"`` (Theorem 4), ``"agrapa"`` or ``"grapa"``.
        c: Bet truncation level in ``(0, 1)``.
        theta: Capital split of the hedged method, in ``(0, 1)``.
        regularised: Whether aGRAPA uses the shrunk estimates of equation
            (26).
        grid_size: Number of grid cells used to invert the capital.
        seed: Seed of the random order in which the population is revealed.
        information_fractions: Looks of the one-sided plan, or empty.
        efficacy_boundaries: Efficacy boundaries on the Z scale, or empty.
        futility_boundaries: Conditional-power futility boundaries, or empty.
        threshold: Conditional-power threshold ``gamma`` of the plan, or
            ``None`` without a plan.
        drift: Drift of the plan's alternative, or ``None`` without a plan.
        schema_version: Version of the declared layout.

    Raises:
        ValueError: If a field is invalid, only part of the one-sided plan
            is given, or the futility boundaries do not follow from the
            declared drift and threshold.

    References:
        [EQ-MEAS-PLAN-053], [EQ-MEAS-PLAN-044].

    """

    population_size: int
    alpha: float
    method: str
    c: float
    theta: float
    regularised: bool
    grid_size: int
    seed: int
    information_fractions: tuple[float, ...] = ()
    efficacy_boundaries: tuple[float, ...] = ()
    futility_boundaries: tuple[float, ...] = ()
    threshold: float | None = None
    drift: float | None = None
    schema_version: int = _SCHEMA

    @_equation("EQ-MEAS-PLAN-044")
    @_equation("EQ-MEAS-PLAN-053")
    def __post_init__(self) -> None:
        """Validate the fields and the consistency of the one-sided plan.

        Raises:
            ValueError: If a field is invalid or the boundaries do not
                reproduce.

        References:
            [EQ-MEAS-PLAN-053], [EQ-MEAS-PLAN-044]. No mathematical
            equation is evaluated beyond the reproduction check.

        """
        _count(self.population_size, "population_size", 2)
        _open_alpha(self.alpha)
        if self.method not in _METHODS:
            raise ValueError(f"method must be one of {_METHODS}")
        _truncation(self.c)
        if not 0.0 < require_finite_real(self.theta, name="theta") < 1.0:
            raise ValueError("theta must lie strictly between 0 and 1")
        if not isinstance(self.regularised, bool):
            raise ValueError("regularised must be a bool")
        _count(self.grid_size, "grid_size", 2)
        _checked_seed(self.seed)
        if not self.reproduces_boundaries():
            raise ValueError("declared futility boundaries do not reproduce")

    @_equation("EQ-MEAS-PLAN-044")
    @_equation("EQ-MEAS-PLAN-053")
    def reproduces_boundaries(self) -> bool:
        """Return whether the futility boundaries follow from the declaration.

        Returns:
            ``True`` when the plan is absent, or when recomputing the
            conditional-power boundaries from the last efficacy boundary,
            the looks, the drift and the threshold gives the declared ones
            to 1e-9.

        References:
            [EQ-MEAS-PLAN-044], [EQ-MEAS-PLAN-053].

        """
        t = self.information_fractions
        eff = self.efficacy_boundaries
        fut = self.futility_boundaries
        if not (t or eff or fut) and self.threshold is None and self.drift is None:
            return True
        if (
            not t
            or len(eff) != len(t)
            or len(fut) != len(t)
            or self.threshold is None
            or self.drift is None
        ):
            return False
        try:
            expected = conditional_power_futility_boundaries(
                eff[-1], t, self.drift, self.threshold
            )
        except ValueError:
            return False
        return all(
            abs(a - b) <= _REPRODUCE_TOLERANCE
            for a, b in zip(expected, fut, strict=True)
        )

    @_equation("EQ-MEAS-PLAN-053")
    def to_dict(self) -> dict[str, Any]:
        """Return the plan as a JSON-compatible mapping.

        Returns:
            Mapping of every declared field.

        References:
            [EQ-MEAS-PLAN-053]. No mathematical equation is evaluated.

        """
        return {
            "alpha": self.alpha,
            "c": self.c,
            "drift": self.drift,
            "efficacy_boundaries": list(self.efficacy_boundaries),
            "futility_boundaries": list(self.futility_boundaries),
            "grid_size": self.grid_size,
            "information_fractions": list(self.information_fractions),
            "method": self.method,
            "population_size": self.population_size,
            "regularised": self.regularised,
            "schema_version": self.schema_version,
            "seed": self.seed,
            "theta": self.theta,
            "threshold": self.threshold,
        }

    @_equation("EQ-MEAS-PLAN-053")
    def canonical_json(self) -> str:
        """Return the canonical JSON of the plan.

        Returns:
            Text with sorted keys and no whitespace.

        References:
            [EQ-MEAS-PLAN-053]. No mathematical equation is evaluated.

        """
        return _canonical_json(self.to_dict())

    @_equation("EQ-MEAS-PLAN-053")
    @_source(
        "REF-NIST-FIPS-180-4",
        where="Section 6.2",
        review="locator_checked",
        relation="background",
    )
    def fingerprint(self) -> str:
        """Return the SHA-256 fingerprint of the canonical JSON.

        Returns:
            Lower-case hexadecimal digest.

        References:
            [EQ-MEAS-PLAN-053], [REF-NIST-FIPS-180-4].

        """
        return _sha256(self.canonical_json())

    @_equation("EQ-MEAS-PLAN-050")
    @_equation("EQ-MEAS-PLAN-053")
    def sampling_order(self) -> tuple[int, ...]:
        """Return the seeded order in which the population is revealed.

        Returns:
            A Fisher-Yates permutation of ``0, ..., N - 1`` drawn from
            ``random.Random(seed)``; every order is equally likely, the
            model of equation (28).

        References:
            [EQ-MEAS-PLAN-053], [EQ-MEAS-PLAN-050]. No mathematical
            equation is evaluated.

        """
        generator = seeded_generator(self.seed)
        return tuple(_shuffled(range(self.population_size), generator))


@_equation("EQ-MEAS-PLAN-044")
@_equation("EQ-MEAS-PLAN-053")
@_scientific_method(
    "uncertis.betting_plan", operation="measurement.design.betting_protocol_declaration"
)
def betting_plan(
    population_size: int,
    alpha: float = 0.05,
    *,
    seed: int,
    method: str = "hedged",
    c: float = 0.5,
    theta: float = 0.5,
    regularised: bool = True,
    grid_size: int = 400,
    futility: FutilityPlan | None = None,
) -> BettingPlan:
    """Return a betting plan, optionally with a one-sided futility plan.

    Args:
        population_size: Population size ``N``.
        alpha: Miscoverage level.
        seed: Seed of the sampling order (required; a plan is never
            unseeded).
        method: ``"hedged"``, ``"agrapa"`` or ``"grapa"``.
        c: Bet truncation level in ``(0, 1)``.
        theta: Capital split of the hedged method.
        regularised: Use the equation (26) estimates in aGRAPA.
        grid_size: Number of grid cells.
        futility: Plan from
            :func:`uncertis.measurement.design.one_sided_futility_plan`, whose looks,
            boundaries, threshold and drift are recorded (boundaries
            rounded to ten decimals), or ``None``.

    Returns:
        The plan.

    Raises:
        ValueError: If an argument is invalid.

    References:
        [EQ-MEAS-PLAN-053], [EQ-MEAS-PLAN-044].

    """
    if futility is None:
        looks: tuple[float, ...] = ()
        eff: tuple[float, ...] = ()
        fut: tuple[float, ...] = ()
        gamma: float | None = None
        drift: float | None = None
    else:
        looks = tuple(float(v) for v in futility.information_fractions)
        eff = tuple(round(float(v), _DECIMALS) for v in futility.efficacy_boundaries)
        fut = tuple(round(float(v), _DECIMALS) for v in futility.futility_boundaries)
        gamma = float(futility.threshold)
        drift = float(futility.drift)
    return BettingPlan(
        int(population_size),
        float(alpha),
        method,
        float(c),
        float(theta),
        regularised,
        int(grid_size),
        seed,
        looks,
        eff,
        fut,
        gamma,
        drift,
    )


@_equation("EQ-MEAS-DOE-014")
@_equation("EQ-MEAS-PLAN-053")
@_scientific_method(
    "uncertis.attach_betting_plan", operation="measurement.design.protocol_betting_plan"
)
def attach_betting_plan(
    protocol: ExperimentProtocol, plan: BettingPlan
) -> ExperimentProtocol:
    """Return the protocol with the betting plan in its analysis text.

    The canonical JSON of the plan is added on its own line of the declared
    analysis, before a sequential plan line if one is present, so the
    protocol fingerprint depends on every input, boundary and the seed, and
    :func:`uncertis.measurement.design.sequential_plan_of` still reads its own line. The
    plan must be attached before registration; changing it afterwards is an
    amendment.

    Args:
        protocol: Protocol without a betting plan.
        plan: Plan whose boundaries reproduce.

    Returns:
        A new protocol with the same fields except the analysis text.

    Raises:
        ValueError: If the protocol already carries a betting plan or the
            declared boundaries do not reproduce.

    References:
        [EQ-MEAS-PLAN-053], [EQ-MEAS-DOE-014].

    """
    if _BETTING_MARKER in protocol.analysis:
        raise ValueError("protocol already carries a betting plan")
    if not plan.reproduces_boundaries():
        raise ValueError("declared futility boundaries do not reproduce")
    line = f"{_BETTING_MARKER}{plan.canonical_json()}"
    head, marker, tail = protocol.analysis.partition(_SEQUENTIAL_MARKER)
    text = f"{head}\n{line}{marker}{tail}"
    return replace(protocol, analysis=text)


@_equation("EQ-MEAS-PLAN-053")
@_scientific_method(
    "uncertis.betting_plan_of", operation="measurement.design.protocol_betting_plan"
)
def betting_plan_of(protocol: ExperimentProtocol) -> BettingPlan:
    """Read the betting plan declared in a protocol.

    Args:
        protocol: Protocol made by :func:`attach_betting_plan`.

    Returns:
        The declared plan.

    Raises:
        ValueError: If the protocol declares no plan, the text is invalid
            or not canonical, or the boundaries do not reproduce.

    References:
        [EQ-MEAS-PLAN-053]. No mathematical equation is evaluated beyond
        the boundary reproduction check.

    """
    lines = [
        ln[len(_BETTING_MARKER) :]
        for ln in protocol.analysis.split("\n")
        if ln.startswith(_BETTING_MARKER)
    ]
    if not lines:
        raise ValueError("protocol declares no betting plan")
    if len(lines) > 1:
        raise ValueError("protocol declares more than one betting plan")
    text = lines[0]
    try:
        data = json.loads(text)
        plan = BettingPlan(
            int(data["population_size"]),
            float(data["alpha"]),
            str(data["method"]),
            float(data["c"]),
            float(data["theta"]),
            data["regularised"],
            int(data["grid_size"]),
            data["seed"],
            tuple(float(v) for v in data["information_fractions"]),
            tuple(float(v) for v in data["efficacy_boundaries"]),
            tuple(float(v) for v in data["futility_boundaries"]),
            None if data["threshold"] is None else float(data["threshold"]),
            None if data["drift"] is None else float(data["drift"]),
            int(data["schema_version"]),
        )
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError("declared betting plan is malformed") from exc
    if plan.schema_version != _SCHEMA:
        raise ValueError("unknown betting plan schema version")
    if plan.canonical_json() != text:
        raise ValueError("declared betting plan is not canonical")
    return plan


@_equation("EQ-MEAS-PLAN-050")
@_equation("EQ-MEAS-PLAN-052")
@_equation("EQ-MEAS-PLAN-053")
@_scientific_method(
    "uncertis.run_betting_plan",
    operation="stats.inference.finite_population_confidence_sequence",
)
def run_betting_plan(
    plan: BettingPlan,
    population: Sequence[float],
    *,
    draws: int | None = None,
) -> BettingSequence:
    """Reveal a population in the declared random order and bet on its mean.

    The population is permuted by :meth:`BettingPlan.sampling_order` and the
    first ``draws`` elements (all by default) are passed to the declared
    method, so the same plan and population always give the same sequence.

    Args:
        plan: Declared plan.
        population: The ``N`` finite population values in ``[0, 1]``.
        draws: Number of elements to reveal, between 1 and ``N``, or
            ``None`` for all.

    Returns:
        The confidence sequence of the declared method.

    Raises:
        ValueError: If the population does not have ``N`` values in
            ``[0, 1]`` or ``draws`` is out of range.

    References:
        [EQ-MEAS-PLAN-053], [EQ-MEAS-PLAN-050], [EQ-MEAS-PLAN-052].

    """
    values = _unit_sample(population)
    if len(values) != plan.population_size:
        raise ValueError("the population must have exactly N values")
    k = plan.population_size if draws is None else _count(draws, "draws", 1)
    if k > plan.population_size:
        raise ValueError("draws must not exceed the population size")
    order = plan.sampling_order()
    seen = [values[i] for i in order[:k]]
    if plan.method == "hedged":
        return wor_hedged_confidence_sequence(
            seen,
            plan.population_size,
            plan.alpha,
            theta=plan.theta,
            c=plan.c,
            grid_size=plan.grid_size,
        )
    return wor_confidence_sequence(
        seen,
        plan.population_size,
        plan.alpha,
        strategy=plan.method,
        c=plan.c,
        regularised=plan.regularised,
        grid_size=plan.grid_size,
    )
