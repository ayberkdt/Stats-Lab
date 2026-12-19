"""Hierarchical composition: subsystems used as components of a larger system.

A mission system is usually analysed bottom-up: a repairable pump train is a
continuous-time Markov model, an avionics string is itself a reliability
structure, and both are blocks of the mission-level structure. The adapters
in this module expose such subsystems through the
:class:`~uncertis.engineering.systems.ComponentModel` protocol so that
:class:`~uncertis.engineering.systems.SystemModel` evaluates the mission exactly.

Exactness condition: the composed result is exact when the subsystem's
internal components appear nowhere else in the larger structure, so the
subsystem's state is independent of the other blocks (modular decomposition,
Birnbaum, Esary and Saunders 1961; Barlow and Proschan 1975, Chapter 2). A
component shared between two subsystems must instead be modelled once, in a
single flat structure.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.engineering.systems._shared import clip as _clip
from uncertis.engineering.systems.markov import MarkovReliabilityModel
from uncertis.engineering.systems.semi_markov import SemiMarkovReliabilityModel
from uncertis.engineering.systems.system import SystemModel


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _require_time(t: object) -> float:
    """Return a validated non-negative finite time.

    Raises:
        TypeError: If ``t`` is not a real number.
        ValueError: If ``t`` is negative or not finite.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if isinstance(t, bool) or not isinstance(t, int | float):
        raise TypeError("t must be a real number")
    value = float(t)
    if not value >= 0.0 or value == float("inf"):
        raise ValueError("t must be finite and non-negative")
    return value


@dataclass(frozen=True)
class MarkovComponent:
    """A continuous-time Markov subsystem used as one block of a system.

    ``reliability(t)`` is the probability that the subsystem has not entered
    a down state in ``[0, t]`` (down states made absorbing) and
    ``availability(t)`` the probability that it is up at ``t``; both come
    from the uniformization solution of :class:`MarkovReliabilityModel`. The
    truncation error bound of the last evaluation is kept in
    :attr:`last_error_bound` so it is never lost silently.

    Args:
        model: Markov reliability model of the subsystem.
        tolerance: Absolute truncation tolerance passed to the solver.

    Equation:
        [EQ-SYS-MKV-001], [EQ-SYS-ADAPT-001].

    References:
        [REF-RAUSAND-HOYLAND-2004], [REF-BARLOW-PROSCHAN-1975].

    """

    model: MarkovReliabilityModel
    tolerance: float = 1e-12
    _errors: dict[str, float] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    @_source(
        "REF-UNCERTIS-VALIDATION",
        where="docs/references.md#ref-uncertis-validation",
        relation="background",
    )
    def __post_init__(self) -> None:
        """Validate the wrapped model and the tolerance.

        Raises:
            TypeError: If ``model`` is not a :class:`MarkovReliabilityModel`.
            ValueError: If the tolerance is not in ``(0, 1e-3]``.

        References:
            Project validation policy [REF-UNCERTIS-VALIDATION].
            No equation is evaluated.

        """
        if not isinstance(self.model, MarkovReliabilityModel):
            raise TypeError("model must be a MarkovReliabilityModel")
        if isinstance(self.tolerance, bool) or not isinstance(
            self.tolerance, int | float
        ):
            raise TypeError("tolerance must be a real number")
        if not 0.0 < float(self.tolerance) <= 1e-3:
            raise ValueError("tolerance must lie in (0, 1e-3]")

    @property
    @_source("REF-RAUSAND-HOYLAND-2004", where=None, relation="background")
    def last_error_bound(self) -> float:
        """Return the largest truncation bound seen so far (absolute).

        References:
            [REF-RAUSAND-HOYLAND-2004]. No equation is evaluated.

        """
        return max(self._errors.values(), default=0.0)

    @_source(
        "REF-UNCERTIS-VALIDATION",
        where="docs/references.md#ref-uncertis-validation",
        relation="background",
    )
    def _record(self, key: str, value: object) -> float:
        """Store the error bound of a bounded value and return its value.

        References:
            Project validation policy [REF-UNCERTIS-VALIDATION].
            No equation is evaluated.

        """
        bound = float(getattr(value, "error_bound", 0.0))
        self._errors[key] = max(self._errors.get(key, 0.0), bound)
        return _clip(float(value))  # type: ignore[arg-type]

    @_equation("EQ-SYS-MKV-001")
    @_source(
        "REF-RAUSAND-HOYLAND-2004",
        where="Section 8.5.2",
        review="locator_checked",
        relation="background",
    )
    def reliability(self, t: float) -> float:
        """Return ``P(no subsystem failure in [0, t])``.

        Args:
            t: Non-negative time.

        Returns:
            Subsystem reliability.

        Equation:
            [EQ-SYS-MKV-001].

        References:
            [REF-RAUSAND-HOYLAND-2004].

        """
        time = _require_time(t)
        return self._record(
            "reliability", self.model.reliability(time, tolerance=self.tolerance)
        )

    @_equation("EQ-SYS-MKV-001")
    @_source(
        "REF-RAUSAND-HOYLAND-2004",
        where="Section 8.5.2",
        review="locator_checked",
        relation="background",
    )
    def unreliability(self, t: float) -> float:
        """Return ``1 - reliability(t)`` computed without cancellation.

        Args:
            t: Non-negative time.

        Returns:
            Subsystem unreliability.

        Equation:
            [EQ-SYS-MKV-001].

        References:
            [REF-RAUSAND-HOYLAND-2004].

        """
        time = _require_time(t)
        return self._record(
            "unreliability", self.model.unreliability(time, tolerance=self.tolerance)
        )

    @_equation("EQ-SYS-MKV-001")
    @_source("REF-RAUSAND-HOYLAND-2004", where=None, relation="background")
    def availability(self, t: float) -> float:
        """Return ``P(subsystem up at t)``.

        Args:
            t: Non-negative time.

        Returns:
            Point availability.

        Equation:
            [EQ-SYS-MKV-001].

        References:
            [REF-RAUSAND-HOYLAND-2004].

        """
        time = _require_time(t)
        return self._record(
            "availability", self.model.availability(time, tolerance=self.tolerance)
        )

    @_equation("EQ-SYS-MKV-001")
    @_source("REF-RAUSAND-HOYLAND-2004", where=None, relation="background")
    def unavailability(self, t: float) -> float:
        """Return ``1 - availability(t)`` computed without cancellation.

        Args:
            t: Non-negative time.

        Returns:
            Point unavailability.

        Equation:
            [EQ-SYS-MKV-001].

        References:
            [REF-RAUSAND-HOYLAND-2004].

        """
        time = _require_time(t)
        return self._record(
            "unavailability",
            self.model.unavailability(time, tolerance=self.tolerance),
        )


@dataclass(frozen=True)
class SubsystemComponent:
    """A :class:`SystemModel` used as one block of a larger system.

    The subsystem's exact reliability and availability (its own BDD,
    component models, and CCF groups) become the block's measures, so a
    mission can be described as a hierarchy of subsystems.

    Args:
        system: The subsystem model.

    Equation:
        [EQ-SYS-ADAPT-001].

    References:
        [REF-BARLOW-PROSCHAN-1975], [REF-RAUSAND-HOYLAND-2004].

    """

    system: SystemModel

    @_source(
        "REF-UNCERTIS-VALIDATION",
        where="docs/references.md#ref-uncertis-validation",
        relation="background",
    )
    def __post_init__(self) -> None:
        """Validate the wrapped subsystem.

        Raises:
            TypeError: If ``system`` is not a :class:`SystemModel`.

        References:
            Project validation policy [REF-UNCERTIS-VALIDATION].
            No equation is evaluated.

        """
        if not isinstance(self.system, SystemModel):
            raise TypeError("system must be a SystemModel")

    @_equation("EQ-SYS-ADAPT-001")
    @_source(
        "REF-RAUSAND-HOYLAND-2004",
        where="Sections 4.1 and 4.2, Eqs. (4.1)–(4.2)",
        review="locator_checked",
        relation="background",
    )
    def reliability(self, t: float) -> float:
        """Return the subsystem's exact mission reliability.

        Args:
            t: Non-negative time.

        Returns:
            ``R_sub(t)``.

        Equation:
            [EQ-SYS-ADAPT-001].

        References:
            [REF-RAUSAND-HOYLAND-2004].

        """
        return self.system.reliability(_require_time(t))

    @_equation("EQ-SYS-ADAPT-001")
    @_source(
        "REF-RAUSAND-HOYLAND-2004",
        where="Sections 4.1 and 4.2, Eqs. (4.1)–(4.2)",
        review="locator_checked",
        relation="background",
    )
    def unreliability(self, t: float) -> float:
        """Return the subsystem's exact mission unreliability.

        Args:
            t: Non-negative time.

        Returns:
            ``1 - R_sub(t)``.

        Equation:
            [EQ-SYS-ADAPT-001].

        References:
            [REF-RAUSAND-HOYLAND-2004].

        """
        return self.system.unreliability(_require_time(t))

    @_equation("EQ-SYS-ADAPT-001")
    @_source(
        "REF-RAUSAND-HOYLAND-2004",
        where="Sections 4.1 and 4.2, Eqs. (4.1)–(4.2)",
        review="locator_checked",
        relation="background",
    )
    def availability(self, t: float) -> float:
        """Return the subsystem's exact point availability.

        Args:
            t: Non-negative time.

        Returns:
            ``A_sub(t)``.

        Equation:
            [EQ-SYS-ADAPT-001].

        References:
            [REF-RAUSAND-HOYLAND-2004].

        """
        return self.system.availability(_require_time(t))

    @_equation("EQ-SYS-ADAPT-001")
    @_source(
        "REF-RAUSAND-HOYLAND-2004",
        where="Sections 4.1 and 4.2, Eqs. (4.1)–(4.2)",
        review="locator_checked",
        relation="background",
    )
    def unavailability(self, t: float) -> float:
        """Return the subsystem's exact point unavailability.

        Args:
            t: Non-negative time.

        Returns:
            ``1 - A_sub(t)``.

        Equation:
            [EQ-SYS-ADAPT-001].

        References:
            [REF-RAUSAND-HOYLAND-2004].

        """
        return self.system.unavailability(_require_time(t))


@dataclass(frozen=True)
class SemiMarkovComponent:
    """A semi-Markov subsystem used as one block of a system.

    ``reliability(t)`` is the probability that the subsystem has not entered
    a down state in ``[0, t]`` and ``availability(t)`` the probability that it
    is up at ``t``; both are solved from the Markov renewal equation of
    :class:`SemiMarkovReliabilityModel`, and complements are solved directly.
    Results are cached per time, and the largest Richardson error estimate
    seen is kept in :attr:`last_error_estimate`.

    Args:
        model: Semi-Markov reliability model of the subsystem.
        steps: Coarse grid steps of the renewal solver.

    Equation:
        [EQ-SYS-SMP-001], [EQ-SYS-ADAPT-001].

    References:
        [REF-LIMNIOS-OPRISAN-2001, Chapter 5], [REF-BARLOW-PROSCHAN-1975].

    """

    model: SemiMarkovReliabilityModel
    steps: int = 256
    _errors: dict[str, float] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _cache: dict[tuple[str, float], float] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    @_source(
        "REF-UNCERTIS-VALIDATION",
        where="docs/references.md#ref-uncertis-validation",
        relation="background",
    )
    def __post_init__(self) -> None:
        """Validate the wrapped model and the step count.

        Raises:
            TypeError: If ``model`` is not a :class:`SemiMarkovReliabilityModel`
                or ``steps`` is not an integer.
            ValueError: If ``steps`` is outside ``[2, 20000]``.

        References:
            Project validation policy [REF-UNCERTIS-VALIDATION].
            No equation is evaluated.

        """
        if not isinstance(self.model, SemiMarkovReliabilityModel):
            raise TypeError("model must be a SemiMarkovReliabilityModel")
        if isinstance(self.steps, bool) or not isinstance(self.steps, int):
            raise TypeError("steps must be an integer")
        if not 2 <= self.steps <= 20_000:
            raise ValueError("steps must lie in [2, 20000]")

    @property
    @_equation("EQ-PROC-SMP-003")
    def last_error_estimate(self) -> float:
        """Return the largest renewal-solver error estimate seen so far.

        References:
            [EQ-PROC-SMP-003]. No further equation is evaluated.

        """
        return max(self._errors.values(), default=0.0)

    @_equation("EQ-SYS-SMP-001")
    @_source("REF-LIMNIOS-OPRISAN-2001", where="Chapter 5", relation="background")
    def _measure(self, key: str, t: float) -> float:
        """Evaluate one measure at ``t`` with caching and error bookkeeping.

        References:
            [EQ-SYS-SMP-001], [REF-LIMNIOS-OPRISAN-2001, Chapter 5].

        """
        time = _require_time(t)
        cached = self._cache.get((key, time))
        if cached is not None:
            return cached
        method = getattr(self.model, key)
        result = method(time, steps=self.steps)
        self._errors[key] = max(self._errors.get(key, 0.0), result.error_estimate)
        value = _clip(result.value)
        self._cache[(key, time)] = value
        return value

    @_equation("EQ-SYS-SMP-001")
    @_source("REF-LIMNIOS-OPRISAN-2001", where="Chapter 5", relation="background")
    def reliability(self, t: float) -> float:
        """Return ``P(no subsystem failure in [0, t])``.

        Args:
            t: Non-negative time.

        Returns:
            Subsystem reliability.

        Equation:
            [EQ-SYS-SMP-001].

        References:
            [REF-LIMNIOS-OPRISAN-2001, Chapter 5].

        """
        return self._measure("reliability", t)

    @_equation("EQ-SYS-SMP-001")
    @_source("REF-LIMNIOS-OPRISAN-2001", where="Chapter 5", relation="background")
    def unreliability(self, t: float) -> float:
        """Return ``1 - reliability(t)`` solved directly.

        Args:
            t: Non-negative time.

        Returns:
            Subsystem unreliability.

        Equation:
            [EQ-SYS-SMP-001].

        References:
            [REF-LIMNIOS-OPRISAN-2001, Chapter 5].

        """
        return self._measure("unreliability", t)

    @_equation("EQ-SYS-SMP-001")
    @_source("REF-LIMNIOS-OPRISAN-2001", where="Chapter 5", relation="background")
    def availability(self, t: float) -> float:
        """Return ``P(subsystem up at t)``.

        Args:
            t: Non-negative time.

        Returns:
            Point availability.

        Equation:
            [EQ-SYS-SMP-001].

        References:
            [REF-LIMNIOS-OPRISAN-2001, Chapter 5].

        """
        return self._measure("availability", t)

    @_equation("EQ-SYS-SMP-001")
    @_source("REF-LIMNIOS-OPRISAN-2001", where="Chapter 5", relation="background")
    def unavailability(self, t: float) -> float:
        """Return ``1 - availability(t)`` solved directly.

        Args:
            t: Non-negative time.

        Returns:
            Point unavailability.

        Equation:
            [EQ-SYS-SMP-001].

        References:
            [REF-LIMNIOS-OPRISAN-2001, Chapter 5].

        """
        return self._measure("unavailability", t)
