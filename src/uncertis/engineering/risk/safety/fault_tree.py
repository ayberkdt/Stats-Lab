"""Static fault trees: minimal cut sets, top-event probability, importance.

A fault tree is built from :class:`BasicEvent` leaves and AND / OR /
k-out-of-n :class:`Gate` nodes. Basic events are assumed statistically
independent; a basic event *name* may appear in several branches (a repeated
or shared event), and every occurrence denotes the same random event.

Quantification:

* ``minimal_cut_sets`` uses the top-down MOCUS expansion followed by Boolean
  absorption.
* ``top_event_probability`` is exact under independence. The default
  ``"shannon"`` method conditions on every repeated event (Shannon
  decomposition) and evaluates the remaining tree bottom-up, which is exact
  because non-repeated events occur once and therefore make sibling subtrees
  independent. ``"inclusion_exclusion"`` sums over unions of minimal cut sets
  and serves as an independent cross-check for small trees.
* ``rare_event_approximation`` and ``min_cut_upper_bound`` are the classical
  cut-set approximations.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_probability
from uncertis.core._checks import nonblank_string as _require_name

GATE_KINDS = ("and", "or", "k_of_n")
_MAX_MOCUS_ROWS = 200_000


@dataclass(frozen=True, slots=True)
class BasicEvent:
    """An independent basic (primary) failure event.

    Args:
        name: Identifier; equal names denote the same event.
        probability: Failure probability in ``[0, 1]``.
        description: Optional meaning.

    References:
        [REF-VESELY-ETAL-1981], [REF-RAUSAND-HOYLAND-2004].

    """

    name: str
    probability: float
    description: str = ""

    @_equation("EQ-PROB-001")
    @_source("REF-KOLMOGOROV-1956", where="Chapter I, Section 2", relation="background")
    def __post_init__(self) -> None:
        """Validate the name and probability.

        Raises:
            TypeError: If a field has an invalid type.
            ValueError: If the name is empty or the probability is invalid.

        References:
            [EQ-PROB-001], [REF-KOLMOGOROV-1956].

        """
        _require_name(self.name, name="name")
        object.__setattr__(
            self,
            "probability",
            require_probability(self.probability, name=f"P({self.name})"),
        )


@dataclass(frozen=True, slots=True)
class Gate:
    """A logic gate combining child events.

    Args:
        name: Gate identifier.
        kind: ``"and"``, ``"or"``, or ``"k_of_n"``.
        inputs: Non-empty child basic events or gates.
        k: Required number of failed inputs for ``"k_of_n"`` gates.
        description: Optional meaning.

    References:
        [REF-VESELY-ETAL-1981], [REF-RAUSAND-HOYLAND-2004].

    """

    name: str
    kind: str
    inputs: tuple[BasicEvent | Gate, ...]
    k: int | None = None
    description: str = ""

    @_source("REF-VESELY-ETAL-1981", where=None, relation="background")
    def __post_init__(self) -> None:
        """Validate the gate type, inputs, and vote threshold.

        Raises:
            TypeError: If an input is not a basic event or gate.
            ValueError: If the kind is unknown, inputs are empty, or ``k`` is
                inconsistent with the kind.

        References:
            [REF-VESELY-ETAL-1981]. No equation is evaluated.

        """
        _require_name(self.name, name="name")
        if self.kind not in GATE_KINDS:
            raise ValueError(f"kind must be one of {GATE_KINDS}")
        inputs = tuple(self.inputs)
        if not inputs:
            raise ValueError("a gate needs at least one input")
        for index, child in enumerate(inputs):
            if not isinstance(child, BasicEvent | Gate):
                raise TypeError(f"inputs[{index}] must be a BasicEvent or Gate")
        object.__setattr__(self, "inputs", inputs)
        if self.kind == "k_of_n":
            if isinstance(self.k, bool) or not isinstance(self.k, int):
                raise ValueError("k_of_n gates need an integer k")
            if not 1 <= self.k <= len(inputs):
                raise ValueError("k must satisfy 1 <= k <= number of inputs")
        elif self.k is not None:
            raise ValueError("k is only valid for k_of_n gates")


@_equation("EQ-RISK-FT-GATE-001")
@_source("REF-VESELY-ETAL-1981", where=None, relation="background")
def and_gate(name: str, *inputs: BasicEvent | Gate) -> Gate:
    """Return a gate that fails when every input fails.

    Args:
        name: Gate identifier.
        *inputs: Child events.

    Returns:
        AND gate.

    Equation:
        [EQ-RISK-FT-GATE-001].

    References:
        [REF-VESELY-ETAL-1981].

    """
    return Gate(name, "and", tuple(inputs))


@_equation("EQ-RISK-FT-GATE-001")
@_source("REF-VESELY-ETAL-1981", where=None, relation="background")
def or_gate(name: str, *inputs: BasicEvent | Gate) -> Gate:
    """Return a gate that fails when at least one input fails.

    Args:
        name: Gate identifier.
        *inputs: Child events.

    Returns:
        OR gate.

    Equation:
        [EQ-RISK-FT-GATE-001].

    References:
        [REF-VESELY-ETAL-1981].

    """
    return Gate(name, "or", tuple(inputs))


@_equation("EQ-RISK-FT-GATE-001")
@_source(
    "REF-RAUSAND-HOYLAND-2004",
    where="Section 3.10.7, Eq. (3.5)",
    review="locator_checked",
    relation="background",
)
def k_of_n_gate(name: str, k: int, *inputs: BasicEvent | Gate) -> Gate:
    """Return a voting gate that fails when at least ``k`` inputs fail.

    Args:
        name: Gate identifier.
        k: Vote threshold, ``1 <= k <= len(inputs)``.
        *inputs: Child events.

    Returns:
        k-out-of-n gate.

    Equation:
        [EQ-RISK-FT-GATE-001].

    References:
        [REF-RAUSAND-HOYLAND-2004].

    """
    return Gate(name, "k_of_n", tuple(inputs), k)


@_equation("EQ-RISK-FT-GATE-001")
@_source(
    "REF-RAUSAND-HOYLAND-2004",
    where="Section 3.10.7, Eq. (3.5)",
    review="locator_checked",
    relation="background",
)
def _at_least_k(probabilities: Iterable[float], k: int) -> float:
    """Return ``P(at least k of independent events occur)``.

    Args:
        probabilities: Independent event probabilities.
        k: Threshold count.

    Returns:
        Poisson-binomial upper-tail probability by dynamic programming.

    References:
        [EQ-RISK-FT-GATE-001], [REF-RAUSAND-HOYLAND-2004].

    """
    distribution = [1.0]
    for p in probabilities:
        updated = [0.0] * (len(distribution) + 1)
        for count, mass in enumerate(distribution):
            updated[count] += mass * (1.0 - p)
            updated[count + 1] += mass * p
        distribution = updated
    return min(1.0, math.fsum(distribution[k:]))


@_equation("EQ-RISK-FT-GATE-001")
@_source("REF-VESELY-ETAL-1981", where=None, relation="background")
def _gate_probability(
    node: BasicEvent | Gate, probabilities: Mapping[str, float]
) -> float:
    """Evaluate a node bottom-up assuming independent children.

    Args:
        node: Tree node.
        probabilities: Event-name probabilities (repeated events fixed to
            zero or one by the caller).

    Returns:
        Node failure probability.

    References:
        [EQ-RISK-FT-GATE-001], [REF-VESELY-ETAL-1981].

    """
    if isinstance(node, BasicEvent):
        return probabilities[node.name]
    children = [_gate_probability(child, probabilities) for child in node.inputs]
    if node.kind == "and":
        return math.prod(children)
    if node.kind == "or":
        return _independent_union(children)
    assert node.k is not None
    return _at_least_k(children, node.k)


@_equation("EQ-RISK-FT-GATE-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.expm1, math.fsum",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
@_source("REF-VESELY-ETAL-1981", where=None, relation="background")
def _independent_union(probabilities: Iterable[float]) -> float:
    """Return ``1 - prod(1 - p_i)`` without cancellation for rare events.

    Computed as ``-expm1(sum log1p(-p_i))``; any certain event gives one.

    Args:
        probabilities: Probabilities of independent events.

    Returns:
        Probability that at least one event occurs.

    Equation:
        [EQ-RISK-FT-GATE-001].

    References:
        [REF-VESELY-ETAL-1981], [REF-PYTHON-MATH].

    """
    values = list(probabilities)
    if any(value >= 1.0 for value in values):
        return 1.0
    return -math.expm1(math.fsum(math.log1p(-value) for value in values))


@dataclass(frozen=True, slots=True)
class ImportanceMeasures:
    """Component importance measures of one basic event.

    Args:
        event: Basic-event name.
        probability: Event probability used in the evaluation.
        birnbaum: ``Q(1_i) - Q(0_i)``.
        fussell_vesely: ``P(union of minimal cut sets containing i) / Q``.
        risk_achievement_worth: ``Q(1_i) / Q``.
        risk_reduction_worth: ``Q / Q(0_i)`` (``inf`` if ``Q(0_i) = 0``).

    References:
        [REF-BIRNBAUM-1969], [REF-RAUSAND-HOYLAND-2004].

    """

    event: str
    probability: float
    birnbaum: float
    fussell_vesely: float
    risk_achievement_worth: float
    risk_reduction_worth: float


@dataclass(frozen=True)
class FaultTree:
    """A static coherent fault tree with independent basic events.

    Args:
        top: Top-event gate.
        max_repeated_events: Largest number of repeated events conditioned on
            by Shannon decomposition (cost grows as ``2^r``).

    References:
        [REF-VESELY-ETAL-1981], [REF-RAUSAND-HOYLAND-2004].

    """

    top: Gate
    max_repeated_events: int = 16
    _events: Mapping[str, BasicEvent] = field(init=False, repr=False, compare=False)
    _repeated: tuple[str, ...] = field(init=False, repr=False, compare=False)
    _cut_sets: tuple[frozenset[str], ...] = field(init=False, repr=False, compare=False)

    @_equation("EQ-RISK-FT-MOCUS-001")
    @_source("REF-VESELY-ETAL-1981", where=None, relation="background")
    def __post_init__(self) -> None:
        """Index events, detect repeated events, and compute cut sets.

        Raises:
            TypeError: If ``top`` is not a gate.
            ValueError: If one name denotes different events or gates, or a
                name is used for both a gate and a basic event.

        Equation:
            [EQ-RISK-FT-MOCUS-001].

        References:
            [REF-VESELY-ETAL-1981]. No probability is evaluated.

        """
        if not isinstance(self.top, Gate):
            raise TypeError("top must be a Gate")
        if (
            isinstance(self.max_repeated_events, bool)
            or not isinstance(self.max_repeated_events, int)
            or self.max_repeated_events < 0
        ):
            raise ValueError("max_repeated_events must be a non-negative integer")
        events: dict[str, BasicEvent] = {}
        gates: dict[str, Gate] = {}
        occurrences: dict[str, int] = {}
        stack: list[BasicEvent | Gate] = [self.top]
        while stack:
            node = stack.pop()
            if isinstance(node, BasicEvent):
                if node.name in gates:
                    raise ValueError(f"name {node.name!r} is both a gate and an event")
                known = events.setdefault(node.name, node)
                if known.probability != node.probability:
                    raise ValueError(
                        f"basic event {node.name!r} has conflicting probabilities"
                    )
                occurrences[node.name] = occurrences.get(node.name, 0) + 1
                continue
            if node.name in events:
                raise ValueError(f"name {node.name!r} is both a gate and an event")
            known_gate = gates.setdefault(node.name, node)
            if known_gate != node:
                raise ValueError(f"gate name {node.name!r} has conflicting definitions")
            stack.extend(node.inputs)
        object.__setattr__(
            self, "_events", MappingProxyType(dict(sorted(events.items())))
        )
        object.__setattr__(
            self,
            "_repeated",
            tuple(sorted(name for name, count in occurrences.items() if count > 1)),
        )
        object.__setattr__(self, "_cut_sets", _mocus(self.top))

    @property
    @_source("REF-VESELY-ETAL-1981", where=None, relation="background")
    def basic_events(self) -> Mapping[str, BasicEvent]:
        """Return the read-only name-to-event index.

        References:
            [REF-VESELY-ETAL-1981].

        """
        return self._events

    @property
    @_source(
        "REF-RAUSAND-HOYLAND-2004",
        where="Sections 3.6.4 and 3.6.5, pp. 103–105",
        review="locator_checked",
        relation="background",
    )
    def repeated_events(self) -> tuple[str, ...]:
        """Return names of basic events occurring more than once.

        References:
            [REF-RAUSAND-HOYLAND-2004].

        """
        return self._repeated

    @property
    @_equation("EQ-RISK-FT-MOCUS-001")
    @_source(
        "REF-RAUSAND-HOYLAND-2004",
        where="Sections 3.6.4 and 3.6.5, pp. 103–105",
        review="locator_checked",
        relation="background",
    )
    @_source("REF-VESELY-ETAL-1981", where=None, relation="background")
    def minimal_cut_sets(self) -> tuple[frozenset[str], ...]:
        """Return minimal cut sets sorted by order, then by names.

        Equation:
            [EQ-RISK-FT-MOCUS-001].

        References:
            [REF-VESELY-ETAL-1981], [REF-RAUSAND-HOYLAND-2004].

        """
        return self._cut_sets

    @_equation("EQ-PROB-001")
    @_source("REF-KOLMOGOROV-1956", where="Chapter I, Section 2", relation="background")
    def _probabilities(self, overrides: Mapping[str, float] | None) -> dict[str, float]:
        """Merge validated probability overrides into the event table.

        Args:
            overrides: Optional event-name probabilities.

        Returns:
            Complete event probability table.

        Raises:
            KeyError: If an override names an unknown event.

        References:
            [EQ-PROB-001], [REF-KOLMOGOROV-1956].

        """
        table = {name: event.probability for name, event in self._events.items()}
        for name, value in (overrides or {}).items():
            if name not in table:
                raise KeyError(f"unknown basic event {name!r}")
            table[name] = require_probability(value, name=f"P({name})")
        return table

    @_equation("EQ-RISK-FT-GATE-001")
    @_equation("EQ-RISK-FT-IE-001")
    @_equation("EQ-RISK-FT-SHANNON-001")
    @_source(
        "REF-RAUSAND-HOYLAND-2004",
        where="Section 4.5.2 (pivotal decomposition)",
        review="locator_checked",
        relation="background",
    )
    @_source("REF-VESELY-ETAL-1981", where=None, relation="background")
    def top_event_probability(
        self,
        probabilities: Mapping[str, float] | None = None,
        *,
        method: str = "shannon",
    ) -> float:
        """Return the exact top-event probability under independence.

        Args:
            probabilities: Optional overrides of basic-event probabilities.
            method: ``"shannon"`` (condition on repeated events) or
                ``"inclusion_exclusion"`` over minimal cut sets.

        Returns:
            ``P(top)``.

        Raises:
            ValueError: If the method is unknown or its size guard is
                exceeded.

        Equation:
            [EQ-RISK-FT-SHANNON-001], [EQ-RISK-FT-IE-001],
            [EQ-RISK-FT-GATE-001].

        References:
            [REF-RAUSAND-HOYLAND-2004], [REF-VESELY-ETAL-1981].

        """
        table = self._probabilities(probabilities)
        if method == "shannon":
            return _shannon(self.top, table, self._repeated, self.max_repeated_events)
        if method == "inclusion_exclusion":
            return _inclusion_exclusion(self._cut_sets, table)
        raise ValueError("method must be 'shannon' or 'inclusion_exclusion'")

    @_equation("EQ-RISK-FT-BOUND-001")
    @_source("REF-VESELY-ETAL-1981", where=None, relation="background")
    def cut_set_probability(
        self,
        cut_set: Iterable[str],
        probabilities: Mapping[str, float] | None = None,
    ) -> float:
        """Return ``P(C) = prod_{i in C} p_i`` for one cut set.

        Args:
            cut_set: Basic-event names.
            probabilities: Optional overrides.

        Returns:
            Cut-set probability.

        Raises:
            KeyError: If a name is unknown.

        Equation:
            [EQ-RISK-FT-BOUND-001].

        References:
            [REF-VESELY-ETAL-1981].

        """
        table = self._probabilities(probabilities)
        return math.prod(table[name] for name in cut_set)

    @_equation("EQ-RISK-FT-BOUND-001")
    @_source(
        "REF-RAUSAND-HOYLAND-2004",
        where="Eqs. (4.61)–(4.62), pp. 171–172",
        review="locator_checked",
        relation="background",
    )
    @_source("REF-VESELY-ETAL-1981", where=None, relation="background")
    def rare_event_approximation(
        self, probabilities: Mapping[str, float] | None = None
    ) -> float:
        """Return ``sum_j P(C_j)`` over minimal cut sets (an upper bound).

        Args:
            probabilities: Optional overrides.

        Returns:
            Rare-event approximation (may exceed one).

        Equation:
            [EQ-RISK-FT-BOUND-001].

        References:
            [REF-VESELY-ETAL-1981], [REF-RAUSAND-HOYLAND-2004].

        """
        table = self._probabilities(probabilities)
        return math.fsum(
            math.prod(table[name] for name in cut) for cut in self._cut_sets
        )

    @_equation("EQ-RISK-FT-BOUND-001")
    @_source(
        "REF-RAUSAND-HOYLAND-2004",
        where="Eq. (4.63), p. 171",
        review="locator_checked",
        relation="background",
    )
    @_scientific_method(
        "uncertis.fault_tree.min_cut_upper_bound",
        operation="engineering.risk.top_event_upper_bound",
    )
    def min_cut_upper_bound(
        self, probabilities: Mapping[str, float] | None = None
    ) -> float:
        """Return ``1 - prod_j (1 - P(C_j))``, an upper bound for coherent trees.

        Args:
            probabilities: Optional overrides.

        Returns:
            Min-cut upper bound.

        Equation:
            [EQ-RISK-FT-BOUND-001].

        References:
            [REF-RAUSAND-HOYLAND-2004].

        """
        table = self._probabilities(probabilities)
        return _independent_union(
            math.prod(table[name] for name in cut) for cut in self._cut_sets
        )

    @_equation("EQ-RISK-FT-IMP-001")
    @_source("REF-BIRNBAUM-1969", where=None, relation="background")
    @_source("REF-RAUSAND-HOYLAND-2004", where=None, relation="background")
    def importance(
        self, probabilities: Mapping[str, float] | None = None
    ) -> Mapping[str, ImportanceMeasures]:
        """Return Birnbaum, Fussell-Vesely, RAW, and RRW for every event.

        Fussell-Vesely uses its cut-set definition, the probability that at
        least one minimal cut set containing the event occurs, divided by
        ``Q``; that union probability is evaluated exactly.

        Args:
            probabilities: Optional overrides.

        Returns:
            Read-only event-name mapping to importance measures. Ratios with a
            zero denominator are ``inf`` (positive numerator) or ``nan``.

        Raises:
            ValueError: If the repeated-event guard is exceeded by the tree or
                by the events shared among cut sets containing one event.

        Equation:
            [EQ-RISK-FT-IMP-001].

        References:
            [REF-BIRNBAUM-1969], [REF-RAUSAND-HOYLAND-2004].

        """
        table = self._probabilities(probabilities)
        q = self.top_event_probability(table)
        result: dict[str, ImportanceMeasures] = {}
        for name in self._events:
            q_one = self.top_event_probability({**table, name: 1.0})
            q_zero = self.top_event_probability({**table, name: 0.0})
            containing = tuple(cut for cut in self._cut_sets if name in cut)
            union = _union_probability(containing, table, self.max_repeated_events)
            result[name] = ImportanceMeasures(
                name,
                table[name],
                q_one - q_zero,
                _ratio(union, q),
                _ratio(q_one, q),
                _ratio(q, q_zero),
            )
        return MappingProxyType(result)


@_equation("EQ-RISK-FT-IMP-001")
@_source("REF-RAUSAND-HOYLAND-2004", where=None, relation="background")
def _ratio(numerator: float, denominator: float) -> float:
    """Return a ratio with explicit infinite and undefined cases.

    Args:
        numerator: Non-negative numerator.
        denominator: Non-negative denominator.

    Returns:
        ``numerator / denominator``; ``inf`` or ``nan`` when the denominator
        is zero.

    References:
        [EQ-RISK-FT-IMP-001], [REF-RAUSAND-HOYLAND-2004].

    """
    if denominator > 0.0:
        return numerator / denominator
    return math.inf if numerator > 0.0 else math.nan


@_equation("EQ-RISK-FT-MOCUS-001")
@_source(
    "REF-RAUSAND-HOYLAND-2004",
    where="Sections 3.6.4 and 3.6.5, pp. 103–105",
    review="locator_checked",
    relation="background",
)
@_source("REF-VESELY-ETAL-1981", where=None, relation="background")
def _mocus(top: Gate) -> tuple[frozenset[str], ...]:
    """Return minimal cut sets by Boolean expansion with absorption.

    Cut-set families are built bottom-up (OR = union, AND = pairwise
    product, k-out-of-n = union of products) and minimized at every gate,
    so repeated sub-structures never multiply rows; the result equals the
    minimal cut sets of the top-down MOCUS procedure.

    Args:
        top: Top gate.

    Returns:
        Minimal cut sets sorted by order and names.

    Raises:
        ValueError: If the expansion exceeds the internal row guard.

    References:
        [EQ-RISK-FT-MOCUS-001], [REF-VESELY-ETAL-1981],
        [REF-RAUSAND-HOYLAND-2004].

    """
    memo: dict[str, frozenset[frozenset[str]]] = {}

    def minimize(family: Iterable[frozenset[str]]) -> frozenset[frozenset[str]]:
        """Remove non-minimal sets (absorption ``A + A B = A``).

        References:
            [EQ-RISK-FT-MOCUS-001], [REF-RAUSAND-HOYLAND-2004].

        """
        kept: list[frozenset[str]] = []
        for candidate in sorted(set(family), key=len):
            if not any(other <= candidate for other in kept):
                kept.append(candidate)
        if len(kept) > _MAX_MOCUS_ROWS:
            raise ValueError("MOCUS expansion exceeded the row guard")
        return frozenset(kept)

    def product(
        left: frozenset[frozenset[str]], right: frozenset[frozenset[str]]
    ) -> frozenset[frozenset[str]]:
        """Return the minimized AND-combination of two cut-set families.

        References:
            [EQ-RISK-FT-MOCUS-001], [REF-VESELY-ETAL-1981].

        """
        return minimize(a | b for a in left for b in right)

    def cuts(node: BasicEvent | Gate) -> frozenset[frozenset[str]]:
        """Return the minimal cut sets of one node, memoized by gate name.

        References:
            [EQ-RISK-FT-MOCUS-001], [REF-VESELY-ETAL-1981].

        """
        if isinstance(node, BasicEvent):
            return frozenset({frozenset({node.name})})
        if node.name in memo:
            return memo[node.name]
        families = [cuts(child) for child in node.inputs]
        if node.kind == "or":
            result = minimize(cut for family in families for cut in family)
        elif node.kind == "and":
            result = families[0]
            for family in families[1:]:
                result = product(result, family)
        else:
            assert node.k is not None
            combined: list[frozenset[str]] = []
            for combination in itertools.combinations(families, node.k):
                partial = combination[0]
                for family in combination[1:]:
                    partial = product(partial, family)
                combined.extend(partial)
            result = minimize(combined)
        memo[node.name] = result
        return result

    found = set(cuts(top))
    ordered = sorted(found, key=lambda cut: (len(cut), sorted(cut)))
    minimal: list[frozenset[str]] = []
    for cut in ordered:
        if not any(kept <= cut for kept in minimal):
            minimal.append(cut)
    return tuple(minimal)


@_equation("EQ-RISK-FT-SHANNON-001")
@_source(
    "REF-RAUSAND-HOYLAND-2004",
    where="Section 4.5.2 (pivotal decomposition)",
    review="locator_checked",
    relation="background",
)
def _shannon(
    top: Gate,
    table: Mapping[str, float],
    repeated: tuple[str, ...],
    limit: int,
) -> float:
    """Condition on repeated events and evaluate the tree bottom-up.

    Args:
        top: Top gate.
        table: Event probabilities.
        repeated: Repeated event names.
        limit: Maximum number of repeated events.

    Returns:
        Exact top probability under independence.

    Raises:
        ValueError: If more repeated events than ``limit`` exist.

    References:
        [EQ-RISK-FT-SHANNON-001], [REF-RAUSAND-HOYLAND-2004].

    """
    if len(repeated) > limit:
        raise ValueError(
            f"{len(repeated)} repeated events exceed max_repeated_events={limit}"
        )
    total: list[float] = []
    for states in itertools.product((0, 1), repeat=len(repeated)):
        weight = 1.0
        conditioned = dict(table)
        for name, state in zip(repeated, states, strict=True):
            weight *= table[name] if state else 1.0 - table[name]
            conditioned[name] = float(state)
        if weight == 0.0:
            continue
        total.append(weight * _gate_probability(top, conditioned))
    return min(1.0, max(0.0, math.fsum(total)))


@_equation("EQ-RISK-FT-SHANNON-001")
@_source(
    "REF-RAUSAND-HOYLAND-2004",
    where="Eq. (4.57), pp. 170–172",
    review="locator_checked",
    relation="background",
)
def _union_probability(
    cut_sets: tuple[frozenset[str], ...], table: Mapping[str, float], limit: int
) -> float:
    """Return the exact probability that at least one cut set occurs.

    Args:
        cut_sets: Cut sets of basic-event names.
        table: Event probabilities.
        limit: Maximum number of events shared between cut sets.

    Returns:
        Union probability (zero for an empty collection).

    References:
        [EQ-RISK-FT-SHANNON-001], [REF-RAUSAND-HOYLAND-2004].

    """
    if not cut_sets:
        return 0.0
    tree = FaultTree(
        or_gate(
            "__union__",
            *(
                and_gate(
                    f"__cut_{index}__",
                    *(BasicEvent(name, table[name]) for name in sorted(cut)),
                )
                for index, cut in enumerate(cut_sets)
            ),
        ),
        max_repeated_events=limit,
    )
    return tree.top_event_probability()


@_equation("EQ-RISK-FT-IE-001")
@_source(
    "REF-RAUSAND-HOYLAND-2004",
    where="Eq. (4.57), pp. 170–172",
    review="locator_checked",
    relation="background",
)
def _inclusion_exclusion(
    cut_sets: tuple[frozenset[str], ...],
    table: Mapping[str, float],
    *,
    max_cut_sets: int = 15,
) -> float:
    """Return ``P(union C_j)`` by inclusion-exclusion over cut sets.

    Args:
        cut_sets: Minimal cut sets.
        table: Event probabilities.
        max_cut_sets: Guard on the ``2^m - 1`` term count.

    Returns:
        Exact union probability under independence.

    Raises:
        ValueError: If there are more cut sets than the guard allows.

    References:
        [EQ-RISK-FT-IE-001], [REF-RAUSAND-HOYLAND-2004].

    """
    if len(cut_sets) > max_cut_sets:
        raise ValueError(
            f"{len(cut_sets)} cut sets exceed the inclusion-exclusion guard "
            f"of {max_cut_sets}"
        )
    terms: list[float] = []
    for order in range(1, len(cut_sets) + 1):
        sign = 1.0 if order % 2 else -1.0
        for combination in itertools.combinations(cut_sets, order):
            union = frozenset().union(*combination)
            terms.append(sign * math.prod(table[name] for name in union))
    return min(1.0, max(0.0, math.fsum(terms)))
