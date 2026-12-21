"""Common campaign report and preregistration record for statistical targets.

An integrated study (a campaign) is only auditable when its report says, in
one fixed shape, what the problem was, what was assumed, which derivative
provider, backend, optimizer and linear solver were used, which model and
mesh version, how the random streams descend from a root seed, what budgets
were spent, how numerical failures were handled, how the objective moved,
what residual or KKT evidence the final point carries, how the result is to
be validated and what is still open. This module holds that shape as plain
data:

- :class:`CampaignReport`: the report record, with a canonical JSON form
  (shared with :mod:`uncertis.core.evidence_records`), a SHA-256
  digest, a human-readable Markdown rendering and a schema check
  (:func:`validate_campaign_report`).
- :class:`Preregistration`: the hypothesis, estimator, sample size rule,
  stopping rule and decision rule of a statistical target, written and
  digested before the run. A report that claims a statistical target carries
  the digest and the time at which its run started (``run_started_at``,
  required whenever a digest is cited); :func:`check_preregistration`
  refuses a report whose digest is missing, whose record is not supplied,
  whose record has changed, or whose record was registered after
  ``run_started_at``, or whose computable sample size rule (see below) gives
  another size than the one the record declares. The order is always checked
  when a digest is cited: there is no path that skips it.
- :func:`campaign_report_from_stored`: an adapter that builds the report
  from the stored JSON of a study under ``benchmarks/results/`` without
  touching the study code. The four integrated cases B1 to B4 store their
  results with the same field names but different value shapes (text or a
  list where another case stores a mapping). The adapter wraps such a
  section as ``{"description": text}`` or ``{"items": list}`` and records
  every wrapped section in ``source["wrapped_sections"]``. The stored schema
  version is kept as text in ``source["schema_version"]`` and is not
  normalized (``"1.0"`` stays ``"1.0"``). A stored top-level key outside the
  schema is never dropped: ``environment`` goes to ``provenance`` and any
  other key to ``extra``.

A sample size rule can be carried as data (``parameters["sample_size_computation"]``):
a normal-theory half-width rule for a mean, an exact Clopper-Pearson rule
for a proportion and the zero-failure rule; :func:`evaluate_sample_size_rule`
computes the size and :func:`check_preregistration` compares it with the
declared one. Changing the rule changes the digest. The rules are computed
here, not imported, because this module sits below the packages that hold
the distribution code (ADR-0460).

The record states what was reported. It does not decide that a result is
correct, and a digest proves only that a text is unchanged, not that it was
written before the run: the order is checked only through the two time
stamps the caller supplies, and both are required.

Only data is stored: no callable, no pickle. Experimental (unreleased;
ADR-0450).

References:
    [REF-NIST-FIPS-180-4]. Equation [EQ-MEAS-OBS-005].

"""

from __future__ import annotations

import json
import math
import re
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._scalar import zero_failure_size
from uncertis.core.evidence_records import canonical_json, sha256_digest

__all__ = [
    "CAMPAIGN_REPORT_KIND",
    "CAMPAIGN_REPORT_REQUIRED_SECTIONS",
    "CAMPAIGN_REPORT_VERSION",
    "SAMPLE_SIZE_RULE_KEY",
    "CampaignReport",
    "CampaignReportError",
    "Preregistration",
    "PreregistrationCheck",
    "PreregistrationError",
    "campaign_report_from_stored",
    "check_preregistration",
    "evaluate_sample_size_rule",
    "load_stored_campaign_report",
    "validate_campaign_report",
]

CAMPAIGN_REPORT_KIND = "CampaignReport"
"""Kind written into every canonical report."""

CAMPAIGN_REPORT_VERSION = 1
"""Schema version of the report and of the preregistration record."""

_MAPPING_SECTIONS = (
    "problem_definition",
    "units",
    "derivative_provider",
    "backend",
    "optimizer_settings",
    "linear_solver_settings",
    "model_and_mesh_version",
    "seed_lineage",
    "budgets",
    "failure_handling",
    "residual_evidence",
    "validation_plan",
    "studies",
    "timing_seconds",
    "provenance",
    "extra",
)
_LIST_SECTIONS = ("assumptions", "unresolved_findings")
CAMPAIGN_REPORT_REQUIRED_SECTIONS = (
    _MAPPING_SECTIONS + _LIST_SECTIONS + ("objective_history",)
)
"""Names of the sections every report carries (possibly with little in them)."""

_FIELD_NAMES = frozenset(
    {
        "case_id",
        "title",
        "command",
        "profile",
        "assumptions",
        "unresolved_findings",
        "objective_history",
        "source",
        "claims_statistical_target",
        "preregistration_digest",
        "run_started_at",
        *_MAPPING_SECTIONS,
    }
)

_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")

# Stored name of a section -> its name in the report.
_STORED_RENAMES = {"kkt_or_residual_evidence": "residual_evidence"}


class CampaignReportError(ValueError):
    """A report or its source does not satisfy the schema.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """


class PreregistrationError(CampaignReportError):
    """A report is refused because its preregistration cannot be relied on.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """


@_equation("EQ-MEAS-OBS-005")
def _text(value: object, name: str, *, keep: bool = False) -> str:
    """Return a nonempty text value.

    Args:
        value: The candidate.
        name: Field name for the message.
        keep: Return the text as written instead of stripped.

    Returns:
        The text, stripped unless ``keep`` is true.

    Raises:
        CampaignReportError: If the value is not nonempty text.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    if not isinstance(value, str) or not value.strip():
        raise CampaignReportError(f"{name} must be nonempty text")
    return value if keep else value.strip()


@_equation("EQ-MEAS-OBS-005")
def _plain(value: object, name: str) -> Any:
    """Return JSON-plain data equal to ``value`` (tuples become lists).

    Args:
        value: Nested mappings with text keys, sequences, text, numbers,
            booleans and ``None``.
        name: Field name for the message.

    Returns:
        A deep copy made of dictionaries, lists and scalars.

    Raises:
        CampaignReportError: If the value is not plain data or holds a
            non-finite number.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    try:
        return json.loads(canonical_json(value))
    except (TypeError, ValueError) as error:
        raise CampaignReportError(
            f"{name} is not plain finite data: {error}"
        ) from error


@_equation("EQ-MEAS-OBS-005")
def _moment(value: str, name: str) -> datetime:
    """Parse an ISO 8601 time stamp that names its time zone.

    Args:
        value: The text, for example ``"2026-12-05T09:30:00+00:00"``.
        name: Field name for the message.

    Returns:
        The aware time.

    Raises:
        CampaignReportError: If the text is not ISO 8601 or has no offset.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    try:
        moment = datetime.fromisoformat(_text(value, name, keep=True))
    except ValueError as error:
        raise CampaignReportError(f"{name} is not an ISO 8601 time: {error}") from error
    if moment.tzinfo is None:
        raise CampaignReportError(f"{name} must name its time zone (offset or Z)")
    return moment


SAMPLE_SIZE_RULE_KEY = "sample_size_computation"
"""Key of ``Preregistration.parameters`` that holds a computable rule."""

_RULE_KINDS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "mean_half_width": (frozenset({"sigma", "half_width", "level"}), frozenset()),
    "proportion_clopper_pearson": (
        frozenset({"half_width", "level", "sides", "planning"}),
        frozenset({"max_n"}),
    ),
    "zero_failure": (frozenset({"confidence", "violation_level"}), frozenset()),
}
_DEFAULT_MAX_N = 5000
_LOG_FACTORIAL: list[float] = [0.0]
_LOG_FACTORIAL_LOCK = threading.Lock()


@_equation("EQ-MEAS-OBS-005")
def _rule_real(spec: Mapping[str, Any], name: str, *, low: float, high: float) -> float:
    """Return a real field of a rule, strictly inside ``(low, high)``.

    Args:
        spec: The rule.
        name: Field name.
        low: Exclusive lower limit (``0`` for a positive number).
        high: Exclusive upper limit (``inf`` for no limit).

    Returns:
        The value as a float.

    Raises:
        CampaignReportError: If the field is missing, not a real number, or
            outside the interval.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    value = spec.get(name)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not low < value < high
    ):
        raise CampaignReportError(
            f"{SAMPLE_SIZE_RULE_KEY}.{name} must be a number in ({low}, {high})"
        )
    return float(value)


@_equation("EQ-MEAS-OBS-005")
def _validate_sample_size_rule(rule: object) -> dict[str, Any]:
    """Check the structure of a computable sample size rule.

    The rule is a mapping with ``kind``, the declared size ``n`` and the
    inputs of its kind (see :func:`evaluate_sample_size_rule`). Nothing is
    evaluated here, so a record can be built cheaply; evaluation happens in
    :func:`check_preregistration`.

    Args:
        rule: The candidate rule.

    Returns:
        A plain copy of the rule.

    Raises:
        CampaignReportError: If the kind is unknown, a field is missing,
            unknown or out of range, or ``n`` is not a positive integer.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    if not isinstance(rule, Mapping):
        raise CampaignReportError(f"{SAMPLE_SIZE_RULE_KEY} must be a mapping")
    spec: dict[str, Any] = _plain(rule, SAMPLE_SIZE_RULE_KEY)
    kind = spec.get("kind")
    if kind not in _RULE_KINDS:
        raise CampaignReportError(
            f"{SAMPLE_SIZE_RULE_KEY}.kind must be one of {sorted(_RULE_KINDS)}"
        )
    required, optional = _RULE_KINDS[kind]
    declared = spec.get("n")
    if isinstance(declared, bool) or not isinstance(declared, int) or declared < 1:
        raise CampaignReportError(
            f"{SAMPLE_SIZE_RULE_KEY}.n must be a positive integer"
        )
    unknown = set(spec) - required - optional - {"kind", "n"}
    if unknown:
        raise CampaignReportError(
            f"{SAMPLE_SIZE_RULE_KEY} has unknown fields {sorted(unknown)}"
        )
    missing = required - set(spec)
    if missing:
        raise CampaignReportError(
            f"{SAMPLE_SIZE_RULE_KEY} lacks fields {sorted(missing)}"
        )
    inf = float("inf")
    if kind == "mean_half_width":
        _rule_real(spec, "sigma", low=0.0, high=inf)
        _rule_real(spec, "half_width", low=0.0, high=inf)
        _rule_real(spec, "level", low=0.0, high=1.0)
    elif kind == "zero_failure":
        _rule_real(spec, "confidence", low=0.0, high=1.0)
        _rule_real(spec, "violation_level", low=0.0, high=1.0)
    else:
        _rule_real(spec, "half_width", low=0.0, high=1.0)
        _rule_real(spec, "level", low=0.0, high=1.0)
        sides = spec["sides"]
        if isinstance(sides, bool) or not isinstance(sides, int) or sides not in (1, 2):
            raise CampaignReportError(f"{SAMPLE_SIZE_RULE_KEY}.sides must be 1 or 2")
        planning = spec["planning"]
        if planning != "worst":
            if (
                isinstance(planning, bool)
                or not isinstance(planning, (int, float))
                or not 0.0 <= planning <= 1.0
            ):
                raise CampaignReportError(
                    f"{SAMPLE_SIZE_RULE_KEY}.planning must be 'worst' or a "
                    "proportion in [0, 1]"
                )
        if "max_n" in spec:
            cap = spec["max_n"]
            if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
                raise CampaignReportError(
                    f"{SAMPLE_SIZE_RULE_KEY}.max_n must be a positive integer"
                )
    return spec


@_equation("EQ-INF-CI-CP-002")
def _log_factorial(n: int) -> list[float]:
    """Return the table of ``log(k!)`` for ``k = 0..n`` (cached, grown on demand).

    Args:
        n: Largest argument needed.

    Returns:
        The shared table; it may be longer than ``n + 1``.

    References:
        [EQ-INF-CI-CP-002]. No new equation.

    """
    table = _LOG_FACTORIAL
    if len(table) <= n:
        with _LOG_FACTORIAL_LOCK:
            while len(table) <= n:
                table.append(table[-1] + math.log(len(table)))
    return table


@_equation("EQ-INF-CI-CP-002")
def _binomial_cdf(n: int, k: int, p: float) -> float:
    """Return ``P(X <= k)`` for ``X ~ Binomial(n, p)`` by direct summation.

    The shorter side of the distribution is summed (the complement is used
    when ``k`` is above ``n / 2``), with the terms formed in log space.

    Args:
        n: Number of trials.
        k: Count.
        p: Success probability in ``[0, 1]``.

    Returns:
        The cumulative probability.

    References:
        [EQ-INF-CI-CP-002]. No new equation.

    """
    if k < 0:
        return 0.0
    if k >= n or p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    table = _log_factorial(n)
    log_p = math.log(p)
    log_q = math.log1p(-p)

    def term(j: int) -> float:
        """Return ``P(X = j)``.

        References:
            [EQ-INF-CI-CP-002]. No new equation.

        """
        return math.exp(
            table[n] - table[j] - table[n - j] + j * log_p + (n - j) * log_q
        )

    if k <= n // 2:
        return min(1.0, math.fsum(term(j) for j in range(k + 1)))
    return max(0.0, 1.0 - math.fsum(term(j) for j in range(k + 1, n + 1)))


@_equation("EQ-INF-CI-CP-002")
def _proportion_rule_met(
    n: int, x: int, level: float, sides: int, half_width: float
) -> bool:
    """Return whether the Clopper-Pearson limits at ``x`` of ``n`` meet ``h``.

    With the upper limit ``U`` solving ``P(X <= x; U) = a`` and the lower
    limit ``L`` solving ``P(X >= x; L) = a`` (``a`` is ``1 - level`` for one
    side and ``(1 - level) / 2`` for two), the margins are ``U - x/n`` and
    ``x/n - L``. Because ``P(X <= x; p)`` decreases in ``p`` and
    ``P(X >= x; p)`` increases, ``U <= x/n + h`` holds exactly when
    ``P(X <= x; x/n + h) <= a`` and ``L >= x/n - h`` exactly when
    ``P(X >= x; x/n - h) <= a``: no root is searched.

    Args:
        n: Number of trials.
        x: Number of successes.
        level: Confidence level.
        sides: ``1`` (the upper margin only) or ``2`` (both margins).
        half_width: The target ``h``.

    Returns:
        Whether every margin is at most ``h``.

    References:
        [EQ-INF-CI-CP-002]. Derived here (ADR-0460).

    """
    tail = (1.0 - level) / (2.0 if sides == 2 else 1.0)
    if x < n:
        upper = x / n + half_width
        if upper < 1.0 and _binomial_cdf(n, x, upper) > tail:
            return False
    if sides == 2 and x >= 1:
        lower = x / n - half_width
        if lower > 0.0 and 1.0 - _binomial_cdf(n, x - 1, lower) > tail:
            return False
    return True


@_equation("EQ-INF-CI-CP-001")
@_equation("EQ-INF-CI-CP-002")
def _proportion_size(spec: Mapping[str, Any]) -> int:
    """Return the smallest ``n`` whose Clopper-Pearson margins meet the target.

    Args:
        spec: A validated ``proportion_clopper_pearson`` rule.

    Returns:
        The smallest ``n`` (searched from 1 upward; the margin is not
        monotone in ``n``, so this is the first size that meets the target,
        not the start of a run of sizes that all do).

    Raises:
        CampaignReportError: If no ``n`` up to ``max_n`` meets the target.

    References:
        [EQ-INF-CI-CP-001], [EQ-INF-CI-CP-002]. Derived here (ADR-0460).

    """
    level = float(spec["level"])
    sides = int(spec["sides"])
    half_width = float(spec["half_width"])
    planning = spec["planning"]
    cap = int(spec.get("max_n", _DEFAULT_MAX_N))
    for n in range(1, cap + 1):
        if planning == "worst":
            # Both margins swap under x -> n - x, so two sides need half the
            # counts; the middle counts fail first, so they are tried first.
            counts = range(n + 1) if sides == 1 else range(n // 2 + 1)
            order = sorted(counts, key=lambda x: abs(2 * x - n))
        else:
            order = [min(n, math.floor(n * float(planning) + 0.5))]
        if all(_proportion_rule_met(n, x, level, sides, half_width) for x in order):
            return n
    raise CampaignReportError(f"no size up to max_n = {cap} meets the proportion rule")


@_equation("EQ-INF-CI-ZERO-001")
def _zero_failure_size(spec: Mapping[str, Any]) -> int:
    """Return the smallest ``n`` with ``(1 - p)^n <= 1 - confidence``.

    The rule's two fields are checked here and the size is computed by the
    shared kernel that :func:`uncertis.stats.inference.zero_failure_sample_size`
    also uses, so the two routes agree at every level.

    Args:
        spec: A validated ``zero_failure`` rule.

    Returns:
        The smallest positive integer.

    References:
        [EQ-INF-CI-ZERO-001].

    """
    confidence = _rule_real(spec, "confidence", low=0.0, high=1.0)
    violation = _rule_real(spec, "violation_level", low=0.0, high=1.0)
    return zero_failure_size(confidence, violation)


@_equation("EQ-INF-CI-NMEAN-001")
def _mean_size(spec: Mapping[str, Any]) -> int:
    """Return the smallest ``n`` with ``z sigma / sqrt(n) <= h``.

    Args:
        spec: A validated ``mean_half_width`` rule.

    Returns:
        The smallest positive integer, ``ceil((z sigma / h)^2)`` with
        ``z`` the ``1 - (1 - level) / 2`` normal quantile, checked against
        both neighbours.

    References:
        [EQ-INF-CI-NMEAN-001]. Derived here (ADR-0460).

    """
    sigma = float(spec["sigma"])
    half_width = float(spec["half_width"])
    z = NormalDist().inv_cdf(1.0 - (1.0 - float(spec["level"])) / 2.0)

    def meets(n: int) -> bool:
        """Return whether ``n`` observations reach the half-width.

        References:
            [EQ-INF-CI-NMEAN-001]. No new equation.

        """
        return z * sigma / math.sqrt(n) <= half_width

    n = max(1, math.ceil((z * sigma / half_width) ** 2))
    while n > 1 and meets(n - 1):
        n -= 1
    while not meets(n):
        n += 1
    return n


@_equation("EQ-INF-CI-CP-002")
@_equation("EQ-INF-CI-NMEAN-001")
@_equation("EQ-INF-CI-ZERO-001")
@_scientific_method(
    "uncertis.evaluate_sample_size_rule", operation="stats.inference.sample_size_rule"
)
def evaluate_sample_size_rule(rule: Mapping[str, Any]) -> int:
    """Return the sample size a computable rule determines.

    The rule is plain data with ``kind``, the declared size ``n`` (not used
    here) and the inputs of its kind:

    - ``"mean_half_width"``: ``sigma`` (the planning standard deviation),
      ``half_width`` and ``level`` (two-sided). The size is the smallest
      ``n`` with ``z sigma / sqrt(n) <= half_width`` for the normal quantile
      ``z`` of ``1 - (1 - level) / 2`` (normal theory, known planning sigma:
      no Student-t correction).
    - ``"proportion_clopper_pearson"``: ``half_width``, ``level``, ``sides``
      (1 or 2), ``planning`` (``"worst"`` or a proportion) and optionally
      ``max_n`` (default 5000). The size is the smallest ``n`` for which the
      exact Clopper-Pearson limits satisfy ``U - x/n <= half_width`` (one
      side) or also ``x/n - L <= half_width`` (two sides, each at the
      tail ``(1 - level) / 2``). With ``planning = "worst"`` this holds for
      every count ``x`` in ``0..n``; with a proportion ``p`` it holds at
      ``x = floor(n p + 1/2)``. The check sums the exact binomial
      pmf in floating point (no beta quantile is searched); near a
      boundary the sums carry a relative error up to about ``1e-9`` at
      ``max_n``. ``sides = 1`` bounds only the upper margin; to bound a
      lower margin, pass ``1 - p`` for the proportion ``p``.
    - ``"zero_failure"``: ``confidence`` and ``violation_level``; the smallest
      ``n`` with ``(1 - violation_level)^n <= 1 - confidence``, that is
      ``n >= ln(1 - confidence) / ln(1 - violation_level)``. It equals the
      ``proportion_clopper_pearson`` size with ``sides = 1`` and
      ``planning = 0`` whose half-width is ``violation_level``.

    Args:
        rule: The rule, as stored in ``parameters[SAMPLE_SIZE_RULE_KEY]``.

    Returns:
        The smallest sample size that meets the rule.

    Raises:
        CampaignReportError: If the rule is malformed or, for the
            proportion rule, no size up to ``max_n`` meets it.

    References:
        [EQ-INF-CI-NMEAN-001], [EQ-INF-CI-CP-002], [EQ-INF-CI-ZERO-001]. The
        mean and proportion rules are derived here (ADR-0460).

    """
    spec = _validate_sample_size_rule(rule)
    if spec["kind"] == "mean_half_width":
        return _mean_size(spec)
    if spec["kind"] == "zero_failure":
        return _zero_failure_size(spec)
    return _proportion_size(spec)


@dataclass(frozen=True)
class Preregistration:
    """What a statistical target commits to before the run.

    The digest of the canonical JSON is what a report cites. Every field is
    stored exactly as written (no stripping), so any change, including a
    whitespace change or a number inside ``parameters``, changes the digest;
    a text must contain a non-blank character. ``parameters`` must carry the
    seed set (``"seeds"``, a nonempty list of integers) and the confidence or
    miscoverage level (``"level"``, a number strictly between 0 and 1) that
    document 12 section 7 requires to be fixed before validation; the sample
    size and replication counts are named in ``sample_size_rule`` and may be
    repeated in ``parameters``, but their values are not checked, with one
    exception: when ``parameters`` holds a computable rule under
    ``SAMPLE_SIZE_RULE_KEY`` (see :func:`evaluate_sample_size_rule`), its
    structure is checked here and :func:`check_preregistration` re-evaluates
    it. The rule is part of ``parameters`` and so of the digest.

    Attributes:
        prereg_id: Identifier of the record.
        hypothesis: The statement under test, or the claim whose coverage or
            error is estimated.
        estimator: The estimator and the statistic it produces.
        sample_size_rule: How the sample size or the number of replications
            was chosen (a power or precision calculation, not a custom).
        stopping_rule: When sampling stops; for optional stopping, the
            anytime-valid procedure and its assumptions.
        decision_rule: How the outcome maps to a conclusion, including the
            threshold and the confidence or miscoverage level.
        parameters: Numbers and seed sets the rules refer to (for example
            replications, nominal level, seeds), as plain data.
        registered_at: ISO 8601 time with offset at which the record was
            written; supplied by the caller (the library reads no clock).

    References:
        [REF-NIST-FIPS-180-4], [EQ-MEAS-OBS-005]. No mathematical equation is
        evaluated.

    """

    prereg_id: str
    hypothesis: str
    estimator: str
    sample_size_rule: str
    stopping_rule: str
    decision_rule: str
    registered_at: str
    parameters: Mapping[str, Any] = field(default_factory=dict)

    @_equation("EQ-MEAS-OBS-005")
    def __post_init__(self) -> None:
        """Validate and normalize every field.

        Raises:
            CampaignReportError: If a text is blank, the time has no offset,
                ``parameters`` is not plain finite data or lacks the seed set
                or the level.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        for name in (
            "prereg_id",
            "hypothesis",
            "estimator",
            "sample_size_rule",
            "stopping_rule",
            "decision_rule",
        ):
            _text(getattr(self, name), name)
        _moment(self.registered_at, "registered_at")
        if not isinstance(self.parameters, Mapping):
            raise CampaignReportError("parameters must be a mapping")
        params = _plain(self.parameters, "parameters")
        seeds = params.get("seeds")
        if not (
            isinstance(seeds, list)
            and seeds
            and all(isinstance(x, int) and not isinstance(x, bool) for x in seeds)
        ):
            raise CampaignReportError(
                "parameters must carry 'seeds', a nonempty list of integers"
            )
        level = params.get("level")
        if (
            isinstance(level, bool)
            or not isinstance(level, (int, float))
            or not 0.0 < level < 1.0
        ):
            raise CampaignReportError(
                "parameters must carry 'level', a number strictly between 0 and 1"
            )
        if SAMPLE_SIZE_RULE_KEY in params:
            params[SAMPLE_SIZE_RULE_KEY] = _validate_sample_size_rule(
                params[SAMPLE_SIZE_RULE_KEY]
            )
        object.__setattr__(self, "parameters", params)

    @_equation("EQ-MEAS-OBS-005")
    def as_dict(self) -> dict[str, Any]:
        """Return the record as plain data with its kind and schema version.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        return {
            "kind": "Preregistration",
            "schema_version": CAMPAIGN_REPORT_VERSION,
            "prereg_id": self.prereg_id,
            "hypothesis": self.hypothesis,
            "estimator": self.estimator,
            "sample_size_rule": self.sample_size_rule,
            "stopping_rule": self.stopping_rule,
            "decision_rule": self.decision_rule,
            "registered_at": self.registered_at,
            "parameters": dict(self.parameters),
        }

    @_equation("EQ-MEAS-OBS-005")
    def canonical_json(self) -> str:
        """Return the canonical JSON text.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        return canonical_json(self.as_dict())

    @_equation("EQ-MEAS-OBS-005")
    @_source(
        "REF-NIST-FIPS-180-4",
        where="Section 6.2",
        review="locator_checked",
        relation="background",
    )
    def digest(self) -> str:
        """Return the SHA-256 digest of the canonical JSON.

        References:
            [REF-NIST-FIPS-180-4], [EQ-MEAS-OBS-005]. No mathematical
            equation is evaluated.

        """
        return sha256_digest(self.canonical_json())

    @_equation("EQ-INF-CI-CP-002")
    @_equation("EQ-INF-CI-NMEAN-001")
    @_equation("EQ-INF-CI-ZERO-001")
    def computed_sample_size(self) -> int | None:
        """Return the size the computable rule determines, if there is one.

        Returns:
            The size from :func:`evaluate_sample_size_rule`, or ``None`` when
            the record carries no computable rule.

        Raises:
            CampaignReportError: If the proportion rule is not met by any size
                up to its ``max_n``.

        References:
            [EQ-INF-CI-NMEAN-001], [EQ-INF-CI-CP-002], [EQ-INF-CI-ZERO-001].
            Derived here (ADR-0460).

        """
        rule = self.parameters.get(SAMPLE_SIZE_RULE_KEY)
        return None if rule is None else evaluate_sample_size_rule(rule)

    @classmethod
    @_equation("EQ-MEAS-OBS-005")
    def from_json(cls, text: str) -> Preregistration:
        """Rebuild the record from canonical JSON.

        Args:
            text: JSON from :meth:`canonical_json`.

        Returns:
            The record.

        Raises:
            CampaignReportError: If the kind or schema version is unknown or
                a field is missing.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        doc = json.loads(text)
        if (
            not isinstance(doc, dict)
            or doc.get("kind") != "Preregistration"
            or doc.get("schema_version") != CAMPAIGN_REPORT_VERSION
        ):
            raise CampaignReportError("not a Preregistration of a known version")
        try:
            return cls(
                doc["prereg_id"],
                doc["hypothesis"],
                doc["estimator"],
                doc["sample_size_rule"],
                doc["stopping_rule"],
                doc["decision_rule"],
                doc["registered_at"],
                doc["parameters"],
            )
        except KeyError as error:
            raise CampaignReportError(f"missing field {error}") from error


@dataclass(frozen=True)
class CampaignReport:
    """The common report of one campaign.

    Attributes:
        case_id: Identifier of the case (for example ``"B1-inverse-diffusion"``).
        title: One-line title.
        profile: The profile or size the run used (for example ``"full"``).
        command: The command that reproduces the stored data.
        problem_definition: Equation, unknowns, data and the question asked.
        units: Parameter and quantity units.
        assumptions: The mathematical assumptions the results rely on.
        derivative_provider: Which derivative route and how it was checked.
        backend: Implementation, interpreter and platform.
        optimizer_settings: Optimizer names, tolerances and iteration caps.
        linear_solver_settings: Linear solver names and tolerances.
        model_and_mesh_version: Model, discretization and version labels.
        seed_lineage: Root seed and the derivation of the child streams.
        budgets: Evaluation, iteration and replication budgets.
        failure_handling: What happens to a refused or non-converged
            evaluation, and how failures are counted.
        objective_history: Objective (and gradient) history, a list or a
            mapping of lists.
        residual_evidence: KKT or residual evidence of the final points.
        validation_plan: How the results are to be validated.
        unresolved_findings: What is still open, one sentence each.
        studies: The study data itself, as stored.
        timing_seconds: Wall times of the parts, as measured by the study.
        provenance: Where and how the data were produced: for example
            ``environment`` (interpreter and platform), ``commit``, and the
            digests of a release-evidence manifest or of dataset manifests.
            The adapter fills only what the stored file holds; the rest is
            supplied by the caller and is empty otherwise.
        extra: Stored top-level keys outside the schema, kept verbatim.
        source: Where the report came from: ``{"label", "digest",
            "schema_version", "wrapped_sections"}`` of the stored data, or
            empty.
        claims_statistical_target: Whether the report states a statistical
            target (coverage, error rate, power) and therefore needs a
            preregistration.
        preregistration_digest: Digest of the :class:`Preregistration`, or
            empty text.
        run_started_at: ISO 8601 time with offset at which the run started.
            Required (nonempty) whenever ``preregistration_digest`` is
            given, so that the order of record and run is always checked;
            may be empty for a report with no preregistration.

    References:
        [REF-NIST-FIPS-180-4], [EQ-MEAS-OBS-005]. No mathematical equation is
        evaluated.

    """

    case_id: str
    title: str
    command: str
    profile: str = ""
    problem_definition: Mapping[str, Any] = field(default_factory=dict)
    units: Mapping[str, Any] = field(default_factory=dict)
    assumptions: Sequence[str] = ()
    derivative_provider: Mapping[str, Any] = field(default_factory=dict)
    backend: Mapping[str, Any] = field(default_factory=dict)
    optimizer_settings: Mapping[str, Any] = field(default_factory=dict)
    linear_solver_settings: Mapping[str, Any] = field(default_factory=dict)
    model_and_mesh_version: Mapping[str, Any] = field(default_factory=dict)
    seed_lineage: Mapping[str, Any] = field(default_factory=dict)
    budgets: Mapping[str, Any] = field(default_factory=dict)
    failure_handling: Mapping[str, Any] = field(default_factory=dict)
    objective_history: Any = field(default_factory=list)
    residual_evidence: Mapping[str, Any] = field(default_factory=dict)
    validation_plan: Mapping[str, Any] = field(default_factory=dict)
    unresolved_findings: Sequence[str] = ()
    studies: Mapping[str, Any] = field(default_factory=dict)
    timing_seconds: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)
    extra: Mapping[str, Any] = field(default_factory=dict)
    source: Mapping[str, Any] = field(default_factory=dict)
    claims_statistical_target: bool = False
    preregistration_digest: str = ""
    run_started_at: str = ""

    @_equation("EQ-MEAS-OBS-005")
    def __post_init__(self) -> None:
        """Validate and normalize every field.

        Raises:
            CampaignReportError: If an identifier or the command is empty, a
                section has the wrong shape or holds non-finite data, the
                preregistration digest is malformed, the seed lineage is empty,
                a report that claims a statistical target carries no digest,
                or a report that cites a digest has no ``run_started_at``.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        for name in ("case_id", "title", "command"):
            object.__setattr__(self, name, _text(getattr(self, name), name))
        if not isinstance(self.profile, str):
            raise CampaignReportError("profile must be text")
        for name in _MAPPING_SECTIONS + ("source",):
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                raise CampaignReportError(f"{name} must be a mapping")
            object.__setattr__(self, name, _plain(value, name))
        for name in _LIST_SECTIONS:
            value = getattr(self, name)
            if isinstance(value, str) or not isinstance(value, Sequence):
                raise CampaignReportError(f"{name} must be a list of text")
            object.__setattr__(self, name, [_text(item, f"{name}[]") for item in value])
        if not isinstance(self.objective_history, (list, tuple, Mapping)):
            raise CampaignReportError("objective_history must be a list or mapping")
        object.__setattr__(
            self,
            "objective_history",
            _plain(self.objective_history, "objective_history"),
        )
        if not isinstance(self.claims_statistical_target, bool):
            raise CampaignReportError("claims_statistical_target must be a bool")
        if self.preregistration_digest and not _DIGEST.match(
            self.preregistration_digest
        ):
            raise CampaignReportError("preregistration_digest is not a sha256 digest")
        if not self.seed_lineage:
            raise CampaignReportError(
                "seed_lineage must not be empty (a report records its random streams)"
            )
        if self.claims_statistical_target and not self.preregistration_digest:
            raise PreregistrationError(
                "a report that claims a statistical target needs the digest of "
                "its preregistration"
            )
        if not isinstance(self.run_started_at, str):
            raise CampaignReportError("run_started_at must be text")
        if self.run_started_at:
            _moment(self.run_started_at, "run_started_at")
        if self.preregistration_digest and not self.run_started_at:
            raise PreregistrationError(
                "a report that cites a preregistration needs run_started_at, "
                "so that the order of record and run can be checked"
            )

    @_equation("EQ-MEAS-OBS-005")
    @_source("REF-NIST-FIPS-180-4", where=None, relation="background")
    def with_preregistration(
        self, record: Preregistration, *, run_started_at: str | None = None
    ) -> CampaignReport:
        """Return the report citing ``record`` and claiming its target.

        Args:
            record: The preregistration written before the run.
            run_started_at: ISO 8601 time with offset at which the run
                started; needed when the report has none.

        Returns:
            A new report with ``claims_statistical_target`` true, the digest
            of ``record`` and the run start.

        Raises:
            PreregistrationError: If no run start is available.

        References:
            [REF-NIST-FIPS-180-4], [EQ-MEAS-OBS-005]. No mathematical
            equation is evaluated.

        """
        return replace(
            self,
            claims_statistical_target=True,
            preregistration_digest=record.digest(),
            run_started_at=run_started_at or self.run_started_at,
        )

    @_equation("EQ-MEAS-OBS-005")
    def as_dict(self) -> dict[str, Any]:
        """Return the report as plain data with its kind and schema version.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        doc: dict[str, Any] = {
            "kind": CAMPAIGN_REPORT_KIND,
            "schema_version": CAMPAIGN_REPORT_VERSION,
            "case_id": self.case_id,
            "title": self.title,
            "profile": self.profile,
            "command": self.command,
            "assumptions": list(self.assumptions),
            "unresolved_findings": list(self.unresolved_findings),
            "objective_history": self.objective_history,
            "source": dict(self.source),
            "claims_statistical_target": self.claims_statistical_target,
            "preregistration_digest": self.preregistration_digest,
            "run_started_at": self.run_started_at,
        }
        for name in _MAPPING_SECTIONS:
            doc[name] = dict(getattr(self, name))
        return doc

    @_equation("EQ-MEAS-OBS-005")
    def canonical_json(self) -> str:
        """Return the canonical JSON text.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        return canonical_json(self.as_dict())

    @_equation("EQ-MEAS-OBS-005")
    @_source(
        "REF-NIST-FIPS-180-4",
        where="Section 6.2",
        review="locator_checked",
        relation="background",
    )
    def digest(self) -> str:
        """Return the SHA-256 digest of the canonical JSON.

        References:
            [REF-NIST-FIPS-180-4], [EQ-MEAS-OBS-005]. No mathematical
            equation is evaluated.

        """
        return sha256_digest(self.canonical_json())

    @classmethod
    @_equation("EQ-MEAS-OBS-005")
    def from_json(cls, text: str) -> CampaignReport:
        """Rebuild the report from canonical JSON after the schema check.

        Args:
            text: JSON from :meth:`canonical_json`.

        Returns:
            The report.

        Raises:
            CampaignReportError: If the schema check finds a problem.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        doc = json.loads(text)
        problems = validate_campaign_report(doc)
        if problems:
            raise CampaignReportError("; ".join(problems))
        return cls(**{key: value for key, value in doc.items() if key in _FIELD_NAMES})

    @_equation("EQ-MEAS-OBS-005")
    def to_markdown(self) -> str:
        """Return a human-readable rendering of the report.

        Short sections are written out; ``studies`` and ``objective_history``
        are summarized by their keys and sizes (the data is in the JSON).

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        lines = [f"# {self.title}", ""]
        lines += [
            f"- Case: `{self.case_id}`"
            + (f", profile `{self.profile}`" if self.profile else ""),
            f"- Reproduce: `{self.command}`",
            f"- Report digest: `{self.digest()}`",
        ]
        if self.source:
            lines.append(
                f"- Source: `{self.source.get('label', '')}`, "
                f"digest `{self.source.get('digest', '')}`"
            )
        lines.append(
            "- Statistical target: "
            + (
                f"yes, preregistration `{self.preregistration_digest}`"
                if self.claims_statistical_target
                else "no"
            )
        )
        for name in ("assumptions", "unresolved_findings"):
            lines += ["", f"## {name.replace('_', ' ').capitalize()}", ""]
            lines += [f"- {item}" for item in getattr(self, name)] or ["- (none)"]
        for name in _MAPPING_SECTIONS:
            value = getattr(self, name)
            lines += ["", f"## {name.replace('_', ' ').capitalize()}", ""]
            if name == "studies":
                lines += [f"- `{key}`: {_size(item)}" for key, item in value.items()]
            else:
                lines += [f"- `{key}`: {_short(item)}" for key, item in value.items()]
            if not value:
                lines.append("- (empty)")
        history = self.objective_history
        lines += ["", "## Objective history", ""]
        if isinstance(history, Mapping):
            lines += [f"- `{key}`: {_size(item)}" for key, item in history.items()]
        else:
            lines.append(f"- {_size(history)}")
        return "\n".join(lines) + "\n"


@_equation("EQ-MEAS-OBS-005")
def _size(value: object) -> str:
    """Return a short size description of nested plain data.

    Args:
        value: Plain data.

    Returns:
        For example ``"list of 40"`` or ``"mapping with 5 keys"``.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    if isinstance(value, Mapping):
        return f"mapping with {len(value)} keys"
    if isinstance(value, list):
        return f"list of {len(value)}"
    return _short(value)


@_equation("EQ-MEAS-OBS-005")
def _short(value: object, limit: int = 160) -> str:
    """Return text of ``value`` cut to ``limit`` characters.

    Args:
        value: Plain data.
        limit: Maximum length.

    Returns:
        The text, with an ellipsis when cut.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    text = value if isinstance(value, str) else canonical_json(value)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


@_equation("EQ-MEAS-OBS-005")
@_scientific_method(
    "uncertis.validate_campaign_report", operation="core.reporting.report_schema_check"
)
def validate_campaign_report(doc: object) -> tuple[str, ...]:
    """Check a report document against the schema and list the problems.

    The check agrees with the constructor of :class:`CampaignReport`: every
    document it accepts is rebuilt by :meth:`CampaignReport.from_json`, and
    every problem the constructor would refuse is listed here, as is any key
    outside the schema (a key is never dropped silently). Several problems
    are listed together where they are independent; when the structural
    checks find nothing, the constructor is run as a last test and its
    message is listed if it refuses.

    Args:
        doc: A parsed JSON document.

    Returns:
        The problems found, empty when the document satisfies the schema.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    if not isinstance(doc, Mapping):
        return ("the report is not an object",)
    problems: list[str] = []
    allowed = _FIELD_NAMES | {"kind", "schema_version"}
    unknown = sorted(str(key) for key in doc if key not in allowed)
    if unknown:
        problems.append(f"unknown keys: {', '.join(unknown)}")
    if doc.get("kind") != CAMPAIGN_REPORT_KIND:
        problems.append(f"kind must be {CAMPAIGN_REPORT_KIND!r}")
    if doc.get("schema_version") != CAMPAIGN_REPORT_VERSION:
        problems.append(f"schema_version must be {CAMPAIGN_REPORT_VERSION}")
    for name in ("case_id", "title", "command"):
        value = doc.get(name)
        if not isinstance(value, str) or not value.strip():
            problems.append(f"{name} must be nonempty text")
    if not isinstance(doc.get("profile", ""), str):
        problems.append("profile must be text")
    for name in _MAPPING_SECTIONS:
        if name not in doc:
            problems.append(f"section {name} is missing")
        elif not isinstance(doc[name], Mapping):
            problems.append(f"section {name} must be a mapping")
    if not isinstance(doc.get("source", {}), Mapping):
        problems.append("source must be a mapping")
    for name in _LIST_SECTIONS:
        if name not in doc:
            problems.append(f"section {name} is missing")
        elif not isinstance(doc[name], list) or not all(
            isinstance(item, str) and item.strip() for item in doc[name]
        ):
            problems.append(f"section {name} must be a list of nonempty text")
    if "objective_history" not in doc:
        problems.append("section objective_history is missing")
    elif not isinstance(doc["objective_history"], (list, Mapping)):
        problems.append("section objective_history must be a list or mapping")
    seeds = doc.get("seed_lineage")
    if isinstance(seeds, Mapping) and not seeds:
        problems.append("seed_lineage is empty")
    try:
        canonical_json(doc)
    except (TypeError, ValueError) as error:
        problems.append(f"the report is not plain finite data: {error}")
    claims = doc.get("claims_statistical_target", False)
    if not isinstance(claims, bool):
        problems.append("claims_statistical_target must be a boolean")
    digest = doc.get("preregistration_digest", "")
    if digest and not (isinstance(digest, str) and _DIGEST.match(digest)):
        problems.append("preregistration_digest is not a sha256 digest")
    if claims is True and not digest:
        problems.append("a statistical target needs a preregistration digest")
    started = doc.get("run_started_at", "")
    if not isinstance(started, str):
        problems.append("run_started_at must be text")
    else:
        if started:
            try:
                _moment(started, "run_started_at")
            except CampaignReportError as error:
                problems.append(str(error))
        if digest and not started:
            problems.append("a cited preregistration needs run_started_at")
    if not problems:
        try:
            CampaignReport(
                **{key: value for key, value in doc.items() if key in _FIELD_NAMES}
            )
        except CampaignReportError as error:
            problems.append(str(error))
    return tuple(problems)


@dataclass(frozen=True)
class PreregistrationCheck:
    """Outcome of :func:`check_preregistration` when it does not refuse.

    Attributes:
        required: Whether the report claims a statistical target.
        digest: The verified digest, or empty text when none is required and
            none was given.
        time_order_checked: Whether the registration time was compared with
            ``run_started_at``. It is true whenever a digest was verified
            (the comparison cannot be skipped) and false when the report
            cites no preregistration.
        sample_size: The size the computable rule of the record determines and
            that equals the declared one, or ``None`` when the record carries
            no computable rule.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """

    required: bool
    digest: str
    time_order_checked: bool = False
    sample_size: int | None = None


@_equation("EQ-MEAS-OBS-005")
@_source(
    "REF-NIST-FIPS-180-4",
    where="Section 6.2",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (nvlpubs.nist.gov).",
)
@_scientific_method(
    "uncertis.check_preregistration",
    operation="core.campaign_report.preregistration_check",
)
def check_preregistration(
    report: CampaignReport, record: Preregistration | None
) -> PreregistrationCheck:
    """Refuse a report whose preregistration cannot be relied on.

    The report is accepted when it claims no statistical target and cites no
    preregistration, or when the record supplied hashes to the digest it
    cites and its ``registered_at`` is no later than the report's
    ``run_started_at`` (compared as instants). The order is always compared
    when a digest is cited: a report with no ``run_started_at`` cannot cite a
    digest, and one tampered into that state is refused here.

    Args:
        report: The report to check.
        record: The preregistration record, or ``None`` when the caller has
            none.

    Returns:
        The check outcome.

    Raises:
        PreregistrationError: If the report claims a target or cites a digest
            and the digest is missing, the record is not supplied, the digest
            of the record differs from the cited one, ``run_started_at`` is
            missing, the record was registered after ``run_started_at``, or
            its computable sample size rule gives a size other than the one
            it declares (or cannot be evaluated).

    References:
        [REF-NIST-FIPS-180-4, Section 6.2], [EQ-MEAS-OBS-005]. No mathematical equation
        is evaluated.

    """
    cited = report.preregistration_digest
    if report.claims_statistical_target and not cited:
        raise PreregistrationError("the report claims a target and cites no digest")
    if not cited:
        if record is not None:
            raise PreregistrationError(
                "a preregistration was supplied but the report does not cite it"
            )
        return PreregistrationCheck(required=False, digest="")
    if record is None:
        raise PreregistrationError(
            f"the report cites {cited} but the record was not supplied"
        )
    actual = record.digest()
    if actual != cited:
        raise PreregistrationError(
            f"the preregistration changed: the report cites {cited}, "
            f"the record hashes to {actual}"
        )
    if not report.run_started_at:
        raise PreregistrationError(
            "the report has no run_started_at: the order of record and run "
            "cannot be checked"
        )
    written = _moment(record.registered_at, "registered_at")
    started = _moment(report.run_started_at, "run_started_at")
    if written > started:
        raise PreregistrationError(
            "the preregistration was registered after the run started"
        )
    computed: int | None = None
    if SAMPLE_SIZE_RULE_KEY in record.parameters:
        try:
            computed = record.computed_sample_size()
        except CampaignReportError as error:
            raise PreregistrationError(
                f"the sample size rule cannot be evaluated: {error}"
            ) from error
        declared = record.parameters[SAMPLE_SIZE_RULE_KEY]["n"]
        if computed != declared:
            raise PreregistrationError(
                f"the sample size rule gives n = {computed} but the record "
                f"declares n = {declared}"
            )
    return PreregistrationCheck(
        required=report.claims_statistical_target,
        digest=actual,
        time_order_checked=True,
        sample_size=computed,
    )


@_equation("EQ-MEAS-OBS-005")
def _normalize_section(value: object) -> tuple[object, str]:
    """Give a stored section the shape of the report.

    Args:
        value: The stored value (text, list or mapping).

    Returns:
        The mapping and the original shape: text becomes
        ``{"description": text}`` (``"text"``), a list becomes
        ``{"items": list}`` (``"list"``), a mapping is kept (``"mapping"``).

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    if isinstance(value, str):
        return {"description": value}, "text"
    if isinstance(value, (list, tuple)):
        return {"items": list(value)}, "list"
    return value, "mapping"


_STORED_SCALARS = frozenset({"case", "title", "profile", "command", "schema_version"})
_STORED_SECTIONS = tuple(
    name for name in _MAPPING_SECTIONS if name not in ("provenance", "extra")
)


@_equation("EQ-MEAS-OBS-005")
@_source(
    "REF-NIST-FIPS-180-4",
    where="Section 6.2",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.campaign_report_from_stored",
    operation="core.campaign_report.report_construction",
)
def campaign_report_from_stored(
    stored: Mapping[str, Any],
    *,
    source_label: str,
    case_id: str | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> CampaignReport:
    """Build the report from the stored JSON of a study.

    The stored document must carry every section by its stored name
    (``kkt_or_residual_evidence`` is the stored name of ``residual_evidence``).
    Text or lists stored where the report wants a mapping are wrapped as
    ``{"description": text}`` or ``{"items": list}`` and each wrapped
    section is recorded in ``source["wrapped_sections"]`` with its original
    shape, so a wrapped section can be told from a stored mapping. Every
    other stored value is carried unchanged. The stored key ``environment``
    goes to ``provenance["environment"]``; any other stored key outside the
    schema goes to ``extra`` (nothing is dropped). The digest of the parsed
    stored document is recorded in ``source``; the stored schema version is
    kept as text and not normalized. A stored document has no
    preregistration, so the report claims no statistical target; add one
    with :meth:`CampaignReport.with_preregistration`.

    Args:
        stored: The parsed JSON of a result file.
        source_label: Name of the stored file, for ``source``.
        case_id: Overrides the stored ``case`` identifier.
        provenance: Further provenance (commit, digests of a release
            evidence manifest or dataset manifests) that the stored file does
            not hold; merged with the stored ``environment``.

    Returns:
        The report.

    Raises:
        CampaignReportError: If a section is missing, the data is not plain
            finite data, or ``provenance`` and the stored file both give
            ``environment``.

    References:
        [REF-NIST-FIPS-180-4], [EQ-MEAS-OBS-005]. No mathematical equation is
        evaluated.

    """
    doc: dict[str, Any] = {}
    for key, value in stored.items():
        doc[_STORED_RENAMES.get(key, key)] = value
    needed = (
        "case",
        "command",
        *_STORED_SECTIONS,
        *_LIST_SECTIONS,
        "objective_history",
    )
    missing = [name for name in needed if name not in doc]
    if missing:
        raise CampaignReportError(
            f"the stored document lacks: {', '.join(sorted(missing))}"
        )
    sections: dict[str, Any] = {}
    wrapped: dict[str, str] = {}
    for name in _STORED_SECTIONS:
        sections[name], shape = _normalize_section(doc[name])
        if shape != "mapping":
            wrapped[name] = shape
    known = set(_STORED_SCALARS) | set(_STORED_SECTIONS) | set(_LIST_SECTIONS)
    known |= {"objective_history", "environment"}
    extra = {key: value for key, value in doc.items() if key not in known}
    merged = dict(provenance or {})
    if "environment" in doc:
        if "environment" in merged:
            raise CampaignReportError(
                "the stored file and the provenance argument both give environment"
            )
        merged["environment"] = doc["environment"]
    try:
        source_digest = sha256_digest(canonical_json(stored))
    except (TypeError, ValueError) as error:
        raise CampaignReportError(f"the stored data is not plain: {error}") from error
    identifier = case_id if case_id is not None else str(doc["case"])
    return CampaignReport(
        case_id=identifier,
        title=str(doc.get("title") or identifier),
        command=str(doc["command"]),
        profile=str(doc.get("profile", "")),
        assumptions=doc["assumptions"],
        unresolved_findings=doc["unresolved_findings"],
        objective_history=doc["objective_history"],
        provenance=merged,
        extra=extra,
        source={
            "label": source_label,
            "digest": source_digest,
            "schema_version": str(doc.get("schema_version", "")),
            "wrapped_sections": wrapped,
        },
        **sections,
    )


@_equation("EQ-MEAS-OBS-005")
@_scientific_method(
    "uncertis.load_stored_campaign_report",
    operation="core.reporting.stored_result_report",
)
def load_stored_campaign_report(
    path: str | Path,
    *,
    case_id: str | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> CampaignReport:
    """Read a stored result file and build its report.

    Args:
        path: A JSON file under ``benchmarks/results/``.
        case_id: Overrides the stored case identifier.
        provenance: Further provenance, as in
            :func:`campaign_report_from_stored`.

    Returns:
        The report, whose ``source`` names the file by its base name.

    Raises:
        CampaignReportError: As :func:`campaign_report_from_stored`.
        OSError: If the file cannot be read.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    file = Path(path)
    stored = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(stored, Mapping):
        raise CampaignReportError("the stored document is not an object")
    return campaign_report_from_stored(
        stored, source_label=file.name, case_id=case_id, provenance=provenance
    )
