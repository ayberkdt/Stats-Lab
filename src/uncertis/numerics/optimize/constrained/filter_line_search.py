"""A filter line search and a feasibility restoration phase for barrier steps.

The filter route of :func:`uncertis.numerics.optimize.minimize_interior_point`
(``globalization="filter"``) replaces the l1 merit test of the default route
by a test on the PAIR ``(theta, phi)`` of the iterate, where ``theta`` is the
scaled infeasibility ``||T c||_1 + ||T (g + s)||_1`` and ``phi`` is the
barrier objective ``omega f - mu sum log s`` at the current barrier parameter
``mu`` [EQ-OPT-FILTER-001]. This module holds the pieces that do not depend on
the problem data:

:class:`FilterOptions`
    The margins and exponents (all explicit, all validated).
:class:`FeasibilityFilter`
    The set of forbidden ``(theta, phi)`` corners, the acceptance test of a
    trial point, the classification of an accepted step as an ``f`` step
    (switching condition and Armijo decrease of ``phi``) or an ``h`` step
    (sufficient decrease of ``theta`` or of ``phi``; the filter grows), and
    the smallest step length that can still be accepted.
:func:`restore_feasibility`
    A feasibility restoration phase: damped Gauss-Newton (Levenberg-Marquardt)
    steps on the violation ``1/2 ||(T c, [T g]_+)||^2`` from the last valid
    iterate until a point is found that is acceptable to the filter and has
    ``theta`` reduced by the factor ``kappa_resto``, or until the violation is
    stationary at a positive value, or the step budget ends.
:class:`FilterStatistics`, :class:`FilterNLPResult`
    The counts of the run and the result class that carries them.

Source and status of the rules. The structure (a filter of corners, an
``f`` step with a switching condition, an ``h`` step that augments the filter,
a minimal step length below which a restoration phase starts) is that of the
filter line-search methods of the literature (Fletcher and Leyffer; Waechter
and Biegler 2006). Those papers were NOT read for this work: nothing here
claims to reproduce their algorithm, their constants or their convergence
theory. Every acceptance formula is written out in EQ-OPT-FILTER-001, the
minimal step length is derived there from the linear model, and the
restoration exit rule and the default margins are design choices made here.

Not implemented (no claim beyond this): a second-order correction of the
trial point, a restoration phase that solves its own barrier problem with a
proximal term, a restoration that works on the slack variables, and any
convergence theorem. A run that uses the filter is a heuristic globalisation
with checked acceptance rules; its answer is still decided only by the
original KKT residual of the interior-point method.

Common pitfalls:
    - The filter is valid for ONE value of ``mu`` (``phi`` contains ``mu``):
      it is emptied when ``mu`` changes, and the entries are never compared
      across a change.
    - An ``h`` step that reduces ``theta`` may increase ``phi``; the filter
      grows so that the old ``(theta, phi)`` is never revisited.
    - ``converged`` is never concluded here: restoration success only means
      "a point with less infeasibility that the filter accepts".

Experimental: registered in ``uncertis.core.stability.MODULE_STABILITY``.

References:
    [EQ-OPT-FILTER-001], [EQ-OPT-FILTER-002], [REF-NOCEDAL-WRIGHT-2006].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core._checks import finite_entries, integer_at_least, known_number
from uncertis.numerics.linalg.dense import Vector, solve_spd
from uncertis.numerics.optimize.constrained.nlp import NLPEvaluationError, NLPResult

__all__ = [
    "FeasibilityFilter",
    "FilterNLPResult",
    "FilterOptions",
    "FilterStatistics",
    "RestorationOutcome",
    "restore_feasibility",
]


@dataclass(frozen=True, slots=True)
class FilterOptions:
    """Margins and exponents of the filter line search.

    Args:
        gamma_theta: Margin of the decrease of ``theta`` (``0 < . < 1``).
        gamma_phi: Margin of the decrease of ``phi`` in units of ``theta``.
        eta: Armijo factor of an ``f`` step (``0 < . < 0.5``).
        delta: Factor of the switching condition (positive).
        s_theta: Exponent of ``theta`` in the switching condition (``> 1``).
        s_phi: Exponent of the slope in the switching condition (``> 1``).
        gamma_alpha: Safety factor of the minimal step length (``0 < . <= 1``).
        theta_max_factor: ``theta_max = factor * max(1, theta_start)``; a
            trial with larger ``theta`` is never accepted.
        theta_min_factor: ``theta_min = factor * max(1, theta_start)``; the
            switching condition applies only while ``theta <= theta_min``.
        kappa_resto: A restoration phase ends only when ``theta`` is at most
            this factor of the value at which it was entered (``0 < . < 1``).
        max_restoration_steps: Bound on the Gauss-Newton steps of one
            restoration phase.

    Raises:
        ValueError: If a value is outside its range.

    References:
        [EQ-OPT-FILTER-001]. The default values are choices made here, not
        values taken from a source.

    """

    gamma_theta: float = 1e-5
    gamma_phi: float = 1e-5
    eta: float = 1e-4
    delta: float = 1.0
    s_theta: float = 1.1
    s_phi: float = 2.3
    gamma_alpha: float = 0.05
    theta_max_factor: float = 1e4
    theta_min_factor: float = 1e-4
    kappa_resto: float = 0.9
    max_restoration_steps: int = 100

    @_equation("EQ-OPT-FILTER-001")
    def __post_init__(self) -> None:
        """Validate the ranges.

        References:
            [EQ-OPT-FILTER-001]. No equation is evaluated.

        """
        for name in (
            "gamma_theta",
            "gamma_phi",
            "eta",
            "delta",
            "s_theta",
            "s_phi",
            "gamma_alpha",
            "theta_max_factor",
            "theta_min_factor",
            "kappa_resto",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if not 0.0 < self.gamma_theta < 1.0:
            raise ValueError("gamma_theta must be in (0, 1)")
        if not 0.0 < self.gamma_phi < 1.0:
            raise ValueError("gamma_phi must be in (0, 1)")
        if not 0.0 < self.eta < 0.5:
            raise ValueError("eta must be in (0, 0.5)")
        if not self.delta > 0.0:
            raise ValueError("delta must be positive")
        if not (self.s_theta > 1.0 and self.s_phi > 1.0):
            raise ValueError("s_theta and s_phi must exceed 1")
        if not 0.0 < self.gamma_alpha <= 1.0:
            raise ValueError("gamma_alpha must be in (0, 1]")
        if not (self.theta_max_factor > 1.0 and self.theta_min_factor > 0.0):
            raise ValueError("theta_max_factor > 1 and theta_min_factor > 0 required")
        if not 0.0 < self.kappa_resto < 1.0:
            raise ValueError("kappa_resto must be in (0, 1)")
        if (
            isinstance(self.max_restoration_steps, bool)
            or not isinstance(self.max_restoration_steps, int)
            or self.max_restoration_steps < 1
        ):
            raise ValueError("max_restoration_steps must be a positive integer")


@dataclass(frozen=True, slots=True)
class FilterStatistics:
    """Counts of a filter run.

    Attributes:
        f_steps: Accepted steps classified ``f`` (switching condition and
            Armijo decrease of ``phi``; the filter is not augmented).
        h_steps: Accepted steps classified ``h`` (the filter is augmented).
        filter_augmentations: Entries added to the filter.
        filter_resets: Times the filter was emptied (change of ``mu``).
        filter_rejections: Trial points refused because they are dominated by
            an entry of the filter or exceed ``theta_max``.
        condition_rejections: Trial points refused by the ``f`` or ``h``
            condition although acceptable to the filter.
        max_filter_size: Largest number of entries held at one time.
        restoration_entries: Restoration phases started.
        restoration_exits: Phases that ended with an acceptable point.
        restoration_failures: Phases that did not (stationary violation or
            budget).
        restoration_steps: Gauss-Newton steps accepted over all phases.
        restoration_rejected: Gauss-Newton trials rejected over all phases.

    References:
        [EQ-OPT-FILTER-001], [EQ-OPT-FILTER-002].

    """

    f_steps: int
    h_steps: int
    filter_augmentations: int
    filter_resets: int
    filter_rejections: int
    condition_rejections: int
    max_filter_size: int
    restoration_entries: int
    restoration_exits: int
    restoration_failures: int
    restoration_steps: int
    restoration_rejected: int


@dataclass(frozen=True, slots=True)
class FilterNLPResult(NLPResult):
    """An :class:`NLPResult` of a filter run, with the filter's counts.

    Every field of :class:`NLPResult` keeps its meaning; ``filter_stats`` adds the
    :class:`FilterStatistics` and ``globalization`` is ``"filter"``.

    References:
        [EQ-OPT-FILTER-001], [EQ-OPT-FILTER-002].

    """

    filter_stats: FilterStatistics | None = None
    globalization: str = "filter"

    @classmethod
    @_equation("EQ-OPT-FILTER-001")
    def from_result(
        cls, result: NLPResult, statistics: FilterStatistics
    ) -> FilterNLPResult:
        """Return ``result`` as a filter result carrying ``statistics``.

        References:
            [EQ-OPT-FILTER-001]. No equation is evaluated.

        """
        data = {f.name: getattr(result, f.name) for f in fields(NLPResult)}
        return cls(**data, filter_stats=statistics)


class FeasibilityFilter:
    """The filter of forbidden ``(theta, phi)`` corners and its tests.

    A stored entry ``(t, p)`` forbids every pair with ``theta >= t`` AND
    ``phi >= p``. Entries are added in their margin form
    ``((1 - gamma_theta) theta_k, phi_k - gamma_phi theta_k)`` by
    :meth:`augment`, so :meth:`acceptable` is a plain non-domination test.

    Args:
        options: The margins.
        theta_start: ``theta`` at the start, which fixes ``theta_max`` and
            ``theta_min``.

    References:
        [EQ-OPT-FILTER-001].

    """

    @_equation("EQ-OPT-FILTER-001")
    def __init__(self, options: FilterOptions, theta_start: float) -> None:
        """Create an empty filter.

        References:
            [EQ-OPT-FILTER-001]. No equation is evaluated.

        """
        if not (math.isfinite(theta_start) and theta_start >= 0.0):
            raise ValueError("theta_start must be finite and nonnegative")
        self.options = options
        base = max(1.0, theta_start)
        self.theta_max = options.theta_max_factor * base
        self.theta_min = options.theta_min_factor * base
        self._entries: list[tuple[float, float]] = []
        self.augmentations = 0
        self.resets = 0
        self.max_size = 0

    @property
    @_equation("EQ-OPT-FILTER-001")
    def entries(self) -> tuple[tuple[float, float], ...]:
        """Return the stored ``(theta, phi)`` corners.

        References:
            [EQ-OPT-FILTER-001]. No equation is evaluated.

        """
        return tuple(self._entries)

    @_equation("EQ-OPT-FILTER-001")
    def reset(self) -> None:
        """Empty the filter (the barrier parameter changed).

        References:
            [EQ-OPT-FILTER-001]. No equation is evaluated.

        """
        if self._entries:
            self._entries = []
        self.resets += 1

    @_equation("EQ-OPT-FILTER-001")
    def acceptable(self, theta: float, phi: float) -> bool:
        """Return whether ``(theta, phi)`` is not dominated by any corner.

        References:
            [EQ-OPT-FILTER-001]. No named equation is evaluated beyond the test.

        """
        if not theta <= self.theta_max or math.isnan(phi):
            return False
        return all(theta < t or phi < p for t, p in self._entries)

    @_equation("EQ-OPT-FILTER-001")
    def augment(self, theta_k: float, phi_k: float) -> None:
        """Add the margin corner of the iterate ``(theta_k, phi_k)``.

        Entries dominated by the new corner are dropped.

        Raises:
            ValueError: If a number is missing or infinite.

        References:
            [EQ-OPT-FILTER-001]. No named equation is evaluated beyond the rule.

        """
        finite_entries((theta_k, phi_k), "theta_k and phi_k")
        opt = self.options
        corner = ((1.0 - opt.gamma_theta) * theta_k, phi_k - opt.gamma_phi * theta_k)
        self._entries = [
            e for e in self._entries if not (e[0] >= corner[0] and e[1] >= corner[1])
        ]
        self._entries.append(corner)
        self.augmentations += 1
        self.max_size = max(self.max_size, len(self._entries))

    @_equation("EQ-OPT-FILTER-001")
    def switching(self, alpha: float, slope: float, theta_k: float) -> bool:
        """Return the switching condition of an ``f`` step.

        It reads ``slope < 0`` and ``alpha (-slope)^s_phi > delta
        theta_k^s_theta``.

        Raises:
            ValueError: If a number is missing or infinite.

        References:
            [EQ-OPT-FILTER-001]. No named equation is evaluated beyond the test.

        """
        finite_entries((alpha, slope, theta_k), "alpha, slope and theta_k")
        if not slope < 0.0:
            return False
        opt = self.options
        return bool(alpha * (-slope) ** opt.s_phi > opt.delta * theta_k**opt.s_theta)

    @_equation("EQ-OPT-FILTER-001")
    def classify(
        self,
        *,
        theta_k: float,
        phi_k: float,
        slope: float,
        alpha: float,
        theta: float,
        phi: float,
        noise: float = 0.0,
    ) -> str | None:
        """Classify a trial point: ``"f"``, ``"h"`` or ``None`` (refused).

        The trial must be acceptable to the filter. If ``theta_k <= theta_min``
        and the switching condition holds the step is an ``f`` step and needs
        the Armijo decrease ``phi <= phi_k + eta alpha slope``; otherwise it is
        an ``h`` step and needs ``theta <= (1 - gamma_theta) theta_k`` or
        ``phi <= phi_k - gamma_phi theta_k``. ``noise`` is a rounding
        allowance added to the right-hand sides on ``phi``.

        Raises:
            ValueError: If a number is missing or infinite.

        References:
            [EQ-OPT-FILTER-001]. No named equation is evaluated beyond the tests.

        """
        known_number(noise, "noise")
        finite_entries((theta_k, phi_k, slope, alpha), "the iterate and the step")
        opt = self.options
        if not self.acceptable(theta, phi):
            return None
        if theta_k <= self.theta_min and self.switching(alpha, slope, theta_k):
            return "f" if phi <= phi_k + opt.eta * alpha * slope + noise else None
        if (
            theta <= (1.0 - opt.gamma_theta) * theta_k
            or phi <= phi_k - opt.gamma_phi * theta_k + noise
        ):
            return "h"
        return None

    @_equation("EQ-OPT-FILTER-001")
    def minimal_step(self, theta_k: float, slope: float, floor: float) -> float:
        """Return the step length below which no condition can hold.

        In the linear model ``theta(alpha) = (1 - alpha) theta_k`` and
        ``phi(alpha) = phi_k + alpha slope``: the ``h`` test needs
        ``alpha >= gamma_theta`` or (``slope < 0``) ``alpha >= gamma_phi
        theta_k / (-slope)``, and the switching condition with the Armijo
        test needs ``alpha > delta theta_k^s_theta / (-slope)^s_phi``. The
        smallest of the applicable bounds, times ``gamma_alpha``, but at least
        ``floor``.

        Raises:
            ValueError: If a number is missing or infinite.

        References:
            [EQ-OPT-FILTER-001]. No named equation is evaluated beyond the rule.

        """
        finite_entries((theta_k, slope, floor), "theta_k, slope and floor")
        opt = self.options
        bounds = [opt.gamma_theta]
        if slope < 0.0:
            bounds.append(opt.gamma_phi * theta_k / (-slope))
            if theta_k <= self.theta_min:
                bounds.append(opt.delta * theta_k**opt.s_theta / (-slope) ** opt.s_phi)
        return max(floor, opt.gamma_alpha * min(bounds))


@dataclass(frozen=True, slots=True)
class RestorationOutcome:
    """The result of one restoration phase.

    Attributes:
        x: The last point of the phase (the entry point if no step was made).
        success: Whether the exit test accepted ``x``.
        stationary: Whether the phase stopped at a stationary point of the
            violation with a positive value (then ``success`` is false).
        reason: A short sentence.
        steps: Gauss-Newton steps accepted.
        rejected: Gauss-Newton trials rejected.
        violation_start: ``1/2 ||r||^2`` at the entry point.
        violation_end: ``1/2 ||r||^2`` at ``x``.

    References:
        [EQ-OPT-FILTER-002].

    """

    x: Vector
    success: bool
    stationary: bool
    reason: str
    steps: int
    rejected: int
    violation_start: float
    violation_end: float


@_equation("EQ-OPT-FILTER-002")
def _all_finite(resid: Sequence[float], rows: Sequence[Sequence[float]]) -> bool:
    """Return whether every residual and every Jacobian entry is finite.

    References:
        [EQ-OPT-FILTER-002]. No named equation is evaluated.

    """
    return all(math.isfinite(v) for v in resid) and all(
        math.isfinite(v) for row in rows for v in row
    )


@_equation("EQ-OPT-FILTER-002")
@_scientific_method(
    "uncertis.restore_feasibility",
    operation="numerics.optimize.feasibility_restoration",
)
def restore_feasibility(
    measure: Callable[[Vector], tuple[list[float], list[Vector]]],
    x: Sequence[float],
    exit_test: Callable[[Vector], bool],
    *,
    max_steps: int = 100,
    reference: float = 1.0,
) -> RestorationOutcome:
    """Reduce the violation by damped Gauss-Newton steps until ``exit_test``.

    ``measure(x)`` returns the residual vector ``r`` (scaled equality rows and
    the violated scaled inequality rows) and the matching Jacobian rows, and
    raises :class:`NLPEvaluationError` where the problem cannot be evaluated.
    The step solves ``(J'J + d I) p = -J'r`` (``d`` starts at ``1e-3`` and is
    divided by 3 after an accepted step, multiplied by 10 after a rejected
    one) and is accepted only if ``1/2 ||r||^2`` decreases. ``exit_test(x)``
    is called at the entry point and after every accepted step; the phase
    ends with ``success`` at the first point where it returns true. The phase
    ends without success when ``J'r`` is at most ``1e-6 ||r||_inf reference``
    with a positive value (``stationary``: a local minimizer or saddle of the
    violation, which is not a proof of infeasibility), when ``d`` exceeds
    ``1e12``, or after ``max_steps`` accepted steps. A residual or Jacobian
    entry that is not finite at the entry point ends the phase at once with
    the reason "the constraint values or the Jacobian are not finite"; a trial
    point where one is not finite is rejected like a point that cannot be
    evaluated, and if the damping runs out on such trials the reason is the
    same sentence.

    Args:
        measure: Residuals and Jacobian rows at a point.
        x: Entry point (inside the domain).
        exit_test: Whether a point may leave the restoration phase.
        max_steps: Bound on accepted steps.
        reference: Largest scaled row norm at the start of the solve (the
            gradient test is relative to it).

    Returns:
        A :class:`RestorationOutcome`.

    Raises:
        NLPEvaluationError: If ``measure`` fails at the entry point.

    References:
        [EQ-OPT-FILTER-002].

    """
    known_number(reference, "reference")
    integer_at_least(max_steps, "max_steps")
    point = tuple(float(v) for v in x)
    n = len(point)
    resid, rows = measure(point)
    value = 0.5 * math.fsum(v * v for v in resid)
    start_value = value
    damping = 1e-3
    steps = rejected = 0
    reason = "step budget used"
    stationary = False
    success = exit_test(point)
    if success:
        reason = "the entry point is already acceptable"
    usable = _all_finite(resid, rows)
    if not usable and not success:
        reason = "the constraint values or the Jacobian are not finite"
    nonfinite = False
    while not success and usable and steps < max_steps:
        if not rows:
            reason = "no violated row is left but the exit test fails"
            break
        gradient = tuple(
            math.fsum(rows[i][j] * resid[i] for i in range(len(rows))) for j in range(n)
        )
        top = max((abs(v) for v in resid), default=0.0)
        if max(abs(v) for v in gradient) <= 1e-6 * top * reference:
            stationary = value > 0.0
            reason = (
                "the violation is stationary at a positive value"
                if stationary
                else "the violation is zero"
            )
            break
        gram = tuple(
            tuple(
                math.fsum(r[i] * r[j] for r in rows) + (damping if i == j else 0.0)
                for j in range(n)
            )
            for i in range(n)
        )
        try:
            step = solve_spd(gram, tuple(-v for v in gradient))
        except ValueError:
            damping *= 10.0
            if damping > 1e12:
                reason = "the damping grew beyond 1e12"
                break
            continue
        trial = tuple(a + b for a, b in zip(point, step, strict=True))
        try:
            new_resid, new_rows = measure(trial)
            new_value = 0.5 * math.fsum(v * v for v in new_resid)
        except NLPEvaluationError:
            new_value = math.inf
            new_resid, new_rows = resid, rows
            nonfinite = False
        else:
            nonfinite = not _all_finite(new_resid, new_rows)
            if nonfinite:
                new_value = math.inf
        if new_value < value:
            nonfinite = False
            point, value, resid, rows = trial, new_value, new_resid, new_rows
            damping = max(damping / 3.0, 1e-12)
            steps += 1
            success = exit_test(point)
            if success:
                reason = "an acceptable point with reduced infeasibility was found"
        else:
            rejected += 1
            damping *= 10.0
            if damping > 1e12:
                reason = (
                    "the constraint values or the Jacobian are not finite"
                    if nonfinite
                    else "the damping grew beyond 1e12"
                )
                break
    return RestorationOutcome(
        x=point,
        success=success,
        stationary=stationary,
        reason=reason,
        steps=steps,
        rejected=rejected,
        violation_start=start_value,
        violation_end=value,
    )
