"""Exact robust counterparts of affine constraints and finite-scenario minimax.

A robust constraint ``g(x, xi) <= 0 for every xi in U`` protects against every
point of a stated uncertainty set ``U``. It is a deterministic statement about
a set, not a probability statement: it says nothing about the chance that the
true parameter lies in ``U`` unless the coverage of ``U`` under a probability
model is established separately (the Gaussian chance constraint of
:func:`~uncertis.engineering.reliability.normal_linear_chance_margin` is the ellipsoidal
counterpart with radius ``Phi^-1(1 - epsilon)``, see the note below).

Three tools are offered.

- **Support of an affine constraint** over an ellipsoid
  ``xi = mu + L z, ||z||_2 <= rho`` (:class:`EllipsoidalUncertainty`) or a box
  ``xi = mu + diag(r) z, ||z||_inf <= 1`` (:class:`BoxUncertainty`). For
  ``g = a + b' xi`` the worst case is exact:

      ``max g = a + b' mu + rho ||L' b||_2``  (ellipsoid),
      ``max g = a + b' mu + sum_i r_i |b_i|``  (box).

  :func:`robust_affine_support` returns the value, the maximising point, and
  whether that point is unique. When ``L' b = 0`` (ellipsoid) or some
  ``b_i = 0`` (box) the support is nonsmooth in ``b``: every point of a face
  or of the whole set is a maximiser, one of them is reported, and
  ``unique`` is false. The affine form is an explicit input (``a`` and
  ``b``); nothing here applies a support formula to a nonlinear ``g``.
  :func:`robust_affine_constraint` turns ``a(x)`` and ``b(x)`` into a function
  of the decision (convex in ``x`` when both are affine in ``x``).
- **Heuristic inner search** (:func:`sampled_worst_case`): the largest of a
  finite number of sampled values of an arbitrary ``g`` over the set. This is
  a lower bound on the worst case, labelled so; finding no violation proves
  nothing, and the result is never certified.
- **Finite-scenario minimax** (:func:`minimize_scenario_maximum`): the
  epigraph form ``min t subject to f_j(x) <= t`` handed to the library's
  augmented-Lagrangian solver
  :func:`~uncertis.engineering.reliability.minimize_constrained`. The solver is local;
  the result reports the active scenarios and the multipliers (which sum to
  one at a stationary point) and is never marked certified.

Relation to chance constraints (derived here): for ``xi ~ N(mu, L L')``,
``xi = mu + L z`` with ``z ~ N(0, I)``, so ``b' xi`` is normal with mean
``b' mu`` and variance ``||L' b||^2``, and
``P(a + b' xi <= 0) >= 1 - epsilon`` holds if and only if
``a + b' mu + Phi^-1(1 - epsilon) ||L' b||_2 <= 0`` for ``epsilon <= 1/2``;
this is the ellipsoidal counterpart with ``rho = Phi^-1(1 - epsilon)``. The
equivalence holds for each affine constraint separately, not jointly. The
ellipsoid is not a ``1 - epsilon`` confidence set: its probability is
``F_chi2_k(rho^2)``, which is below ``1 - epsilon`` for every dimension ``k``
(it is ``1 - 2 epsilon`` for ``k = 1``).

Guide: docs/foundations/mathematical-infrastructure.md

References:
    [EQ-REL-ROBUST-001], [EQ-REL-ROBUST-002], [EQ-REL-ROBUST-003],
    [EQ-REL-CHANCE-NORMAL-001], [EQ-REL-AUGLAG-001],
    [REF-NOCEDAL-WRIGHT-2006].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.core.validation import require_finite_real
from uncertis.engineering.reliability.design_optimization import (
    ConstrainedResult,
    minimize_constrained,
)
from uncertis.numerics.linalg import Matrix, Vector, as_vector

__all__ = [
    "BoxUncertainty",
    "EllipsoidalUncertainty",
    "RobustSupport",
    "SampledWorstCase",
    "ScenarioMinimaxResult",
    "minimize_scenario_maximum",
    "robust_affine_constraint",
    "robust_affine_support",
    "sampled_worst_case",
]


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _matrix(rows: Sequence[Sequence[float]], name: str) -> Matrix:
    """Return a rectangular finite matrix as a tuple of tuples.

    Args:
        rows: Rows of equal length.
        name: Name used in error messages.

    Returns:
        The matrix with finite float entries.

    Raises:
        ValueError: If the matrix is empty, ragged, or has a nonfinite entry.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    checked = tuple(as_vector(row, name=f"{name} row") for row in rows)
    if not checked or not checked[0]:
        raise ValueError(f"{name} must not be empty")
    width = len(checked[0])
    if any(len(row) != width for row in checked):
        raise ValueError(f"{name} must be rectangular")
    return checked


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _same_length(vector: Vector, expected: int, name: str) -> Vector:
    """Return ``vector`` after checking its length.

    Args:
        vector: Validated vector.
        expected: Required length.
        name: Name used in the error message.

    Returns:
        ``vector`` unchanged.

    Raises:
        ValueError: If the length differs from ``expected``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    if len(vector) != expected:
        raise ValueError(f"{name} must have length {expected}")
    return vector


@dataclass(frozen=True, slots=True)
class EllipsoidalUncertainty:
    """The set ``xi = mean + factor z`` with ``||z||_2 <= radius``.

    Args:
        mean: Centre ``mu`` of the set, length ``n``.
        radius: Nonnegative radius ``rho`` of the ball of ``z``.
        factor: Matrix ``L`` with ``n`` rows (a sequence of rows) and any
            number ``k >= 1`` of columns, or ``None`` for the identity (a
            Euclidean ball). The shape matrix of the ellipsoid is ``L L'``.

    References:
        [EQ-REL-ROBUST-001]. Classical, not read; the set is a definition.

    """

    mean: Vector
    radius: float = 1.0
    factor: Matrix | None = None

    @_source(
        "REF-UNCERTIS-VALIDATION",
        where="docs/references.md#ref-uncertis-validation",
        relation="background",
    )
    def __post_init__(self) -> None:
        """Validate and normalise the fields.

        Raises:
            TypeError: If a field has a wrong type.
            ValueError: If the radius is negative or the shapes disagree.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        mean = as_vector(self.mean, name="mean")
        if not mean:
            raise ValueError("mean must not be empty")
        radius = require_finite_real(self.radius, name="radius")
        if radius < 0.0:
            raise ValueError("radius must not be negative")
        factor = None
        if self.factor is not None:
            factor = _matrix(self.factor, "factor")
            if len(factor) != len(mean):
                raise ValueError("factor must have one row per component of mean")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "radius", radius)
        object.__setattr__(self, "factor", factor)

    @property
    @_equation("EQ-REL-ROBUST-001")
    def dimension(self) -> int:
        """Return the dimension ``n`` of ``xi``.

        References:
            [EQ-REL-ROBUST-001]. No new equation.

        """
        return len(self.mean)


@dataclass(frozen=True, slots=True)
class BoxUncertainty:
    """The box ``xi_i = mean_i + half_widths_i z_i`` with ``|z_i| <= 1``.

    Args:
        mean: Centre ``mu`` of the box, length ``n``.
        half_widths: Nonnegative half-widths ``r_i``, length ``n``.

    References:
        [EQ-REL-ROBUST-002]. Classical, not read; the set is a definition.

    """

    mean: Vector
    half_widths: Vector

    @_source(
        "REF-UNCERTIS-VALIDATION",
        where="docs/references.md#ref-uncertis-validation",
        relation="background",
    )
    def __post_init__(self) -> None:
        """Validate and normalise the fields.

        Raises:
            TypeError: If a field has a wrong type.
            ValueError: If a half-width is negative or the lengths disagree.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        mean = as_vector(self.mean, name="mean")
        if not mean:
            raise ValueError("mean must not be empty")
        widths = _same_length(
            as_vector(self.half_widths, name="half_widths"), len(mean), "half_widths"
        )
        if any(r < 0.0 for r in widths):
            raise ValueError("half_widths must not be negative")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "half_widths", widths)

    @property
    @_equation("EQ-REL-ROBUST-002")
    def dimension(self) -> int:
        """Return the dimension ``n`` of ``xi``.

        References:
            [EQ-REL-ROBUST-002]. No new equation.

        """
        return len(self.mean)


Uncertainty = EllipsoidalUncertainty | BoxUncertainty


@dataclass(frozen=True, slots=True)
class RobustSupport:
    """Exact worst case of an affine constraint over a set, with a maximiser.

    Args:
        kind: ``"ellipsoid"`` or ``"box"``.
        nominal: ``a + b' mu``, the value at the centre.
        support: The nonnegative excess ``max g - nominal`` (``rho ||L' b||``
            or ``sum r_i |b_i|``).
        worst_value: ``nominal + support``, the maximum of ``a + b' xi`` over
            the set.
        worst_point: A maximising ``xi`` in the set.
        worst_coordinates: The corresponding ``z``.
        unique: Whether ``worst_point`` is the only maximiser. False at the
            nonsmooth case (zero support direction), where every point of a
            face or of the whole set is a maximiser and one is reported.
        gradient_b: A subgradient of the worst value with respect to ``b``;
            it equals ``worst_point``. The worst value is differentiable in
            ``b`` exactly when ``unique`` is true.
        certified: True: the value is the exact maximum of the stated affine
            form, not a bound from sampling.

    References:
        [EQ-REL-ROBUST-001], [EQ-REL-ROBUST-002].

    """

    kind: Literal["ellipsoid", "box"]
    nominal: float
    support: float
    worst_value: float
    worst_point: Vector
    worst_coordinates: Vector
    unique: bool
    gradient_b: Vector
    certified: bool = True


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _affine_inputs(
    a: float, b: Sequence[float], dimension: int
) -> tuple[float, Vector]:
    """Validate the affine constraint ``a + b' xi`` for a set of the given size.

    Args:
        a: Constant term.
        b: Coefficient vector.
        dimension: Dimension of the uncertainty set.

    Returns:
        ``(a, b)`` as a float and a tuple.

    Raises:
        ValueError: If the length of ``b`` differs from ``dimension``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    constant = require_finite_real(a, name="a")
    coefficients = _same_length(as_vector(b, name="b"), dimension, "b")
    return constant, coefficients


@_equation("EQ-REL-ROBUST-001")
def _ellipsoid_support(
    a: float, b: Vector, region: EllipsoidalUncertainty
) -> RobustSupport:
    """Return the support of ``a + b' xi`` over an ellipsoid.

    The maximiser of ``b' L z`` over ``||z|| <= rho`` is
    ``z = rho L' b / ||L' b||`` (Cauchy-Schwarz), with value ``rho ||L' b||``.

    Args:
        a: Constant term.
        b: Coefficients, already validated.
        region: The ellipsoid.

    Returns:
        The support record.

    References:
        [EQ-REL-ROBUST-001].

    """
    n = len(b)
    factor = region.factor
    if factor is None:
        direction = b
        columns = n
    else:
        columns = len(factor[0])
        direction = tuple(
            math.fsum(factor[i][j] * b[i] for i in range(n)) for j in range(columns)
        )
    length = math.hypot(*direction)
    if not math.isfinite(length):
        raise ValueError("the support is not representable as a finite float")
    nominal = a + math.fsum(bi * mi for bi, mi in zip(b, region.mean, strict=True))
    support = region.radius * length
    if not math.isfinite(nominal + support):
        raise ValueError("the worst case is not representable as a finite float")
    if length > 0.0 and region.radius > 0.0:
        z = tuple(region.radius * d / length for d in direction)
    else:
        z = (0.0,) * columns
    if factor is None:
        point = tuple(m + zi for m, zi in zip(region.mean, z, strict=True))
    else:
        point = tuple(
            region.mean[i] + math.fsum(factor[i][j] * z[j] for j in range(columns))
            for i in range(n)
        )
    unique = (
        region.radius == 0.0
        or length > 0.0
        or (factor is not None and all(v == 0.0 for row in factor for v in row))
    )
    return RobustSupport(
        kind="ellipsoid",
        nominal=nominal,
        support=support,
        worst_value=nominal + support,
        worst_point=point,
        worst_coordinates=z,
        unique=unique,
        gradient_b=point,
    )


@_equation("EQ-REL-ROBUST-002")
def _box_support(a: float, b: Vector, region: BoxUncertainty) -> RobustSupport:
    """Return the support of ``a + b' xi`` over a box.

    The maximum of ``sum b_i r_i z_i`` over ``|z_i| <= 1`` is attained at
    ``z_i = sign(b_i)``, with value ``sum r_i |b_i|``. A zero ``b_i`` leaves
    ``z_i`` free; ``z_i = 0`` is reported.

    Args:
        a: Constant term.
        b: Coefficients, already validated.
        region: The box.

    Returns:
        The support record.

    References:
        [EQ-REL-ROBUST-002].

    """
    nominal = a + math.fsum(bi * mi for bi, mi in zip(b, region.mean, strict=True))
    z = tuple(math.copysign(1.0, bi) if bi != 0.0 else 0.0 for bi in b)
    support = math.fsum(
        r * abs(bi) for r, bi in zip(region.half_widths, b, strict=True)
    )
    if not math.isfinite(nominal + support):
        raise ValueError("the worst case is not representable as a finite float")
    point = tuple(
        m + r * zi for m, r, zi in zip(region.mean, region.half_widths, z, strict=True)
    )
    unique = all(
        bi != 0.0 or r == 0.0 for bi, r in zip(b, region.half_widths, strict=True)
    )
    return RobustSupport(
        kind="box",
        nominal=nominal,
        support=support,
        worst_value=nominal + support,
        worst_point=point,
        worst_coordinates=z,
        unique=unique,
        gradient_b=point,
    )


@_equation("EQ-REL-ROBUST-001")
@_equation("EQ-REL-ROBUST-002")
@_scientific_method(
    "uncertis.robust_affine_support",
    operation="engineering.reliability.robust_affine_worst_case",
)
def robust_affine_support(
    a: float, b: Sequence[float], uncertainty: Uncertainty
) -> RobustSupport:
    """Return the exact maximum of ``a + b' xi`` over an uncertainty set.

    For an ellipsoid ``xi = mu + L z, ||z||_2 <= rho`` the maximum is
    ``a + b' mu + rho ||L' b||_2``; for a box ``xi = mu + diag(r) z,
    ||z||_inf <= 1`` it is ``a + b' mu + sum_i r_i |b_i|``. Both follow from
    the Cauchy-Schwarz inequality and from the separability of the box
    (derived here). The constraint ``a + b' xi <= 0`` holds for every point of
    the set if and only if ``worst_value <= 0``. This is a statement about the
    set only; it carries no probability.

    Args:
        a: Constant term of the affine constraint.
        b: Coefficient vector, one entry per component of ``xi``.
        uncertainty: :class:`EllipsoidalUncertainty` or :class:`BoxUncertainty`.

    Returns:
        A :class:`RobustSupport` with the worst value, a maximiser, and a flag
        for the nonsmooth case in which the maximiser is not unique.

    Raises:
        TypeError: If ``uncertainty`` is not one of the two set classes or an
            entry is not real.
        ValueError: If the lengths disagree, an entry is not finite, or the
            result overflows.

    Equation:
        [EQ-REL-ROBUST-001], [EQ-REL-ROBUST-002].

    References:
        [EQ-REL-ROBUST-001], [EQ-REL-ROBUST-002]; classical, not read, derived here
        in ADR-0392.

    """
    if isinstance(uncertainty, EllipsoidalUncertainty):
        constant, coefficients = _affine_inputs(a, b, uncertainty.dimension)
        return _ellipsoid_support(constant, coefficients, uncertainty)
    if isinstance(uncertainty, BoxUncertainty):
        constant, coefficients = _affine_inputs(a, b, uncertainty.dimension)
        return _box_support(constant, coefficients, uncertainty)
    raise TypeError("uncertainty must be an EllipsoidalUncertainty or BoxUncertainty")


@_equation("EQ-REL-ROBUST-001")
@_equation("EQ-REL-ROBUST-002")
@_scientific_method(
    "uncertis.robust_affine_constraint",
    operation="engineering.reliability.robust_affine_worst_case",
)
def robust_affine_constraint(
    a: Callable[[Vector], float],
    b: Callable[[Vector], Sequence[float]],
    uncertainty: Uncertainty,
) -> Callable[[Vector], float]:
    """Return the robust counterpart ``x -> max_xi a(x) + b(x)' xi``.

    The returned function is the left-hand side of the deterministic
    constraint ``max_xi g(x, xi) <= 0``. When ``a`` and ``b`` are affine in
    ``x`` it is a convex function of ``x`` (the support function of a convex
    set composed with an affine map), a second-order-cone constraint for the
    ellipsoid and a polyhedral one for the box; for nonlinear ``a`` or ``b``
    no convexity is claimed. It is nonsmooth where the support direction
    vanishes. The function evaluates the affine form given by the two
    callables at each ``x``; it does not check that ``g`` is affine in ``xi``.

    Args:
        a: Function of the decision returning the constant term.
        b: Function of the decision returning the coefficient vector of
            ``xi``.
        uncertainty: The uncertainty set.

    Returns:
        A function of the decision returning the worst-case value.

    Raises:
        TypeError: If ``a`` or ``b`` is not callable or the set has a wrong
            type.

    Equation:
        [EQ-REL-ROBUST-001], [EQ-REL-ROBUST-002].

    References:
        [EQ-REL-ROBUST-001], [EQ-REL-ROBUST-002]; classical, not read, derived here
        in ADR-0392.

    """
    if not callable(a) or not callable(b):
        raise TypeError("a and b must be callable")
    if not isinstance(uncertainty, EllipsoidalUncertainty | BoxUncertainty):
        raise TypeError(
            "uncertainty must be an EllipsoidalUncertainty or BoxUncertainty"
        )

    def worst_case(x: Vector) -> float:
        """Return the worst-case value of the constraint at ``x``.

        References:
            [EQ-REL-ROBUST-001], [EQ-REL-ROBUST-002].

        """
        return robust_affine_support(a(x), b(x), uncertainty).worst_value

    return worst_case


@dataclass(frozen=True, slots=True)
class SampledWorstCase:
    """Largest sampled value of ``g`` over an uncertainty set (a lower bound).

    Args:
        value: Largest ``g`` among the sampled points.
        point: The sampled point that attains it.
        samples: Number of points evaluated.
        certified: Always false: a finite sample gives a lower bound on the
            worst case, never an upper bound, and finding no violation is not
            a robustness certificate.
        bound: Fixed label ``"lower bound on the worst case"``.

    References:
        [EQ-REL-ROBUST-001]. The sampling rule is a heuristic, not a method.

    """

    value: float
    point: Vector
    samples: int
    certified: bool = False
    bound: str = "lower bound on the worst case"


@_equation("EQ-REL-ROBUST-001")
@_scientific_method(
    "uncertis.sampled_worst_case",
    operation="engineering.reliability.robust_worst_case_search",
)
def sampled_worst_case(
    g: Callable[[Vector], float],
    uncertainty: Uncertainty,
    *,
    samples: int = 1000,
    seed: int | RandomStream | None = 0,
) -> SampledWorstCase:
    """Search an uncertainty set for a large value of ``g`` by sampling.

    Half of the points lie on the boundary (uniform direction of ``z`` on the
    sphere for the ellipsoid, a random vertex for the box), half in the
    interior (uniform in the ball by the radius law ``u^(1/k)``, uniform in the
    box); the centre is always included. The maximum over finitely many points
    is only a lower bound on ``max g``, so the result is labelled a heuristic
    and ``certified`` is false whatever ``g`` is.

    Args:
        g: Function of ``xi`` returning a finite float; may be nonlinear.
        uncertainty: The uncertainty set.
        samples: Number of points, at least 1.
        seed: Integer seed, stream, or ``None`` for fresh entropy.

    Returns:
        A :class:`SampledWorstCase`.

    Raises:
        TypeError: If ``g`` is not callable or the set has a wrong type.
        ValueError: If ``samples`` is below 1 or ``g`` returns a nonfinite
            value.

    Equation:
        [EQ-REL-ROBUST-001].

    References:
        [EQ-REL-ROBUST-001]. No published method is implemented; a sampled
        maximum is a lower bound by definition.

    """
    if not callable(g):
        raise TypeError("g must be callable")
    if isinstance(samples, bool) or not isinstance(samples, int):
        raise TypeError("samples must be an integer")
    if samples < 1:
        raise ValueError("samples must be at least 1")
    if not isinstance(uncertainty, EllipsoidalUncertainty | BoxUncertainty):
        raise TypeError(
            "uncertainty must be an EllipsoidalUncertainty or BoxUncertainty"
        )
    rng = resolve_stream(seed).generator()
    best_value = -math.inf
    best_point: Vector = uncertainty.mean
    n = uncertainty.dimension

    def point_from(z: Vector) -> Vector:
        """Map coordinates ``z`` to the point ``xi`` of the set.

        References:
            [EQ-REL-ROBUST-001], [EQ-REL-ROBUST-002].

        """
        if isinstance(uncertainty, BoxUncertainty):
            return tuple(
                m + r * zi
                for m, r, zi in zip(
                    uncertainty.mean, uncertainty.half_widths, z, strict=True
                )
            )
        factor = uncertainty.factor
        if factor is None:
            return tuple(m + zi for m, zi in zip(uncertainty.mean, z, strict=True))
        return tuple(
            uncertainty.mean[i]
            + math.fsum(f * zj for f, zj in zip(factor[i], z, strict=True))
            for i in range(n)
        )

    columns = (
        n
        if not isinstance(uncertainty, EllipsoidalUncertainty)
        or uncertainty.factor is None
        else len(uncertainty.factor[0])
    )
    for index in range(samples):
        boundary = index % 2 == 1
        if index == 0:
            z: Vector = (0.0,) * columns
        elif isinstance(uncertainty, BoxUncertainty):
            if boundary:
                z = tuple(1.0 if rng.random() < 0.5 else -1.0 for _ in range(n))
            else:
                z = tuple(2.0 * rng.random() - 1.0 for _ in range(n))
        else:
            draw = [rng.gauss(0.0, 1.0) for _ in range(columns)]
            length = math.hypot(*draw)
            scale = uncertainty.radius / length if length > 0.0 else 0.0
            if not boundary:
                scale *= rng.random() ** (1.0 / columns)
            z = tuple(d * scale for d in draw)
        point = point_from(z)
        value = require_finite_real(g(point), name="g(xi)")
        if value > best_value:
            best_value, best_point = value, point
    return SampledWorstCase(best_value, best_point, samples)


@dataclass(frozen=True, slots=True)
class ScenarioMinimaxResult:
    """Local solution of ``min_x max_j f_j(x)`` through the epigraph form.

    Args:
        x: Design found.
        value: ``max_j f_j(x)`` recomputed at ``x`` (the epigraph variable
            ``t`` at the solution is within the solver tolerance of it).
        scenario_values: ``f_j(x)`` for every scenario.
        active: Indices ``j`` with ``value - f_j(x) <= active_tolerance
            (1 + |value|)``.
        multipliers: Multiplier of each constraint ``f_j(x) - t <= 0``; at a
            stationary point they are nonnegative and sum to one.
        multiplier_sum: ``sum_j multipliers_j``.
        max_violation: Largest ``max(0, f_j(x) - t)`` at the returned pair.
        stationarity_residual: ``||sum_j lambda_j grad f_j(x)||`` with
            central-difference gradients.
        converged: The solver's convergence flag, and in addition the
            multipliers sum to one within ``1e-3`` and the stationarity
            residual is at most ``1e-3 (1 + max_j ||grad f_j||)``. A solver stop
            that fails this test is reported as not converged.
        certified: Always false. The solver is a local method; a certificate
            would need convexity of every ``f_j`` and a dual bound.
        evaluations: Objective evaluations of the underlying solver, that is
            of the epigraph variable only; the scenario functions are called
            through the constraint vector (see ``constraint_evaluations``).
        constraint_evaluations: Evaluations of the constraint vector, each of
            which calls every ``f_j`` once.
        message: Solver message.

    References:
        [EQ-REL-ROBUST-003], [EQ-REL-AUGLAG-001].

    """

    x: Vector
    value: float
    scenario_values: Vector
    active: tuple[int, ...]
    multipliers: Vector
    multiplier_sum: float
    stationarity_residual: float
    max_violation: float
    converged: bool
    certified: bool
    evaluations: int
    constraint_evaluations: int
    message: str


@_equation("EQ-REL-ROBUST-003")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 12.1, Eq. (12.1); Section 17.4",
    review="locator_checked",
    relation="background",
    note=(
        "Supports the constrained solve on the epigraph after scenario "
        "inequalities have been formed. The scenario model is local."
    ),
)
@_scientific_method(
    "uncertis.minimize_scenario_maximum", operation="numerics.optimization.minimax"
)
def minimize_scenario_maximum(
    objectives: Sequence[Callable[[Vector], float]],
    x0: Sequence[float],
    *,
    tolerance: float = 1e-8,
    active_tolerance: float = 1e-5,
    max_outer_iterations: int = 50,
    max_inner_iterations: int = 200,
    typical_scale: float | Sequence[float] | None = None,
) -> ScenarioMinimaxResult:
    """Minimise ``max_j f_j(x)`` over finitely many scenarios by its epigraph.

    The nonsmooth problem ``min_x max_j f_j(x)`` equals the smooth problem
    ``min_(x, t) t`` subject to ``f_j(x) - t <= 0`` for every ``j`` (derived
    here: for fixed ``x`` the smallest feasible ``t`` is ``max_j f_j(x)``).
    The pair is solved by :func:`~uncertis.engineering.reliability.minimize_constrained`
    starting from ``t = max_j f_j(x0)``. At a stationary point the multipliers
    ``lambda_j >= 0`` satisfy ``sum_j lambda_j = 1`` (stationarity in ``t``)
    and ``sum_j lambda_j grad f_j(x) = 0``, so the scenarios with positive
    multiplier are active (equal to the maximum) at an optimum with a kink.

    The method is local with finite-difference gradients. It does not certify
    optimality; for convex ``f_j`` a certificate would be the convex dual bound
    ``min_x sum_j lambda_j f_j(x)``, which is not computed here.

    Args:
        objectives: Scenario functions ``f_j``, at least one.
        x0: Starting design.
        tolerance: Feasibility tolerance of the epigraph constraints.
        active_tolerance: Relative tolerance that marks a scenario active.
        max_outer_iterations: Multiplier updates allowed.
        max_inner_iterations: BFGS iterations per inner solve.
        typical_scale: Typical magnitude of each design coordinate for the
            finite-difference steps of the inner solver, a float or one value per
            coordinate. The default is ``max(|x0_i|, 1)``, which keeps the step from
            collapsing when an iterate passes close to zero (see
            :func:`~uncertis.engineering.reliability.minimize_constrained`). The
            epigraph variable always uses ``max(|t0|, 1)``.

    Returns:
        A :class:`ScenarioMinimaxResult`.

    Raises:
        TypeError: If an objective is not callable.
        ValueError: If there is no scenario, ``x0`` is empty, or an objective
            returns a nonfinite value.

    Equation:
        [EQ-REL-ROBUST-003].

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 17.4].

    """
    scenarios = tuple(objectives)
    if not scenarios:
        raise ValueError("objectives must contain at least one scenario")
    if not all(callable(f) for f in scenarios):
        raise TypeError("every objective must be callable")
    start = as_vector(x0, name="x0")
    if not start:
        raise ValueError("x0 must not be empty")
    active_tol = require_finite_real(active_tolerance, name="active_tolerance")
    if active_tol < 0.0:
        raise ValueError("active_tolerance must not be negative")
    n = len(start)

    def values_at(x: Sequence[float]) -> Vector:
        """Evaluate every scenario at ``x`` and require finite values.

        References:
            [EQ-REL-ROBUST-003].

        """
        out = tuple(float(f(tuple(x))) for f in scenarios)
        if not all(math.isfinite(v) for v in out):
            raise ValueError("an objective returned a nonfinite value")
        return out

    t0 = max(values_at(start))
    # The epigraph variable is shifted and scaled, s = (t - t0) / t_scale, and
    # every constraint is divided by t_scale, so that neither the step test nor
    # the feasibility test of the solver is dominated by the size of the
    # starting value of the maximum. The multipliers are unchanged by this.
    t_scale = max(abs(t0), 1.0)
    if typical_scale is None:
        design_scale: Vector = tuple(max(abs(v), 1.0) for v in start)
    elif isinstance(typical_scale, Sequence):
        design_scale = _same_length(
            as_vector(typical_scale, name="typical_scale"), n, "typical_scale"
        )
    else:
        design_scale = (require_finite_real(typical_scale, name="typical_scale"),) * n
    if any(s <= 0.0 for s in design_scale):
        raise ValueError("typical_scale must be positive")

    def epigraph_objective(z: Vector) -> float:
        """Return the scaled epigraph variable ``s``.

        References:
            [EQ-REL-ROBUST-003].

        """
        return z[n]

    def epigraph_constraints(z: Vector) -> Vector:
        """Return ``f_j(x) - t`` for every scenario.

        References:
            [EQ-REL-ROBUST-003].

        """
        return tuple((v - t0) / t_scale - z[n] for v in values_at(z[:n]))

    inner: ConstrainedResult = minimize_constrained(
        epigraph_objective,
        epigraph_constraints,
        (*start, 0.0),
        tolerance=tolerance,
        max_outer_iterations=max_outer_iterations,
        max_inner_iterations=max_inner_iterations,
        typical_scale=(*design_scale, 1.0),
    )
    x = inner.x[:n]
    t = t0 + t_scale * inner.x[n]
    scenario_values = values_at(x)
    value = max(scenario_values)
    active = tuple(
        j
        for j, v in enumerate(scenario_values)
        if value - v <= active_tol * (1.0 + abs(value))
    )
    multiplier_sum = math.fsum(inner.multipliers)
    # stationarity of the Lagrangian in x: sum_j lambda_j grad f_j(x) = 0,
    # gradients by central differences
    gradients = []
    for f in scenarios:
        row = []
        for i in range(n):
            h = 1e-6 * max(abs(x[i]), 1.0)
            up = list(x)
            down = list(x)
            up[i] += h
            down[i] -= h
            row.append((float(f(tuple(up))) - float(f(tuple(down)))) / (2.0 * h))
        gradients.append(row)
    stationarity = math.hypot(
        *(
            math.fsum(
                lam * g[i] for lam, g in zip(inner.multipliers, gradients, strict=True)
            )
            for i in range(n)
        )
    )
    gradient_scale = 1.0 + max(math.hypot(*g) for g in gradients)
    stationary = (
        abs(multiplier_sum - 1.0) <= 1e-3 and stationarity <= 1e-3 * gradient_scale
    )
    converged = inner.converged and stationary
    message = inner.message
    if inner.converged and not stationary:
        message = (
            "solver stopped but the multipliers do not sum to one or the "
            "Lagrangian is not stationary in x; not a solution"
        )
    return ScenarioMinimaxResult(
        x=x,
        value=value,
        scenario_values=scenario_values,
        active=active,
        multipliers=inner.multipliers,
        multiplier_sum=multiplier_sum,
        stationarity_residual=stationarity,
        max_violation=max(0.0, max(v - t for v in scenario_values)),
        converged=converged,
        certified=False,
        evaluations=inner.evaluations,
        constraint_evaluations=inner.constraint_evaluations,
        message=message,
    )
