"""Position gain needed to hover near a rotating body.

A spacecraft held at a point that rotates with the body obeys, for small
errors, ``x'' + 2 w x x' = H x - K x - C x'`` with the matrix ``H`` of
:mod:`uncertis.engineering.aerospace.relative_equilibria`, a symmetric position
gain ``K`` and a velocity gain ``C`` that only takes energy out
[EQ-AERO-HOVER-001].

If every error decays at least as fast as ``e^(-s t)``, then::

    tr K >= 2 |w|^2 - 4 pi G_N rho + 3 s^2

This minimum does not depend on the shape of the body or on the place of the
point. The body decides only how the gain is shared among the axes. It follows
that no point outside a rotating body can be made to attract by damping alone:
a position gain with a trace above ``2 |w|^2`` is needed
[EQ-AERO-HOVER-002]. A velocity gain that adds energy in some direction is
outside the statement and can do without; see
:mod:`uncertis.engineering.aerospace.velocity_hold`. The algebra is proved in
Lean (``formal/StatsLabFormal/HoverGain.lean``).

Assumptions and validity.
    Those of the frequency sum rule: constant spin rate and axis, linear
    motion, and a force field that is constant in the rotating frame. The
    thrust that holds the point itself is constant there and does not enter.
    Continuous feedback on the exact state, without delay or thrust limits. The
    minimum is a sum over the three axes and not a bound for each axis.

Units are free but must be consistent.

Experimental (added in 0.28).

References:
    [EQ-AERO-HOVER-001], [EQ-AERO-HOVER-002], [EQ-AERO-RELEQ-002],
    [REF-WANG-XU-2015], [REF-BROSCHART-2006].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.engineering.aerospace._shared import real as _real
from uncertis.engineering.aerospace.relative_equilibria import (
    GRAVITATIONAL_CONSTANT,
)
from uncertis.numerics.linalg import Matrix

__all__ = ["HoverGains", "hover_feedback", "hover_gain_budget"]


@dataclass(frozen=True, slots=True)
class HoverGains:
    """Feedback ``u = -K x - C x'`` in the rotating frame.

    Attributes:
        position: Symmetric position gain ``K``.
        velocity: Velocity gain ``C``. Its antisymmetric part cancels the
            Coriolis term.

    References:
        [EQ-AERO-HOVER-001].

    """

    position: Matrix
    velocity: Matrix


@_equation("EQ-AERO-HOVER-001")
def _decay(value: float) -> float:
    """Return a non-negative decay rate.

    References:
        [EQ-AERO-HOVER-001]. No equation is evaluated.

    """
    rate = _real(value, name="decay_rate")
    if rate < 0.0:
        raise ValueError("decay_rate must be non-negative")
    return rate


@_equation("EQ-AERO-HOVER-002")
@_scientific_method(
    "uncertis.hover_gain_budget", operation="orbit.hovering.gain_budget"
)
def hover_gain_budget(
    spin_rate: float,
    decay_rate: float,
    density: float = 0.0,
    *,
    gravitational_constant: float = GRAVITATIONAL_CONSTANT,
) -> float:
    """Return the smallest trace of the position gain for a decay rate.

    Args:
        spin_rate: Spin rate ``w`` of the body, non-negative.
        decay_rate: Rate ``s`` at which every error must decay at least.
        density: Mass density at the point, zero outside the body.
        gravitational_constant: Constant of gravitation in matching units.

    Returns:
        ``2 w^2 - 4 pi G_N rho + 3 s^2``. It is negative where the body's own
        gravity already holds the point.

    Raises:
        ValueError: If an argument is negative, the constant is not positive
            or the result exceeds the floating-point range.

    Equation:
        [EQ-AERO-HOVER-002].

    References:
        [EQ-AERO-HOVER-002].

    """
    spin = _real(spin_rate, name="spin_rate")
    rho = _real(density, name="density")
    constant = _real(gravitational_constant, name="gravitational_constant")
    decay = _decay(decay_rate)
    if spin < 0.0 or rho < 0.0:
        raise ValueError("spin_rate and density must be non-negative")
    if constant <= 0.0:
        raise ValueError("gravitational_constant must be positive")
    gravity = 4.0 * math.pi * constant * rho
    terms = (2.0 * spin * spin, -gravity, 3.0 * decay * decay)
    if not all(math.isfinite(term) for term in terms):
        raise ValueError("the gain exceeds the floating-point range")
    return math.fsum(terms)


@_equation("EQ-AERO-HOVER-001")
@_source("REF-WANG-XU-2015", where="Abstract", relation="background")
@_scientific_method("uncertis.hover_feedback", operation="orbit.hovering.feedback")
def hover_feedback(
    force_jacobian: Sequence[Sequence[float]],
    spin: Sequence[float],
    decay_rate: float,
) -> HoverGains:
    """Return the gains that hold a point with the smallest gain trace.

    ``K = H + s^2 I`` and ``C = 2 s I - 2 [w]x`` turn the motion into
    ``x'' + 2 s x' + s^2 x = 0``, critically damped in every direction.

    Args:
        force_jacobian: Symmetric 3 x 3 Jacobian ``G`` of the gravitational
            acceleration at the point, without the centrifugal term.
        spin: Angular velocity vector ``w`` of the frame, in the axes of
            ``G``.
        decay_rate: Decay rate ``s``, positive.

    Returns:
        The two gains. The trace of the position gain equals
        :func:`hover_gain_budget` when ``G`` satisfies Poisson's equation.

    Raises:
        ValueError: If a shape is wrong, a value is not finite, ``G`` is not
            symmetric to 1e-9 of its largest entry, the decay rate is not
            positive or a gain exceeds the floating-point range.

    Equation:
        [EQ-AERO-HOVER-001].

    References:
        [EQ-AERO-HOVER-001], [REF-WANG-XU-2015].

    """
    g = [[_real(c, name="force_jacobian") for c in row] for row in force_jacobian]
    w = [_real(c, name="spin") for c in spin]
    if len(g) != 3 or any(len(row) != 3 for row in g) or len(w) != 3:
        raise ValueError("force_jacobian must be 3 x 3 and spin a 3-vector")
    s = _decay(decay_rate)
    if s == 0.0:
        raise ValueError("decay_rate must be positive")
    largest = max(abs(c) for row in g for c in row)
    for i in range(3):
        for j in range(i):
            if abs(g[i][j] - g[j][i]) > 1e-9 * largest:
                raise ValueError("force_jacobian must be symmetric")
    diagonal = math.fsum(c * c for c in w) + s * s
    position = tuple(
        tuple(
            0.5 * (g[i][j] + g[j][i]) - w[i] * w[j] + (diagonal if i == j else 0.0)
            for j in range(3)
        )
        for i in range(3)
    )
    a, b, c = (2.0 * value for value in w)
    velocity = (
        (2.0 * s, c, -b),
        (-c, 2.0 * s, a),
        (b, -a, 2.0 * s),
    )
    if not all(math.isfinite(v) for row in position + velocity for v in row):
        raise ValueError("the gains exceed the floating-point range")
    return HoverGains(position=position, velocity=velocity)
