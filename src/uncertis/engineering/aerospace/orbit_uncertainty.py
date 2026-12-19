"""Orbit uncertainty propagation with a rule that is fine along the drift direction.

Over many revolutions the dominant nonlinearity of a propagated Cartesian
state is the along-track drift: the mean anomaly grows as ``M = M0 + n(a) t``
with the mean motion ``n(a) = sqrt(mu / a^3)``, so the state is a rapidly
oscillating function of the semi-major axis ``a`` and, to first order, of one
combination of the initial state, the gradient of ``a``
[EQ-AERO-ORBUQ-001]. A product of a Gauss-Hermite rule along that whitened
direction and a positive low-degree rule on the complement
(:func:`uncertis.measurement.directional_gaussian_rule`) resolves the drift
with few points and keeps every weight positive.

Measured accuracy (two-body plus J2, RK4 with 400 steps per period, LEO with
``a = 7000 km``, ``e = 0.01``, ``i = 50 deg``, initial standard deviations 1 km
and 1 m/s per axis, 100 periods; error of the propagated mean in units of the
reference standard deviations): 2.5e-8 with 150 points (15 line points,
complement degree three), against 7.0e-5 for the fully symmetric degree-nine
rule (429 points) and 2.9e-4 for the positive degree-seven rule (137 points).
With 3 km and 3 m/s: 2.6e-7 with 310 points (31 line points) against 6.7e-2
for degree nine. The reference rules (61 and 91 line points, degree-seven
complement) agreed to 1e-11 and, on 2e4 Monte Carlo samples, within the
sampling error.

Not provided: a propagator (the caller supplies ``propagate``), perturbation
models, non-elliptic orbits, and the collision probability itself (see the
warning of :func:`orbital_cubature_transform`).

References:
    [EQ-AERO-ORBUQ-001], [EQ-MEAS-FUS-156], [REF-ADURTHI-2018].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method, source
from uncertis.measurement.estimation.directional_cubature import (
    directional_cubature_transform,
)
from uncertis.measurement.estimation.positive_cubature import PositiveCubatureMoments
from uncertis.numerics.linalg.dense import Vector

__all__ = ["orbital_cubature_transform", "semi_major_axis_gradient"]

_MU_EARTH = 398600.4418


@_equation("EQ-AERO-ORBUQ-001")
@scientific_method(
    "uncertis.semi_major_axis_gradient", operation="orbit.state.sma_gradient"
)
def semi_major_axis_gradient(
    position: Sequence[float], velocity: Sequence[float], mu: float = _MU_EARTH
) -> Vector:
    """Return the gradient of the two-body semi-major axis with respect to the state.

    With ``a = 1 / (2 / r - v.v / mu)``, ``d a / d r_vec = 2 a^2 r_vec / r^3``
    and ``d a / d v_vec = 2 a^2 v_vec / mu``.

    Args:
        position: Position vector ``r_vec`` (three entries), in the length
            unit of ``mu``.
        velocity: Velocity vector ``v_vec`` (three entries), in the matching
            speed unit.
        mu: Gravitational parameter, default Earth's in km^3/s^2 (pair it with
            km and km/s).

    Returns:
        The six entries ``(d a / d r_vec, d a / d v_vec)``.

    Raises:
        ValueError: If a vector does not have three finite entries, the
            position is zero, ``mu`` is not positive and finite, or the orbit
            is not elliptic (``a`` not positive and finite).

    Equation:
        [EQ-AERO-ORBUQ-001].

    References:
        [EQ-AERO-ORBUQ-001]; the vis-viva relation, classical.

    """
    r_vec = tuple(float(c) for c in position)
    v_vec = tuple(float(c) for c in velocity)
    if len(r_vec) != 3 or len(v_vec) != 3:
        raise ValueError("position and velocity must have three entries")
    if any(not math.isfinite(c) for c in r_vec + v_vec):
        raise ValueError("position and velocity must be finite")
    if not math.isfinite(mu) or mu <= 0.0:
        raise ValueError("mu must be positive and finite")
    r = math.sqrt(math.fsum(c * c for c in r_vec))
    if r == 0.0:
        raise ValueError("position must be non-zero")
    speed2 = math.fsum(c * c for c in v_vec)
    inverse_a = 2.0 / r - speed2 / mu
    if not inverse_a > 0.0:
        raise ValueError("the orbit must be elliptic (semi-major axis positive)")
    a = 1.0 / inverse_a
    if not math.isfinite(a):
        raise ValueError("the semi-major axis must be finite")
    return tuple(2.0 * a * a * c / r**3 for c in r_vec) + tuple(
        2.0 * a * a * c / mu for c in v_vec
    )


@_equation("EQ-AERO-ORBUQ-001")
@_equation("EQ-MEAS-FUS-156")
@scientific_method(
    "uncertis.orbital_cubature_transform", operation="orbit.state.moments"
)
@source(
    "REF-ADURTHI-2018",
    where="Introduction",
    review="locator_checked",
    relation="background",
    note="Positive-weight nonproduct cubature prior work.",
)
def orbital_cubature_transform(
    propagate: Callable[[Vector], Sequence[float]],
    mean: Sequence[float],
    covariance: Sequence[Sequence[float]],
    *,
    mu: float = _MU_EARTH,
    line_points: int = 15,
    complement_degree: int = 3,
) -> PositiveCubatureMoments:
    """Propagate a Gaussian orbit state with a rule fine along the drift direction.

    The direction is the gradient of the semi-major axis at the mean state
    (:func:`semi_major_axis_gradient`), whitened by the Cholesky factor of the
    covariance; the rule is
    :func:`uncertis.measurement.directional_cubature_transform`. Units must
    match ``mu``: the default is km, km/s and km^3/s^2.

    Warning (measured): the Cartesian mean of a long-propagated orbit
    distribution lies off the orbit, so these moments must not be fed into a
    Gaussian 2-D collision-probability formula. In two-body tests with drift up
    to 0.75 rad that combination underestimated the probability of collision
    by factors of 3.4 to 370, while the linearized (state-transition-matrix)
    covariance about the nominal trajectory agreed with Monte Carlo within
    3.1%.
    Use the propagated moments for filtering, covariance realism and moment
    summaries; compute the probability of collision from the nominal-trajectory
    linearization or by Monte Carlo.

    Args:
        propagate: Map from the initial 6-state (position, velocity) to the
            propagated state or any vector of observables.
        mean: Initial state, six entries (position then velocity).
        covariance: Initial covariance, 6 x 6, positive semidefinite.
        mu: Gravitational parameter, in the units of the state (default
            398600.4418 km^3/s^2).
        line_points: Gauss-Hermite points along the drift direction, 2 to 100.
        complement_degree: Degree three, five or seven of the positive rule on
            the five-dimensional complement, which has 10, 42 or 83 points;
            the total is ``line_points`` times that (150 by default).

    Returns:
        The propagated mean, covariance (positive semidefinite),
        cross-covariance with the initial state and number of propagations.

    Raises:
        ValueError: If the mean is not a 6-state, shapes disagree, the orbit
            is not elliptic, the covariance is not positive semidefinite or
            ``propagate`` returns vectors of unequal length.

    Equation:
        [EQ-AERO-ORBUQ-001], [EQ-MEAS-FUS-156].

    References:
        [EQ-AERO-ORBUQ-001], [EQ-MEAS-FUS-156], [REF-ADURTHI-2018].

    """
    state = tuple(float(c) for c in mean)
    if len(state) != 6:
        raise ValueError("mean must be a 6-state (position, velocity)")
    gradient = semi_major_axis_gradient(state[:3], state[3:], mu)
    return directional_cubature_transform(
        propagate, state, covariance, gradient, line_points, complement_degree
    )
