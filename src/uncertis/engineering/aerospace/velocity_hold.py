"""Holding a point near a rotating body with velocity feedback.

Small errors at a point that rotates with the body obey
``x'' + 2 w x x' = H x - K x - C x'`` [EQ-AERO-HOVER-001]. Here the velocity
gain ``C`` may be any real matrix, so it can add energy in some directions. The
product of the six modes is ``det(K - H)`` whatever ``C`` is, and that is the
only obstacle [EQ-AERO-VHOLD-001]:

* if ``det(K - H) < 0``, one error grows for every velocity gain;
* if ``det(K - H) > 0``, velocity feedback can hold the point, and the fastest
  rate at which all modes can decay is ``det(K - H)^(1/6)``.

With ``K = 0`` no position measurement is used. Triangular libration points and
points above the synchronous radius over the equator can be held this way.
Collinear libration points and points below the synchronous radius of a sphere
cannot. For those a position gain along one axis is enough. It must be larger
than the smallest eigenvalue of ``H`` in size, by as little as wanted if a slow
decay is enough, and no gain with a smaller norm works [EQ-AERO-VHOLD-002]. It
may push the spacecraft away from the point: two unstable directions can be
held together by velocity feedback, one cannot.

This is active feedback that may add energy, not friction. With a velocity gain
that only takes energy out, no point outside a rotating body can be held
without a position gain [EQ-AERO-HOVER-002].

The statements are proved in Lean
(``formal/StatsLabFormal/VelocityHold.lean``). For symmetric matrices the best rate
is due to [REF-FREITAS-LANCASTER-1999]. A rule that changes with time is not
bound by the determinant; see
:mod:`uncertis.engineering.aerospace.velocity_targeting`.

Assumptions and validity.
    Those of :mod:`uncertis.engineering.aerospace.hover_gain` except the one on
    the velocity gain. ``H`` must be known: an error of ``H`` as large as the
    smallest eigenvalue of ``K - H`` in size can stop the hold for every ``C``.
    At the Earth-Moon triangular points that is 1 percent of the largest one.
    The velocity gain is not the smallest possible one, and large gains make the
    region of linear motion small. Velocity feedback leaves a constant position
    offset under a constant disturbance.

Units are free but must be consistent.

Experimental (added in 0.28).

References:
    [EQ-AERO-VHOLD-001], [EQ-AERO-VHOLD-002], [EQ-AERO-HOVER-001],
    [REF-UDWADIA-2020],
    [REF-FREITAS-LANCASTER-1999].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.engineering.aerospace._shared import real as _real
from uncertis.engineering.aerospace.hover_gain import HoverGains
from uncertis.numerics.linalg import Matrix, Vector, symmetric_eigen

__all__ = ["one_axis_position_gain", "velocity_hold_feedback", "velocity_hold_limit"]


@_equation("EQ-AERO-HOVER-001")
def _symmetric(value: Sequence[Sequence[float]], name: str) -> list[list[float]]:
    """Return a finite symmetric 3 x 3 matrix.

    References:
        [EQ-AERO-HOVER-001]. No equation is evaluated.

    """
    a = [[_real(c, name=name) for c in row] for row in value]
    if len(a) != 3 or any(len(row) != 3 for row in a):
        raise ValueError(f"{name} must be 3 x 3")
    largest = max(abs(c) for row in a for c in row)
    for i in range(3):
        for j in range(i):
            if abs(a[i][j] - a[j][i]) > 1e-9 * largest:
                raise ValueError(f"{name} must be symmetric")
    return [[0.5 * a[i][j] + 0.5 * a[j][i] for j in range(3)] for i in range(3)]


@_equation("EQ-AERO-HOVER-001")
def _stiffness(
    force_jacobian: Sequence[Sequence[float]],
    spin: Sequence[float],
    position: Sequence[Sequence[float]] | None,
) -> tuple[Vector, Matrix, list[float]]:
    """Return the eigenvalues and axes of ``K - H`` and the spin vector.

    References:
        [EQ-AERO-HOVER-001].

    """
    g = _symmetric(force_jacobian, "force_jacobian")
    w = [_real(c, name="spin") for c in spin]
    if len(w) != 3:
        raise ValueError("spin must be a 3-vector")
    k = [[0.0] * 3] * 3 if position is None else _symmetric(position, "position")
    square = math.fsum(c * c for c in w)
    if not math.isfinite(square):
        raise ValueError("the stiffness exceeds the floating-point range")
    stiffness = tuple(
        tuple(
            math.fsum((k[i][j], -g[i][j], w[i] * w[j], -square if i == j else 0.0))
            for j in range(3)
        )
        for i in range(3)
    )
    if not all(math.isfinite(c) for row in stiffness for c in row):
        raise ValueError("the stiffness exceeds the floating-point range")
    values, axes = symmetric_eigen(stiffness)
    return values, axes, w


@_equation("EQ-AERO-VHOLD-001")
def _limit(values: Sequence[float]) -> float:
    """Return the sixth root of a positive product of three values, else zero.

    References:
        [EQ-AERO-VHOLD-001].

    """
    if sum(v < 0.0 for v in values) % 2 or any(v == 0.0 for v in values):
        return 0.0
    return math.exp(math.fsum(math.log(abs(v)) for v in values) / 6.0)


@_equation("EQ-AERO-VHOLD-001")
@_scientific_method(
    "uncertis.velocity_hold_limit", operation="orbit.hovering.velocity_hold_limit"
)
def velocity_hold_limit(
    force_jacobian: Sequence[Sequence[float]],
    spin: Sequence[float],
    position: Sequence[Sequence[float]] | None = None,
) -> float:
    """Return the fastest decay rate that velocity feedback can give.

    Args:
        force_jacobian: Symmetric 3 x 3 Jacobian ``G`` of the gravitational
            acceleration at the point, without the centrifugal term.
        spin: Angular velocity vector ``w`` of the frame, in the axes of
            ``G``.
        position: Symmetric position gain ``K``; none by default.

    Returns:
        ``det(K - H)^(1/6)``, or zero if the determinant is not positive. No
        velocity gain makes every error decay faster, and with zero none makes
        every error decay.

    Raises:
        ValueError: If a shape is wrong, a value is not finite, a matrix is
            not symmetric to 1e-9 of its largest entry or ``K - H`` exceeds the
            floating-point range.

    Equation:
        [EQ-AERO-VHOLD-001].

    References:
        [EQ-AERO-VHOLD-001].

    """
    return _limit(_stiffness(force_jacobian, spin, position)[0])


@_equation("EQ-AERO-VHOLD-001")
def _coefficients(values: Sequence[float], damping: Matrix) -> list[float]:
    """Return the coefficients of ``det(z^2 + z C + diag(values))``, exactly.

    They are those of ``z^5`` down to ``z``, rounded once from rational
    arithmetic.

    References:
        [EQ-AERO-VHOLD-001].

    """
    s = [Fraction(v) for v in values]
    c = [[Fraction(v) for v in row] for row in damping]
    pairs = ((0, 1, 2), (0, 2, 1), (1, 2, 0))
    minors = [c[i][i] * c[j][j] - c[i][j] * c[j][i] for i, j, _ in pairs]
    determinant = sum(
        c[0][i] * (c[1][j] * c[2][k] - c[1][k] * c[2][j])
        for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1))
    )
    exact = (
        c[0][0] + c[1][1] + c[2][2],
        sum(s) + sum(minors),
        determinant + sum(c[k][k] * (s[i] + s[j]) for i, j, k in pairs),
        sum(
            s[i] * s[j] + minor * s[k]
            for (i, j, k), minor in zip(pairs, minors, strict=True)
        ),
        sum(c[k][k] * s[i] * s[j] for i, j, k in pairs),
    )
    return [float(value) for value in exact]


@_equation("EQ-AERO-VHOLD-001")
def _ordered_damping(values: Sequence[float], poly: Sequence[float]) -> Matrix:
    """Return ``C`` with ``det(z^2 + z C + diag(values)) = poly(z)``.

    The first and the last value must differ and the middle one must not be
    zero. One product of off-diagonal entries is zero. The middle diagonal entry
    is free; a golden-section search around the best point of a coarse grid
    picks the one with the smallest gain.

    References:
        [EQ-AERO-VHOLD-001].

    """
    a, b, c = values
    _, p1, p2, p3, p4, p5, _ = poly
    gap = c - a

    def build(y: float) -> Matrix:
        """Return the gain for the middle diagonal entry ``y``.

        References:
            [EQ-AERO-VHOLD-001].

        """
        rest = (p5 - y * a * c) / b
        x = (rest - (p1 - y) * a) / gap
        w = ((p1 - y) * c - rest) / gap
        first = math.fsum((a, b, c, x * y, x * w, y * w, -p2))
        second = math.fsum((a * b, a * c, b * c, x * y * c, x * w * b, y * w * a, -p4))
        p = (second - first * a) / gap
        r = (first * c - second) / gap
        q = math.fsum(
            (
                p3,
                -x * y * w,
                -x * (b + c),
                -y * (a + c),
                -w * (a + b),
                p * w,
                r * x,
            )
        )
        # Rescaling the axes keeps the modes; it makes the gain small.
        u = v = 1.0
        for _ in range(40):
            u = math.sqrt(max(math.hypot(p, q / v), 1e-100))
            v = math.sqrt(max(math.hypot(r, q / u), 1e-100))
        return ((x, u, 0.0), (p / u, y, v), (q / u / v, r / v, w))

    def size(y: float) -> float:
        """Return the Frobenius norm of the gain.

        References:
            [EQ-AERO-VHOLD-001].

        """
        return math.hypot(*(value for row in build(y) for value in row))

    center = min((0.125 * i for i in range(-64, 65)), key=size)
    lower, upper = center - 0.125, center + 0.125
    golden = 0.5 * (math.sqrt(5.0) - 1.0)
    for _ in range(25):
        step = golden * (upper - lower)
        if size(upper - step) < size(lower + step):
            upper = lower + step
        else:
            lower = upper - step
    return build(0.5 * (lower + upper))


@_equation("EQ-AERO-VHOLD-001")
def _dampings(values: Sequence[float], modes: Sequence[float]) -> list[Matrix]:
    """Return some ``C`` with ``det(z^2 + z C + diag(values)) = prod(z + modes)``.

    ``modes`` are a geometric sequence with the same product as ``values``, near
    one in size. The construction depends on the order of the axes. Each
    well-conditioned order gives one result, kept if its exact characteristic
    polynomial is right.

    References:
        [EQ-AERO-VHOLD-001].

    """
    poly = [1.0]
    for mode in modes:
        poly = [p + mode * q for p, q in zip([*poly, 0.0], [0.0, *poly], strict=True)]
    # Equal stiffness on all axes: modes pair up with the product ``values[i]``.
    found = [
        tuple(
            tuple(modes[i] + modes[5 - i] if i == j else 0.0 for j in range(3))
            for i in range(3)
        )
    ]
    orders = ((0, 1, 2), (1, 0, 2), (0, 2, 1))
    weights = [abs(values[m] * (values[n] - values[k])) for k, m, n in orders]
    for order, weight in zip(orders, weights, strict=True):
        if weight > 1e-6 * max(weights):
            inner = _ordered_damping([values[k] for k in order], poly)
            place = [order.index(k) for k in range(3)]
            found.append(
                tuple(
                    tuple(inner[place[i]][place[j]] for j in range(3)) for i in range(3)
                )
            )
    return [
        gain
        for gain in found
        if all(math.isfinite(value) for row in gain for value in row)
        and all(
            abs(have - want) <= 1e-9 * want
            for have, want in zip(_coefficients(values, gain), poly[1:6], strict=True)
        )
    ]


@_equation("EQ-AERO-VHOLD-001")
@_source("REF-UDWADIA-2020", where="Result 3", relation="background")
@_scientific_method(
    "uncertis.velocity_hold_feedback",
    operation="orbit.hovering.velocity_hold_feedback",
)
def velocity_hold_feedback(
    force_jacobian: Sequence[Sequence[float]],
    spin: Sequence[float],
    decay_rate: float,
    position: Sequence[Sequence[float]] | None = None,
) -> HoverGains:
    """Return a velocity gain that makes every error decay at a given rate.

    The six modes are real and form a geometric sequence that starts at the
    decay rate. Its product is ``det(K - H)``. At the fastest rate they all
    coincide. Errors then decay like ``e^(-s t)`` times a power of ``t`` and the
    modes react strongly to errors of the model, so a rate well below
    :func:`velocity_hold_limit` is advisable.

    Args:
        force_jacobian: Symmetric 3 x 3 Jacobian ``G`` of the gravitational
            acceleration at the point, without the centrifugal term.
        spin: Angular velocity vector ``w`` of the frame, in the axes of
            ``G``.
        decay_rate: Decay rate ``s`` of the slowest mode, positive.
        position: Symmetric position gain ``K``; none by default. See
            :func:`one_axis_position_gain`.

    Returns:
        The position gain as given and the velocity gain.

    Raises:
        ValueError: If a matrix or vector is refused by
            :func:`velocity_hold_limit`, the decay rate is not positive or
            exceeds that limit, the smallest eigenvalue of ``K - H`` is below
            1e-10 of the largest one or the gain found does not give the wanted
            modes, or a gain exceeds the floating-point range.

    Equation:
        [EQ-AERO-VHOLD-001].

    References:
        [EQ-AERO-VHOLD-001], [REF-UDWADIA-2020, Result 3].

    """
    rate = _real(decay_rate, name="decay_rate")
    if rate <= 0.0:
        raise ValueError("decay_rate must be positive")
    values, axes, spin_vector = _stiffness(force_jacobian, spin, position)
    limit = _limit(values)
    if rate > limit * (1.0 + 1e-12):
        raise ValueError("decay_rate exceeds the limit of velocity feedback")
    if min(abs(v) for v in values) < 1e-10 * max(abs(v) for v in values):
        raise ValueError("the stiffness is too ill-conditioned for velocity feedback")
    ratio = max(limit / rate, 1.0) ** 0.4
    a, b, c = (2.0 * value for value in spin_vector)
    coriolis = ((0.0, -c, b), (c, 0.0, -a), (-b, a, 0.0))
    found = [
        tuple(
            tuple(
                limit
                * math.fsum(
                    axes[i][m] * inner[m][n] * axes[j][n]
                    for m in range(3)
                    for n in range(3)
                )
                - coriolis[i][j]
                for j in range(3)
            )
            for i in range(3)
        )
        for inner in _dampings(
            [v / limit / limit for v in values],
            [rate / limit * ratio**i for i in range(6)],
        )
    ]
    if not found:
        raise ValueError("the stiffness is too ill-conditioned for velocity feedback")
    # The first order of the axes gave the smaller excursions at the libration
    # points; another one is used where the first needs over twice the gain.
    sizes = [math.hypot(*(v for row in g for v in row)) for g in found]
    velocity = next(
        g for g, size in zip(found, sizes, strict=True) if size <= 2.0 * min(sizes)
    )
    if not all(math.isfinite(value) for row in velocity for value in row):
        raise ValueError("the gains exceed the floating-point range")
    gain = (
        ((0.0,) * 3,) * 3
        if position is None
        else tuple(tuple(row) for row in _symmetric(position, "position"))
    )
    return HoverGains(position=gain, velocity=velocity)


@_equation("EQ-AERO-VHOLD-002")
@_scientific_method(
    "uncertis.one_axis_position_gain", operation="orbit.hovering.one_axis_position_gain"
)
def one_axis_position_gain(
    force_jacobian: Sequence[Sequence[float]],
    spin: Sequence[float],
    decay_rate: float,
) -> Matrix:
    """Return a one-axis position gain that lets velocity feedback hold a point.

    The gain acts along the eigenvector of ``H`` whose eigenvalue ``l`` is the
    smallest in size. It is ``l + l s^6 / |det H|``, so that
    :func:`velocity_hold_limit` becomes the decay rate ``s``. Any position gain
    that lets velocity feedback hold the point stretches some direction by more
    than ``|l|``; as ``s`` tends to zero the gain returned approaches that
    bound. For a given ``s`` a gain on several axes can have a smaller norm. The
    part above ``l`` is also the largest error of ``H`` that can be tolerated
    along this axis, so a larger ``s`` buys a margin. A negative gain pushes away
    from the point.

    Args:
        force_jacobian: Symmetric 3 x 3 Jacobian ``G`` of the gravitational
            acceleration at the point, without the centrifugal term.
        spin: Angular velocity vector ``w`` of the frame, in the axes of
            ``G``.
        decay_rate: Decay rate ``s`` that velocity feedback must be able to
            reach, positive.

    Returns:
        The position gain ``K``, of rank one. It is zero if velocity feedback
        alone reaches the rate.

    Raises:
        ValueError: If a matrix or vector is refused by
            :func:`velocity_hold_limit`, the decay rate is not positive,
            ``H`` is singular, velocity feedback alone holds the point at a
            smaller rate only, the part of the gain above ``l`` is below 1e-9
            of it, or the gain exceeds the floating-point range.

    Equation:
        [EQ-AERO-VHOLD-002].

    References:
        [EQ-AERO-VHOLD-002].

    """
    rate = _real(decay_rate, name="decay_rate")
    if rate <= 0.0:
        raise ValueError("decay_rate must be positive")
    values, axes, _ = _stiffness(force_jacobian, spin, None)
    if any(v == 0.0 for v in values):
        raise ValueError("the effective force Jacobian is singular")
    limit = _limit(values)
    if limit >= rate:
        return ((0.0,) * 3,) * 3
    if limit > 0.0:
        raise ValueError("velocity feedback alone holds the point more slowly")
    m = min(range(3), key=lambda i: abs(values[i]))
    size = math.exp(math.fsum(math.log(abs(v)) for v in values) / 6.0)
    ratio = 6.0 * math.log(rate / size)
    if ratio < math.log(1e-9):
        raise ValueError("decay_rate is too small to be resolved")
    if ratio > 700.0:
        raise ValueError("the gain exceeds the floating-point range")
    gain = -values[m] * (1.0 + math.exp(ratio))
    result = tuple(
        tuple(gain * axes[i][m] * axes[j][m] for j in range(3)) for i in range(3)
    )
    if not all(math.isfinite(value) for row in result for value in row):
        raise ValueError("the gain exceeds the floating-point range")
    return result
