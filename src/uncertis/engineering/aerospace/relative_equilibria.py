"""Linear modes at an equilibrium of a uniformly rotating gravity field.

A point that is fixed in the frame of a body spinning at the constant rate
``w`` is an equilibrium: a libration point of the three-body problem, a
synchronous point of an asteroid, the origin of the relative motion about a
circular orbit. A small displacement obeys ``x'' + 2 w x x' = H x`` with
``H = G + |w|^2 I - w w'`` and ``G`` the Jacobian of the gravitational
acceleration [EQ-AERO-RELEQ-001].

Poisson's equation fixes the trace of ``G``, and with it the sum of the three
squared frequencies [EQ-AERO-RELEQ-002]::

    f1^2 + f2^2 + f3^2 = 2 |w|^2 + 4 pi G_N rho

The sum does not depend on the shape of the body, on the position of the
point or on the direction of the spin axis. Outside the mass it is
``2 |w|^2``. It gives the third frequency from two others, a test of computed
or published frequencies that needs no gravity model, and the local density
from three measured frequencies. For an axisymmetric body and a circular orbit
the rule is the known relation between the epicyclic frequencies
[REF-IGATA-2025], [REF-BOLLIMPALLI-2022].

All frequencies are angular, ``2 pi`` divided by the period. With ordinary
frequencies ``1 / period`` the density term is ``G_N rho / pi``.

Assumptions and validity.
    Constant spin rate and spin axis, no damping, a point-like test particle,
    motion linearised at the equilibrium, and a force per unit mass that depends
    only on the position in the rotating frame. A tumbling body and an eccentric
    binary are excluded. The sum rule also needs the force to be the gravity of
    the density ``rho``. A force that is uniform in the rotating frame, such as a
    constant thrust, does not change the sum. A stable verdict is linear: it is
    not a proof of nonlinear stability.

Units are free but must be consistent; densities use SI unless another
gravitational constant is given.

Experimental (added in 0.28).

References:
    [EQ-AERO-RELEQ-001], [EQ-AERO-RELEQ-002], [REF-SCHEERES-ETAL-2019-BENNU],
    [REF-IGATA-2025], [REF-BOLLIMPALLI-2022].

"""

from __future__ import annotations

import cmath
import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.engineering.aerospace._shared import real as _real

__all__ = [
    "GRAVITATIONAL_CONSTANT",
    "EquilibriumModes",
    "density_from_frequencies",
    "frequency_square_sum",
    "remaining_frequency",
    "rotating_equilibrium_modes",
]

GRAVITATIONAL_CONSTANT = 6.67430e-11
"""Newtonian constant of gravitation in m^3 kg^-1 s^-2 (CODATA 2018)."""

_STABILITY_TOLERANCE = 1e-9


@dataclass(frozen=True, slots=True)
class EquilibriumModes:
    """Modes of the linear motion at a rotating equilibrium.

    Attributes:
        squared_frequencies: The three values ``f^2 = -lambda^2``, by
            increasing real part. A negative value is an exponential pair and
            a complex pair is an oscillation of growing amplitude.
        stable: Whether the three values are real, positive and distinct, to
            a relative tolerance of 1e-9 of the scale of the problem. A
            repeated value is reported as not stable, because the motion may
            then grow linearly in time.
        square_sum: The sum required by the trace, ``2 |w|^2 - tr G``.

    References:
        [EQ-AERO-RELEQ-001].

    """

    squared_frequencies: tuple[complex, complex, complex]
    stable: bool
    square_sum: float


@_equation("EQ-AERO-RELEQ-001")
def _vector(value: Sequence[float], *, name: str) -> tuple[float, float, float]:
    """Return three finite entries.

    References:
        [EQ-AERO-RELEQ-001]. No equation is evaluated.

    """
    entries = tuple(_real(item, name=name) for item in value)
    if len(entries) != 3:
        raise ValueError(f"{name} must have three entries")
    return entries[0], entries[1], entries[2]


@_equation("EQ-AERO-RELEQ-001")
def _cubic_roots(a: float, b: float, c: float) -> tuple[complex, complex, complex]:
    """Return the roots of ``s^3 + a s^2 + b s + c``.

    References:
        [EQ-AERO-RELEQ-001]. Cardano's formula and its trigonometric form.

    """
    shift = a / 3.0
    p = b - a * shift
    q = 2.0 * shift**3 - shift * b + c
    if p < 0.0:
        radius = 2.0 * math.sqrt(-p / 3.0)
        argument = 3.0 * q / (p * radius)
        if abs(argument) <= 1.0:
            angle = math.acos(argument) / 3.0
            first, second, third = (
                complex(radius * math.cos(angle - 2.0 * math.pi * k / 3.0) - shift)
                for k in range(3)
            )
            return first, second, third
    discriminant = math.sqrt(max(0.0, 0.25 * q * q + (p / 3.0) ** 3))
    # The sign that adds, not cancels, gives the larger cube root.
    inner = -0.5 * q - math.copysign(discriminant, q)
    u = math.copysign(abs(inner) ** (1.0 / 3.0), inner)
    v = -p / (3.0 * u) if u != 0.0 else 0.0
    half = -0.5 * (u + v) - shift
    imaginary = 0.5 * math.sqrt(3.0) * (u - v)
    return complex(u + v - shift), complex(half, imaginary), complex(half, -imaginary)


@_equation("EQ-AERO-RELEQ-001")
@_scientific_method(
    "uncertis.rotating_equilibrium_modes", operation="orbit.equilibrium.modes"
)
def rotating_equilibrium_modes(
    force_jacobian: Sequence[Sequence[float]], spin: Sequence[float]
) -> EquilibriumModes:
    """Return the squared frequencies at an equilibrium of a rotating field.

    With ``H = G + |w|^2 I - w w'`` and ``s = lambda^2`` the characteristic
    equation is ``s^3 + (4 |w|^2 - tr H) s^2 + (e2(H) - 4 w'H w) s - det H = 0``.

    Args:
        force_jacobian: Symmetric 3 x 3 Jacobian ``G`` of the gravitational
            acceleration at the point, without the centrifugal term.
        spin: Angular velocity vector ``w`` of the frame, in the axes of
            ``G``.

    Returns:
        The modes, the linear stability verdict and the required sum.

    Raises:
        ValueError: If a shape is wrong, a value is not finite, ``G`` is not
            symmetric to 1e-9 of its largest entry, the squared spin rate is
            zero or infinite in floating point, or an entry of ``G`` is not
            below 1e50 times the squared spin rate.

    Equation:
        [EQ-AERO-RELEQ-001].

    References:
        [EQ-AERO-RELEQ-001].

    """
    rows = tuple(_vector(row, name="force_jacobian") for row in force_jacobian)
    if len(rows) != 3:
        raise ValueError("force_jacobian must have three rows")
    w = _vector(spin, name="spin")
    rate2 = math.fsum(c * c for c in w)
    if not 0.0 < rate2 < math.inf:
        raise ValueError("spin must be non-zero, with a finite square")
    largest = max(abs(c) for row in rows for c in row)
    if largest / rate2 >= 1e50:
        raise ValueError("force_jacobian is too large for the spin rate")
    for i in range(3):
        for j in range(i):
            if abs(rows[i][j] - rows[j][i]) > 1e-9 * largest:
                raise ValueError("force_jacobian must be symmetric")
    # Work in units of the spin rate, so the tolerance has a meaning.
    h = [
        [
            (0.5 * (rows[i][j] + rows[j][i]) - w[i] * w[j]) / rate2 + (i == j)
            for j in range(3)
        ]
        for i in range(3)
    ]
    trace = h[0][0] + h[1][1] + h[2][2]
    minors = (
        h[0][0] * h[1][1]
        - h[0][1] ** 2
        + h[0][0] * h[2][2]
        - h[0][2] ** 2
        + h[1][1] * h[2][2]
        - h[1][2] ** 2
    )
    quadratic = math.fsum(w[i] * h[i][j] * w[j] for i in range(3) for j in range(3))
    determinant = (
        h[0][0] * (h[1][1] * h[2][2] - h[1][2] ** 2)
        - h[0][1] * (h[0][1] * h[2][2] - h[1][2] * h[0][2])
        + h[0][2] * (h[0][1] * h[1][2] - h[1][1] * h[0][2])
    )
    roots = _cubic_roots(4.0 - trace, minors - 4.0 * quadratic / rate2, -determinant)
    values = sorted((-root for root in roots), key=lambda z: (z.real, z.imag))
    scale = max(1.0, *(abs(z) for z in values))
    limit = _STABILITY_TOLERANCE * scale
    stable = (
        all(abs(z.imag) <= limit and z.real > limit for z in values)
        and values[1].real - values[0].real > limit
        and values[2].real - values[1].real > limit
    )
    first, second, third = (complex(z * rate2) for z in values)
    return EquilibriumModes(
        squared_frequencies=(first, second, third),
        stable=stable,
        square_sum=2.0 * rate2 - math.fsum(rows[i][i] for i in range(3)),
    )


@_equation("EQ-AERO-RELEQ-002")
@_scientific_method(
    "uncertis.equilibrium_frequency_square_sum",
    operation="orbit.equilibrium.frequency_sum",
)
def frequency_square_sum(
    spin_rate: float,
    density: float = 0.0,
    *,
    gravitational_constant: float = GRAVITATIONAL_CONSTANT,
) -> float:
    """Return the sum of the three squared frequencies, ``2 w^2 + 4 pi G rho``.

    Args:
        spin_rate: Spin rate of the field, rad/s, positive.
        density: Mass density at the point, kg/m^3, zero outside the body.
        gravitational_constant: Constant of gravitation in matching units.

    Returns:
        The sum in rad^2/s^2.

    Raises:
        ValueError: If the spin rate or the constant is not positive or the
            density is negative.

    Equation:
        [EQ-AERO-RELEQ-002].

    References:
        [EQ-AERO-RELEQ-002].

    """
    rate = _real(spin_rate, name="spin_rate")
    rho = _real(density, name="density")
    constant = _real(gravitational_constant, name="gravitational_constant")
    if rate <= 0.0 or constant <= 0.0:
        raise ValueError("spin_rate and gravitational_constant must be positive")
    if rho < 0.0:
        raise ValueError("density must be non-negative")
    return 2.0 * rate * rate + 4.0 * math.pi * constant * rho


@_equation("EQ-AERO-RELEQ-002")
@_scientific_method(
    "uncertis.remaining_equilibrium_frequency",
    operation="orbit.equilibrium.remaining_frequency",
)
def remaining_frequency(spin_rate: float, first: float, second: float) -> complex:
    """Return the third frequency at a vacuum equilibrium from two others.

    Args:
        spin_rate: Spin rate of the field, positive.
        first: An angular frequency at the point, in the unit of
            ``spin_rate``.
        second: Another frequency at the point.

    Returns:
        ``sqrt(2 w^2 - f1^2 - f2^2)``. An imaginary value ``i g`` means that
        the third direction is unstable with growth rate ``g``.

    Raises:
        ValueError: If the spin rate is not positive or a frequency is
            negative.

    Equation:
        [EQ-AERO-RELEQ-002].

    References:
        [EQ-AERO-RELEQ-002].

    """
    f1 = _real(first, name="first")
    f2 = _real(second, name="second")
    if f1 < 0.0 or f2 < 0.0:
        raise ValueError("frequencies must be non-negative")
    return cmath.sqrt(frequency_square_sum(spin_rate) - f1 * f1 - f2 * f2)


@_equation("EQ-AERO-RELEQ-002")
@_scientific_method(
    "uncertis.density_from_equilibrium_frequencies",
    operation="orbit.equilibrium.local_density",
)
def density_from_frequencies(
    spin_rate: float,
    frequencies: Sequence[float],
    *,
    gravitational_constant: float = GRAVITATIONAL_CONSTANT,
) -> float:
    """Return the local mass density implied by three measured frequencies.

    Args:
        spin_rate: Spin rate of the field, rad/s, positive.
        frequencies: The three angular frequencies at the point, rad/s, of a
            body that moves under gravity alone.
        gravitational_constant: Constant of gravitation in matching units.

    Returns:
        ``(f1^2 + f2^2 + f3^2 - 2 w^2) / (4 pi G)`` in kg/m^3. The value is not
        clipped: a negative result measures the error of the inputs.

    Raises:
        ValueError: If there are not three non-negative frequencies or the
            spin rate or the constant is not positive.

    Equation:
        [EQ-AERO-RELEQ-002].

    References:
        [EQ-AERO-RELEQ-002].

    """
    values = _vector(frequencies, name="frequencies")
    if min(values) < 0.0:
        raise ValueError("frequencies must be non-negative")
    constant = _real(gravitational_constant, name="gravitational_constant")
    vacuum = frequency_square_sum(spin_rate, gravitational_constant=constant)
    excess = math.fsum([*(f * f for f in values), -vacuum])
    return excess / (4.0 * math.pi * constant)
