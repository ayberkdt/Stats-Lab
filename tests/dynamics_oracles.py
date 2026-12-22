"""Reference solutions of dynamical systems, computed with ``mpmath`` alone.

The systems are written here a second time and integrated by the Taylor method
of ``mpmath.odefun``, so nothing of the package is used. Published values carry
their source.
"""

from __future__ import annotations

import mpmath

#: Period and amplitude of the van der Pol oscillator for mu = 1, from three
#: Newton steps on the closing condition with ``solution`` at 42 digits. The
#: last correction was 6e-49.
VAN_DER_POL_PERIOD = "6.66328685932313018969968203048"
VAN_DER_POL_AMPLITUDE = "2.00861986087484313650964018836"

#: Orbit AB of the Lorenz system, Viswanath 2003 (Nonlinearity 16, Table 1).
LORENZ_AB_PERIOD = "1.558652210716175"
LORENZ_AB_STATE = (-13.763610682134, -19.578751942452, 27.0)

EARTH_MOON = 0.012150585609624


def van_der_pol(t, x):
    """Return the slopes of the van der Pol oscillator with mu = 1."""
    return [x[1], (1 - x[0] ** 2) * x[1] - x[0]]


def lorenz(t, x):
    """Return the slopes of the Lorenz system with the classical parameters."""
    return [
        10 * (x[1] - x[0]),
        x[0] * (28 - x[2]) - x[1],
        x[0] * x[1] - 8 * x[2] / mpmath.mpf(3),
    ]


def three_body(t, x):
    """Return the slopes of the planar restricted three-body problem."""
    mu = mpmath.mpf(EARTH_MOON)
    a, b, u, v = x
    r1 = ((a + mu) ** 2 + b**2) ** mpmath.mpf(1.5)
    r2 = ((a - 1 + mu) ** 2 + b**2) ** mpmath.mpf(1.5)
    return [
        u,
        v,
        2 * v + a - (1 - mu) * (a + mu) / r1 - mu * (a - 1 + mu) / r2,
        -2 * u + b - (1 - mu) * b / r1 - mu * b / r2,
    ]


def three_body_space(t, x):
    """Return the slopes of the restricted three-body problem in space."""
    mu = mpmath.mpf(EARTH_MOON)
    a, b, c, u, v, w = x
    r1 = ((a + mu) ** 2 + b**2 + c**2) ** mpmath.mpf(1.5)
    r2 = ((a - 1 + mu) ** 2 + b**2 + c**2) ** mpmath.mpf(1.5)
    pull = (1 - mu) / r1 + mu / r2
    return [
        u,
        v,
        w,
        2 * v + a - (1 - mu) * (a + mu) / r1 - mu * (a - 1 + mu) / r2,
        -2 * u + b - pull * b,
        -pull * c,
    ]


def solution(slopes, initial, time, digits: int = 30):
    """Return the state at a time with about ``digits`` digits."""
    with mpmath.workdps(digits + 5):
        run = mpmath.odefun(slopes, 0, [mpmath.mpf(v) for v in initial])
        return [+v for v in run(mpmath.mpf(time))]
