"""The Airy function ``Ai`` and its derivative on the real line.

``y'' = x y``; ``Ai`` is the solution that falls for large ``x``. It describes light
near a shadow, waves at a turning point, and the largest eigenvalue of a random matrix.

References:
    [REF-NIST-DLMF].

"""

from __future__ import annotations

import math
from typing import Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source

__all__ = ["airy", "airy_step"]

# ``Ai(0) = 3^(-2/3)/Gamma(2/3)`` and ``Ai'(0) = -3^(-1/3)/Gamma(1/3)``.
_VALUE: Final = 0.35502805388781723926
_SLOPE: Final = -0.25881940379280679841
_STEP: Final = 0.13


@_equation("EQ-SPECIAL-AIRY-001")
@_source("REF-NIST-DLMF", where=None, relation="background")
def airy(x: float) -> tuple[float, float]:
    """Return ``Ai(x)`` and ``Ai'(x)``.

    For ``x >= 0`` the trapezoidal rule is applied to an integral without oscillation
    that converges like ``exp(-c/h)``. For ``x < 0`` power series of the differential
    equation lead from zero to ``x``.

    Args:
        x: A finite number, at least ``-1000``.

    Raises:
        ValueError: If ``x`` is out of range.

    References:
        [EQ-SPECIAL-AIRY-001], [REF-NIST-DLMF]. No other equation is evaluated.

    """
    z = float(x)
    if not (math.isfinite(z) and z >= -1000.0):
        raise ValueError("x must be finite and at least -1000")
    return _falling(z) if z >= 0.0 else _waving(z)


@_equation("EQ-SPECIAL-AIRY-001")
def _falling(x: float) -> tuple[float, float]:
    """Return both values for ``x >= 0`` from an integral.

    With ``z = t + i s`` in ``1/(2 pi) integral exp(i (z^3/3 + x z)) dz`` the integrand
    becomes ``exp(s^3/3 - x s) exp(-s t^2) cos(t^3/3 + (x - s^2) t)``.

    References:
        [EQ-SPECIAL-AIRY-001]. No other equation is evaluated.

    """
    s = max(1.0, math.sqrt(x))
    height = s**3 / 3.0 - x * s
    if height < -745.0:
        return 0.0, -0.0
    turn = x - s * s if s == 1.0 else 0.0
    value, slope = 0.5, 0.5 * s
    values, slopes = [value], [slope]
    count = math.ceil(math.sqrt(40.0 / s) / _STEP)
    for k in range(1, count + 1):
        t = k * _STEP
        phase = t * (t * t / 3.0 + turn)
        weight = math.exp(-s * t * t)
        wave = math.cos(phase)
        values.append(weight * wave)
        slopes.append(weight * (s * wave + t * math.sin(phase)))
    size = math.exp(height) * _STEP / math.pi
    return size * math.fsum(values), -size * math.fsum(slopes)


@_equation("EQ-SPECIAL-AIRY-001")
def _waving(x: float) -> tuple[float, float]:
    """Return both values for ``x < 0`` by steps with power series.

    At ``c`` the coefficients obey ``(k + 1)(k + 2) y_(k+2) = c y_k + y_(k-1)``.

    References:
        [EQ-SPECIAL-AIRY-001]. No other equation is evaluated.

    """
    steps = math.ceil(-2.0 * x)
    h = x / steps
    y, slope = _VALUE, _SLOPE
    for j in range(steps):
        # Large arguments turn fast, so the step is divided further.
        parts = 1 + int(abs(h) * math.sqrt(-j * h) / 1.5)
        c0 = j * h
        for i in range(parts):
            y, slope = airy_step(c0 + i * h / parts, h / parts, y, slope)
    return y, slope


@_equation("EQ-SPECIAL-AIRY-001")
def airy_step(c: float, h: float, y: float, slope: float) -> tuple[float, float]:
    """Return a solution of ``y'' = x y`` and its slope at ``c + h``.

    Args:
        c: The place where the solution is known.
        h: The step, not zero and at most about one in size.
        y: The value at ``c``.
        slope: The derivative at ``c``.

    References:
        [EQ-SPECIAL-AIRY-001]. No other equation is evaluated.

    """
    terms = [y, slope * h, 0.5 * c * y * h * h]
    k = 1
    while k < 60:
        fresh = (c * h * h * terms[k] + h**3 * terms[k - 1]) / ((k + 1) * (k + 2))
        terms.append(fresh)
        k += 1
        if abs(fresh) + abs(terms[-2]) <= 1e-18 * (abs(y) + abs(slope * h)):
            break
    return math.fsum(terms), math.fsum(n * v for n, v in enumerate(terms)) / h
