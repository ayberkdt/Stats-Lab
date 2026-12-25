"""Integrals and derivatives whose order is not a whole number.

References:
    [EQ-FRAC-DEF-001], [EQ-FRAC-DEF-002], [EQ-FRAC-GL-001], [REF-DIETHELM-2010],
    [REF-LUBICH-1986].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, finite_real, positive_real
from uncertis.numerics.fractional.mittag_leffler import reciprocal_gamma
from uncertis.numerics.quadrature.gauss import power_gauss_rule

__all__ = [
    "SampledDerivative",
    "fractional_derivative",
    "fractional_integral",
    "sampled_derivative",
]

Function = Callable[[float], float]


@_equation("EQ-FRAC-DEF-001")
@_source("REF-DIETHELM-2010", where=None, relation="background")
def fractional_integral(
    function: Function, order: float, at: float, *, start: float = 0.0, nodes: int = 40
) -> float:
    """Return the integral of order ``a`` from ``start`` to ``at``.

    It is ``integral_start^t (t - s)^(a - 1) f(s) ds / Gamma(a)``. For ``a = 1`` it is
    the ordinary integral, for ``a = 2`` the integral of the integral.

    Args:
        function: A function that is smooth on the interval.
        order: The positive number ``a``.
        at: The end of the interval.
        start: Its start.
        nodes: Number of nodes of the rule. The error falls faster than any power of it
            if the function has no kinks.

    Raises:
        ValueError: If ``order`` is not positive or ``at`` lies before ``start``.

    References:
        [EQ-FRAC-DEF-001], [REF-DIETHELM-2010]. A Gauss rule whose weight is the power
        of the distance.

    """
    a = positive_real(order, "order")
    span = _span(at, start)
    if span == 0.0:
        return 0.0
    places, weights = power_gauss_rule(nodes, a - 1.0)
    values = _values(function, [start + span * r for r in places])
    mean = math.fsum(w * v for v, w in zip(values, weights, strict=True))
    return float(span**a * reciprocal_gamma(a + 1.0) * mean)


@_equation("EQ-FRAC-DEF-001")
@_equation("EQ-FRAC-DEF-002")
@_source("REF-DIETHELM-2010", where=None, relation="background")
def fractional_derivative(
    function: Function,
    order: float,
    at: float,
    *,
    start: float = 0.0,
    kind: str = "caputo",
    nodes: int = 40,
) -> float:
    """Return the derivative of order ``a`` between zero and one at a time.

    There are two of them. That of Caputo vanishes for a constant, like the ordinary
    one. That of Riemann and Liouville does not: it treats the start as a jump from zero
    to ``f(start)`` and is larger by ``f(start) (t - start)^(-a) / Gamma(1 - a)``.

    Args:
        function: A function that is smooth on the interval. Its derivative is not
            needed.
        order: The number ``a`` between zero and one. For larger orders take the
            derivative of order ``a - 1`` of the ordinary derivative.
        at: The time ``t``, later than ``start``.
        start: The time at which the memory begins.
        kind: ``"caputo"`` or ``"riemann-liouville"``.
        nodes: Number of nodes of the rule.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-FRAC-DEF-001], [EQ-FRAC-DEF-002], [REF-DIETHELM-2010]. After one integration
        by parts only differences ``f(t) - f(s)`` are left.

    """
    a = _between(order)
    if kind not in ("caputo", "riemann-liouville"):
        raise ValueError('kind must be "caputo" or "riemann-liouville"')
    span = _span(at, start)
    if span == 0.0:
        raise ValueError("the derivative needs a time after the start")
    places, weights = power_gauss_rule(nodes, -a)
    here, first, *values = _values(
        function, [at, start, *(start + span * r for r in places)]
    )
    slope = math.fsum(
        w * (here - v) / (span * (1.0 - r))
        for r, w, v in zip(places, weights, values, strict=True)
    )
    found = (here - first) * span**-a + a / (1.0 - a) * span ** (1.0 - a) * slope
    if kind == "riemann-liouville":
        found += first * span**-a
    return float(found * reciprocal_gamma(1.0 - a))


@dataclass(frozen=True)
class SampledDerivative:
    """The derivative of a series of samples, and how much noise it amplifies.

    Attributes:
        values: The derivative at every sample.
        gains: For every sample the standard deviation of its derivative if all samples
            have independent errors with the standard deviation one.

    References:
        [EQ-FRAC-GL-001].

    """

    values: tuple[float, ...]
    gains: tuple[float, ...]


@_equation("EQ-FRAC-GL-001")
@_source("REF-LUBICH-1986", where=None, relation="background")
def sampled_derivative(
    samples: Sequence[float], step: float, order: float, *, kind: str = "caputo"
) -> SampledDerivative:
    """Return the derivative of samples at even steps, with the sum of Grunwald.

    The error falls in proportion to the step. A negative order gives an integral.

    Args:
        samples: The values, the first one at the time at which the memory begins.
        step: The time between two samples.
        order: The number ``a`` below one.
        kind: ``"caputo"`` or ``"riemann-liouville"``; see ``fractional_derivative``.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-FRAC-GL-001], [REF-LUBICH-1986]. The weights are the coefficients of
        ``(1 - z)^a``.

    """
    h, a = positive_real(step, "step"), finite_real(order, "order")
    if not a <= 1.0:
        raise ValueError("order must be at most one")
    if kind not in ("caputo", "riemann-liouville"):
        raise ValueError('kind must be "caputo" or "riemann-liouville"')
    x = [finite_real(v, "samples") for v in samples]
    if not x:
        raise ValueError("samples must not be empty")
    relative = kind == "caputo" and a > 0.0
    base = x[0] if relative else 0.0
    shares = [1.0]
    for k in range(1, len(x)):
        shares.append(shares[-1] * (k - 1.0 - a) / k)
    scale = h**-a
    values = tuple(
        scale * math.fsum(shares[k] * (x[n - k] - base) for k in range(n + 1))
        for n in range(len(x))
    )
    gains: list[float] = []
    squares = total = 0.0
    for n, share in enumerate(shares):
        squares += share * share
        total += share
        gain = squares
        if relative:
            # The first sample enters twice: as the oldest one and as the base.
            gain = squares - 2.0 * share * total + total**2 if n else 0.0
        gains.append(scale * math.sqrt(max(gain, 0.0)))
    return SampledDerivative(values, tuple(gains))


@_equation("EQ-FRAC-DEF-001")
def _values(function: Function, times: Sequence[float]) -> list[float]:
    """Return the values of a function and refuse those that are not finite.

    References:
        [EQ-FRAC-DEF-001]. No other equation is evaluated.

    """
    found = [float(function(t)) for t in times]
    finite_entries(found, "the values of the function")
    return found


@_equation("EQ-FRAC-DEF-001")
def _span(at: float, start: float) -> float:
    """Return the length of the memory.

    References:
        [EQ-FRAC-DEF-001]. No other equation is evaluated.

    """
    span = finite_real(at, "at") - finite_real(start, "start")
    if span < 0.0:
        raise ValueError("at must not lie before start")
    return span


@_equation("EQ-FRAC-DEF-001")
def _between(order: float) -> float:
    """Return an order between zero and one.

    References:
        [EQ-FRAC-DEF-001]. No other equation is evaluated.

    """
    a = finite_real(order, "order")
    if not 0.0 < a < 1.0:
        raise ValueError("order must lie between zero and one")
    return a
