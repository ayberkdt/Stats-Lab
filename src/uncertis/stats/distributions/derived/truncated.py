"""Truncation of a continuous law to an interval (ADR-0059).

The base law may be any object with the structural marginal interface; see
:mod:`uncertis.stats.distributions.derived._wrapped` for the optional methods it may
add.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.core.validation import (
    require_non_negative_integer,
    require_probability,
)
from uncertis.numerics.quadrature.gauss_kronrod import (
    G7_WEIGHTS,
    K15_NODES,
    K15_WEIGHTS,
)
from uncertis.stats.distributions._base import (
    ContinuousDistribution,
    _quantile_integral,
)
from uncertis.stats.distributions._continuous import (
    brent_increasing,
    log_diff_exp,
    open_unit,
    safe_log,
)
from uncertis.stats.distributions.derived._wrapped import (
    _check_law,
    _finite_point,
    _isf,
    _log_pdf,
    _sf,
)

# A tail difference is formed from the probabilities themselves only while the
# larger tail is a normal double and the difference keeps at least this
# fraction of it (so at most about three digits are lost to cancellation).
_LINEAR_FLOOR = 1e-290
_CANCELLATION = 1e-3
# Largest ratio ``(big - small)/big`` for which the interval mass is integrated
# from the density instead of being read off the two log tails.
_LOG_HALF = -math.log(2.0)
_PANEL_DEPTH = 8
_PANEL_TOLERANCE = 1e-13


@_equation("EQ-DIST-TRUNC-001")
def _linear_difference_ok(big: float, small: float) -> bool:
    """Return whether ``big - small`` is accurate when formed from probabilities.

    Args:
        big: Larger tail probability.
        small: Smaller tail probability.

    Returns:
        ``True`` if ``big`` is a normal double and the difference keeps at
        least ``1e-3`` of it.

    References:
        [EQ-DIST-TRUNC-001]. No new equation.

    """
    return big >= _LINEAR_FLOOR and big - small >= _CANCELLATION * big


@_equation("EQ-DIST-BASE-006")
def _log_cdf_of(law: Any, x: float) -> float:
    """Return ``log F(x)`` from ``law.log_cdf`` or ``log law.cdf``.

    Args:
        law: Base law.
        x: Point, possibly infinite.

    Returns:
        ``log F(x)``.

    References:
        [EQ-DIST-BASE-006]. No new equation.

    """
    if x == -math.inf:
        return -math.inf
    if x == math.inf:
        return 0.0
    method = getattr(law, "log_cdf", None)
    if method is not None:
        return float(method(x))
    return safe_log(float(law.cdf(x)))


@_equation("EQ-DIST-BASE-006")
def _log_sf_of(law: Any, x: float) -> float:
    """Return ``log S(x)`` from ``law.log_sf`` or ``log`` of its survival function.

    Args:
        law: Base law.
        x: Point, possibly infinite.

    Returns:
        ``log S(x)``.

    References:
        [EQ-DIST-BASE-006]. No new equation.

    """
    if x == math.inf:
        return -math.inf
    if x == -math.inf:
        return 0.0
    method = getattr(law, "log_sf", None)
    if method is not None:
        return float(method(x))
    return safe_log(_sf(law, x))


@_source("REF-PIESSENS-QUADPACK-1983", where=None, relation="background")
def _log_density_integral(law: Any, lower: float, upper: float) -> float | None:
    """Return ``log int_lower^upper f`` by adaptive Gauss-Kronrod (7, 15) panels.

    The density is evaluated through its logarithm and scaled by its largest
    first-panel value, so that a mass far below the smallest double is still
    represented. A panel is accepted when its Gauss-Kronrod difference is below
    ``1e-13`` of its value; ``None`` is returned if the panels do not settle
    within the depth limit or a density value is not finite.

    Args:
        law: Base law with a (log) density.
        lower: Finite lower end.
        upper: Finite upper end, above ``lower``.

    Returns:
        The log integral, or ``None``.

    References:
        [REF-PIESSENS-QUADPACK-1983]. No new equation.

    """
    scale: list[float] = []

    def panel(centre: float, half: float) -> tuple[float, float] | None:
        """Return the Kronrod value and the Gauss-Kronrod difference of a panel.

        References:
            [REF-PIESSENS-QUADPACK-1983]. No new equation.

        """
        points = [centre]
        for node in K15_NODES[:-1]:
            points.extend((centre - half * node, centre + half * node))
        logs = [_log_pdf(law, point) for point in points]
        if any(math.isnan(v) or v == math.inf for v in logs):
            return None
        if not scale:
            scale.append(max(logs))
            if scale[0] == -math.inf:
                return None
        shift = scale[0]
        try:
            values = [math.exp(v - shift) for v in logs]
        except OverflowError:
            return None
        kronrod = K15_WEIGHTS[-1] * values[0]
        gauss = G7_WEIGHTS[-1] * values[0]
        for node_index in range(len(K15_NODES) - 1):
            pair = values[1 + 2 * node_index] + values[2 + 2 * node_index]
            kronrod += K15_WEIGHTS[node_index] * pair
            if node_index % 2 == 1:
                gauss += G7_WEIGHTS[node_index // 2] * pair
        return half * kronrod, half * abs(kronrod - gauss)

    def refine(centre: float, half: float, depth: int) -> list[float] | None:
        """Return the accepted panel values on ``[centre - half, centre + half]``.

        References:
            [REF-PIESSENS-QUADPACK-1983]. No new equation.

        """
        result = panel(centre, half)
        if result is None:
            return None
        value, error = result
        if error <= _PANEL_TOLERANCE * abs(value):
            return [value]
        if depth >= _PANEL_DEPTH:
            return None
        left = refine(centre - 0.5 * half, 0.5 * half, depth + 1)
        right = refine(centre + 0.5 * half, 0.5 * half, depth + 1)
        if left is None or right is None:
            return None
        return left + right

    half_width = 0.5 * (upper - lower)
    pieces = refine(lower + half_width, half_width, 0)
    if pieces is None:
        return None
    total = math.fsum(pieces)
    if not total > 0.0:
        return None
    return scale[0] + math.log(total)


@dataclass(frozen=True, slots=True)
class Truncated(ContinuousDistribution):
    """A continuous law conditioned on ``lower <= X <= upper`` (one side may be open).

    With ``Z = F(upper) - F(lower)`` (formed from survival probabilities
    when ``F(lower) > 1/2``, so upper-tail truncation keeps its accuracy):
    ``f_T = f / Z`` on the interval, ``F_T(x) = (F(x) - F(lower)) / Z`` and
    ``Q_T(p) = Q(F(lower) + p Z)`` (or ``isf(S(lower) - p Z)`` in the upper
    half). The mean and variance are computed by tanh-sinh quadrature of the
    truncated quantile function and are ``nan`` if it does not converge.

    Where the retained mass is not a safe difference of two base values (a
    window far narrower than the spacing of the base probabilities, a tail below
    the smallest double, tails that round to one double), the mass is formed in
    log space or from the density, the distribution functions are evaluated in
    log space, and the quantile and inverse survival function are found by
    solving ``F_T(x) = p`` instead of evaluating ``Q(F(lower) + p Z)``. Such a
    window is refused only if it carries no mass even in log space. The
    probabilities of these laws carry about ``1e-13`` relative rounding (the
    size of a logarithm near 700), and their quantiles agree with a
    high-precision reference to about ``1e-9`` of the window width, down to the
    spacing of the doubles at the location of the window (a window of width
    ``1e-8`` at ``-3`` is resolved to about ``4e-8`` of its width). The mean
    and variance integrate that quantile, so they inherit its accuracy.

    Args:
        base: Continuous base law with the marginal interface.
        lower: Lower bound (``-inf`` for none).
        upper: Upper bound (``inf`` for none), with ``lower < upper``.

    References:
        [REF-JKB-1994, Chapter 13], [REF-CASELLA-BERGER-2002, Section 1.3].

    """

    base: Any
    lower: float = -math.inf
    upper: float = math.inf
    _tails: tuple[float, float, float, float] = field(
        init=False, repr=False, compare=False
    )
    _log_z: float = field(init=False, repr=False, compare=False)
    _z_direct: bool = field(init=False, repr=False, compare=False)

    @_equation("EQ-DIST-TRUNC-001")
    def __post_init__(self) -> None:
        """Validate the bounds and the retained probability mass.

        Raises:
            TypeError: If the base lacks the marginal interface.
            ValueError: If ``lower >= upper``, a bound is NaN, or the interval
                carries zero probability (also in log space: a window that the
                base law's log tails and density report as empty). A tiny or
                deep-tail window whose mass is positive but below the
                resolution of the base probabilities is accepted.

        References:
            [EQ-DIST-TRUNC-001]. No new equation.

        """
        _check_law(self.base, "base")
        low, high = float(self.lower), float(self.upper)
        if math.isnan(low) or math.isnan(high) or not low < high:
            raise ValueError("bounds must satisfy lower < upper")
        object.__setattr__(self, "lower", low)
        object.__setattr__(self, "upper", high)
        base = self.base
        tails = (
            0.0 if low == -math.inf else float(base.cdf(low)),
            1.0 if low == -math.inf else _sf(base, low),
            1.0 if high == math.inf else float(base.cdf(high)),
            0.0 if high == math.inf else _sf(base, high),
        )
        object.__setattr__(self, "_tails", tails)
        mass = self._mass
        if math.isnan(mass):
            raise ValueError("the truncation interval has zero probability")
        big, small = (tails[1], tails[3]) if self._upper_side else (tails[2], tails[0])
        direct = _linear_difference_ok(big, small)
        if direct:
            log_mass = math.log(mass)
        else:
            # The retained mass is a small difference of tails, the tails
            # themselves are tiny, or the two tails round to the same double:
            # form it from the log tails or the density. Only a window that
            # carries nothing in log space either is refused.
            log_mass = self._log_window(low, high)
            if not math.isfinite(log_mass):
                if not mass > 0.0:
                    raise ValueError(
                        "the truncation interval has zero probability (or less "
                        "than the base law can represent)"
                    )
                log_mass = math.log(mass)
        object.__setattr__(self, "_z_direct", direct)
        object.__setattr__(self, "_log_z", log_mass)

    @property
    @_equation("EQ-DIST-TRUNC-001")
    def _lower_cdf(self) -> float:
        """Return ``F(lower)``.

        References:
            [EQ-DIST-TRUNC-001]. No new equation.

        """
        return self._tails[0]

    @property
    @_equation("EQ-DIST-TRUNC-001")
    def _lower_sf(self) -> float:
        """Return ``S(lower)``.

        References:
            [EQ-DIST-TRUNC-001]. No new equation.

        """
        return self._tails[1]

    @property
    @_equation("EQ-DIST-TRUNC-001")
    def _upper_side(self) -> bool:
        """Return whether the interval lies in the upper half (``F(lower) > 1/2``).

        References:
            [EQ-DIST-TRUNC-001]. No new equation.

        """
        return self._lower_cdf > 0.5

    @property
    @_equation("EQ-DIST-TRUNC-001")
    @_source("REF-JKB-1994", where="Chapter 13", relation="background")
    def _mass(self) -> float:
        """Return ``Z = P(lower <= X <= upper)``.

        Equation:
            [EQ-DIST-TRUNC-001].

        References:
            [REF-JKB-1994, Chapter 13].

        """
        if self._upper_side:
            return self._tails[1] - self._tails[3]
        return self._tails[2] - self._tails[0]

    @_equation("EQ-DIST-BASE-006")
    @_equation("EQ-DIST-TRUNC-001")
    @_source("REF-JKB-1994", where="Chapter 13", relation="background")
    @_source("REF-PIESSENS-QUADPACK-1983", where=None, relation="background")
    def _log_window(self, lower: float, upper: float) -> float:
        """Return ``log P(lower < X < upper)`` of the base law without cancellation.

        The difference is taken on the side where the base tail is small
        (survival functions in the upper half, distribution functions in the
        lower half) in log space, so a tail below the smallest double is still
        represented. If the two log tails are close (the window holds less than
        half of the larger tail) the mass is integrated from the density in
        log scale instead of subtracting nearly equal logarithms.

        Args:
            lower: Lower end, possibly ``-inf``.
            upper: Upper end above ``lower``, possibly ``inf``.

        Returns:
            Log mass of the window; ``-inf`` if it carries none. Log tails that
            round to the same double no longer mean an empty window: the density
            is integrated.

        Equation:
            [EQ-DIST-TRUNC-001], [EQ-DIST-BASE-006].

        References:
            [REF-JKB-1994, Chapter 13], [REF-PIESSENS-QUADPACK-1983].

        """
        base = self.base
        if lower == -math.inf:
            return _log_cdf_of(base, upper)
        if upper == math.inf:
            return _log_sf_of(base, lower)
        if _log_sf_of(base, lower) < _LOG_HALF:
            big, small = _log_sf_of(base, lower), _log_sf_of(base, upper)
        else:
            big, small = _log_cdf_of(base, upper), _log_cdf_of(base, lower)
        if small == -math.inf:
            return big
        if not small < big:
            # The two log tails round to the same double although the window
            # may carry a mass far below their spacing: integrate the density.
            integral = _log_density_integral(base, lower, upper)
            return -math.inf if integral is None else integral
        difference = log_diff_exp(big, small)
        if small - big <= _LOG_HALF:
            return difference
        integral = _log_density_integral(base, lower, upper)
        if integral is None:
            return difference
        # The two tails differ by the rounding of their logarithms divided by
        # the retained fraction; a larger gap means the density integral and
        # the tails describe different laws, and the tails are kept.
        fraction = -math.expm1(small - big)
        allowance = 64.0 * 2.0**-52 * max(1.0, abs(big)) / fraction + 1e-12
        return integral if abs(integral - difference) <= allowance else difference

    @_source(
        "REF-UNCERTIS-VALIDATION",
        where="docs/references.md#ref-uncertis-validation",
        relation="background",
    )
    def _inside(self, x: float) -> float:
        """Validate ``x`` and return it.

        References:
            Project validation policy [REF-UNCERTIS-VALIDATION].
            No equation is evaluated.

        """
        return _finite_point(x)

    @_equation("EQ-DIST-TRUNC-001")
    @_source("REF-JKB-1994", where="Chapter 13", relation="background")
    def log_pdf(self, x: float) -> float:
        """Return ``log f(x) - log Z`` inside the bounds, ``-inf`` outside.

        Equation:
            [EQ-DIST-TRUNC-001].

        References:
            [REF-JKB-1994, Chapter 13].

        """
        point = self._inside(x)
        if point < self.lower or point > self.upper:
            return -math.inf
        return _log_pdf(self.base, point) - self._log_z

    @_equation("EQ-DIST-TRUNC-001")
    @_source("REF-JKB-1994", where="Chapter 13", relation="background")
    def pdf(self, x: float) -> float:
        """Return ``f(x) / Z`` inside the bounds, ``0`` outside.

        Equation:
            [EQ-DIST-TRUNC-001].

        References:
            [REF-JKB-1994, Chapter 13].

        """
        point = self._inside(x)
        if point < self.lower or point > self.upper:
            return 0.0
        if not self._z_direct:
            log_density = self.log_pdf(point)
            return math.exp(log_density) if log_density > -745.2 else 0.0
        return float(self.base.pdf(point)) / self._mass

    @_equation("EQ-DIST-TRUNC-001")
    @_source("REF-JKB-1994", where="Chapter 13", relation="background")
    def cdf(self, x: float) -> float:
        """Return ``(F(x) - F(lower)) / Z`` clipped to ``[0, 1]``.

        Equation:
            [EQ-DIST-TRUNC-001].

        References:
            [REF-JKB-1994, Chapter 13].

        """
        point = self._inside(x)
        if point <= self.lower:
            return 0.0
        if point >= self.upper:
            return 1.0
        if self._upper_side:
            tail = _sf(self.base, point)
            big, small = self._lower_sf, tail
        else:
            tail = float(self.base.cdf(point))
            big, small = tail, self._lower_cdf
        if self._z_direct and _linear_difference_ok(big, small):
            if self._upper_side:
                value = (self._lower_sf - tail) / self._mass
            else:
                value = (tail - self._lower_cdf) / self._mass
            return min(max(value, 0.0), 1.0)
        return self._probability_from_log(self._log_window(self.lower, point))

    @_equation("EQ-DIST-TRUNC-001")
    @_source("REF-JKB-1994", where="Chapter 13", relation="background")
    def sf(self, x: float) -> float:
        """Return ``(F(upper) - F(x)) / Z`` clipped to ``[0, 1]``.

        Equation:
            [EQ-DIST-TRUNC-001].

        References:
            [REF-JKB-1994, Chapter 13].

        """
        point = self._inside(x)
        if point <= self.lower:
            return 1.0
        if point >= self.upper:
            return 0.0
        if self._upper_side:
            tail = _sf(self.base, point)
            big, small = tail, self._tails[3]
        else:
            tail = float(self.base.cdf(point))
            big, small = self._tails[2], tail
        if self._z_direct and _linear_difference_ok(big, small):
            if self._upper_side:
                value = (tail - self._tails[3]) / self._mass
            else:
                value = (self._tails[2] - tail) / self._mass
            return min(max(value, 0.0), 1.0)
        return self._probability_from_log(self._log_window(point, self.upper))

    @_equation("EQ-DIST-TRUNC-001")
    @_source("REF-JKB-1994", where="Chapter 13", relation="background")
    def _probability_from_log(self, log_window: float) -> float:
        """Return ``exp(log_window - log Z)`` clipped to ``[0, 1]``.

        Args:
            log_window: Log base mass of a sub-window of the truncation interval.

        Returns:
            Conditional probability of the sub-window.

        Equation:
            [EQ-DIST-TRUNC-001].

        References:
            [REF-JKB-1994, Chapter 13].

        """
        value = log_window - self._log_z
        return min(math.exp(value), 1.0) if value > -745.2 else 0.0

    @_equation("EQ-DIST-BASE-006")
    @_equation("EQ-DIST-TRUNC-001")
    @_source("REF-JKB-1994", where="Chapter 13", relation="background")
    def _log_cdf_deep(self, x: float, value: float) -> float:
        """Return ``log F_T(x)`` from the log-space window mass.

        Args:
            x: Finite real point.
            value: The truncated ``cdf(x)``, below the log-tail switch.

        Returns:
            ``log F_T(x)``; ``-inf`` at or below the lower bound.

        Equation:
            [EQ-DIST-TRUNC-001], [EQ-DIST-BASE-006].

        References:
            [REF-JKB-1994, Chapter 13].

        """
        if x <= self.lower:
            return -math.inf
        if x >= self.upper:
            return 0.0
        return min(self._log_window(self.lower, x) - self._log_z, 0.0)

    @_equation("EQ-DIST-BASE-006")
    @_equation("EQ-DIST-TRUNC-001")
    @_source("REF-JKB-1994", where="Chapter 13", relation="background")
    def _log_sf_deep(self, x: float, value: float) -> float:
        """Return ``log S_T(x)`` from the log-space window mass.

        Args:
            x: Finite real point.
            value: The truncated ``sf(x)``, below the log-tail switch.

        Returns:
            ``log S_T(x)``; ``-inf`` at or above the upper bound.

        Equation:
            [EQ-DIST-TRUNC-001], [EQ-DIST-BASE-006].

        References:
            [REF-JKB-1994, Chapter 13].

        """
        if x >= self.upper:
            return -math.inf
        if x <= self.lower:
            return 0.0
        return min(self._log_window(x, self.upper) - self._log_z, 0.0)

    @_equation("EQ-DIST-TRUNC-001")
    @_source("REF-JKB-1994", where="Chapter 13", relation="background")
    def quantile(self, probability: float) -> float:
        """Return ``Q(F(lower) + p Z)`` (or ``isf(S(lower) - p Z)``), clamped.

        Where that target would lose the small mass to rounding (see the class
        description) the equation ``F_T(x) = p`` is solved instead, from the
        distribution function for ``p <= 1/2`` and from the survival function
        for ``p > 1/2``.

        Equation:
            [EQ-DIST-TRUNC-001].

        References:
            [REF-JKB-1994, Chapter 13].

        """
        p = require_probability(probability, name="probability")
        if p == 0.0:
            return (
                self.lower if self.lower > -math.inf else float(self.base.quantile(0.0))
            )
        if p == 1.0:
            return (
                self.upper if self.upper < math.inf else float(self.base.quantile(1.0))
            )
        if not self._z_direct:
            if p <= 0.5:
                return self._invert(p, upper_tail=False)
            return self._invert(1.0 - p, upper_tail=True)
        if self._upper_side:
            target = self._lower_sf - p * self._mass
            value = _isf(self.base, max(target, 0.0))
        else:
            target = self._lower_cdf + p * self._mass
            value = float(self.base.quantile(min(target, 1.0)))
        return min(max(value, self.lower), self.upper)

    @_equation("EQ-DIST-ISF-001")
    @_equation("EQ-DIST-TRUNC-001")
    @_source("REF-JKB-1994", where="Chapter 13", relation="background")
    def isf(self, probability: float) -> float:
        """Return the truncated inverse survival function ``Q_T(1 - q)``.

        Solved from the survival function where the plain target would lose the
        small mass to rounding, as for :meth:`quantile`.

        Equation:
            [EQ-DIST-TRUNC-001], [EQ-DIST-ISF-001].

        References:
            [REF-JKB-1994, Chapter 13].

        """
        q = require_probability(probability, name="probability")
        if q == 1.0:
            # ``isf(S(lower))`` of the base need not round back to ``lower``.
            return self.quantile(0.0)
        if not self._z_direct:
            if q == 0.0:
                return self.quantile(1.0)
            if q <= 0.5:
                return self._invert(q, upper_tail=True)
            return self._invert(1.0 - q, upper_tail=False)
        if self._upper_side:
            if q == 0.0:
                return self.quantile(1.0)
            value = _isf(self.base, self._tails[3] + q * self._mass)
            return min(max(value, self.lower), self.upper)
        return self.quantile(1.0 - q)

    @_equation("EQ-DIST-INV-001")
    @_equation("EQ-DIST-TRUNC-001")
    @_source("REF-BRENT-1973", where="Chapter 4", relation="background")
    def _invert(self, probability: float, *, upper_tail: bool) -> float:
        """Solve ``F_T(x) = probability`` (or ``S_T(x) = probability``) for ``x``.

        Used where the retained mass is not a safe difference of two base
        values (a tiny window, a deep tail, or tails that round to one double),
        so that ``Q(F(lower) + p Z)`` would lose the small mass to rounding. The
        distribution function of this law is evaluated in log space, and Brent's
        method is run on the monotone residual ``F_T(x) / p - 1`` (or
        ``1 - S_T(x) / q``) over a map of ``[0, 1]`` onto the window, so a
        window of width ``1e-300`` is resolved as well as one of width ``1``. A
        half-infinite window is mapped from its finite bound, ``x = lower +
        s t / (1 - t)`` or ``x = upper - s t / (1 - t)``, so that the mass
        next to the bound sits at small ``t``, where the root finder works
        to a relative tolerance. The length ``s`` is the larger of ``|bound|``
        and the interquartile range of the base law (1 if neither is a
        positive finite number): it follows the unit of length of the law, so
        ``Normal(0, 1e-40)`` beyond ``38.5e-40`` is inverted like
        ``Normal(0, 1)`` beyond ``38.5``.

        Args:
            probability: Probability in ``(0, 1)``.
            upper_tail: Solve for the survival function instead.

        Returns:
            The point, clamped to the bounds; accurate to about ``1e-9`` of the
            window width for a finite window.

        Equation:
            [EQ-DIST-TRUNC-001], [EQ-DIST-INV-001].

        References:
            [REF-BRENT-1973, Chapter 4].

        """
        lower, upper = self.lower, self.upper
        # A base law with bounded support puts the whole mass of a window that
        # reaches beyond it on the part inside the support; map that part only.
        support_low = float(self.base.quantile(0.0))
        support_high = float(self.base.quantile(1.0))
        if math.isfinite(support_low) and support_low > lower:
            lower = support_low
        if math.isfinite(support_high) and support_high < upper:
            upper = support_high
        both = math.isfinite(lower) and math.isfinite(upper)
        width = upper - lower
        # Only the upper bound is finite: the map runs downwards from it.
        reverse = not math.isfinite(lower)
        anchor = upper if reverse else lower
        spread = 0.5 * float(self.base.quantile(0.75)) - 0.5 * float(
            self.base.quantile(0.25)
        )
        scale = max(abs(anchor), 2.0 * spread if math.isfinite(spread) else 0.0)
        if not 0.0 < scale < math.inf:
            scale = 1.0

        def point(t: float) -> float:
            """Map ``t`` in ``[0, 1]`` monotonically onto the window.

            References:
                [REF-BRENT-1973, Chapter 4]. No new equation.

            """
            if both:
                x = (
                    lower + t * width
                    if math.isfinite(width)
                    else (lower * (1.0 - t) + upper * t)
                )
            elif reverse:
                x = upper - scale * t / (1.0 - t) if t < 1.0 else -math.inf
            else:
                x = lower + scale * t / (1.0 - t) if t < 1.0 else math.inf
            return min(max(x, lower), upper)

        def residual(t: float) -> float:
            """Return the residual at ``t``, increasing in ``t``.

            References:
                [REF-BRENT-1973, Chapter 4]. No new equation.

            """
            x = point(t)
            if upper_tail:
                value = 0.0 if x == math.inf else 1.0 if x == -math.inf else self.sf(x)
                increasing_in_x = 1.0 - value / probability
            else:
                value = 1.0 if x == math.inf else 0.0 if x == -math.inf else self.cdf(x)
                increasing_in_x = value / probability - 1.0
            return -increasing_in_x if reverse else increasing_in_x

        first, last = (upper, lower) if reverse else (lower, upper)
        r_low = residual(0.0)
        r_high = residual(1.0)
        if r_low >= 0.0:
            return first if math.isfinite(first) else point(0.0)
        if r_high <= 0.0:
            return last if math.isfinite(last) else point(1.0)
        t = brent_increasing(residual, 0.0, 1.0, r_low, r_high)
        return point(t)

    @property
    @_equation("EQ-DIST-BASE-001")
    @_source("REF-JKB-1994", where="Chapter 13", relation="background")
    def mean(self) -> float:
        """Return ``E[X | lower <= X <= upper]`` by quantile-space quadrature.

        Equation:
            [EQ-DIST-BASE-001].

        References:
            [REF-JKB-1994, Chapter 13].

        """
        return _quantile_integral(self, lambda x: x, 1.0)

    @property
    @_equation("EQ-DIST-BASE-001")
    @_source("REF-JKB-1994", where="Chapter 13", relation="background")
    def variance(self) -> float:
        """Return the truncated variance by quantile-space quadrature.

        Equation:
            [EQ-DIST-BASE-001].

        References:
            [REF-JKB-1994, Chapter 13].

        """
        mean = self.mean
        if not math.isfinite(mean):
            return math.nan
        return _quantile_integral(self, lambda x: (x - mean) ** 2, 1.0)

    @_equation("EQ-DIST-TRUNC-001")
    @_source("REF-DEVROYE-1986", where="Chapter II", relation="background")
    def sample(
        self, size: int = 1, *, seed: int | RandomStream | None = None
    ) -> tuple[float, ...]:
        """Draw truncated variates by inversion (no rejection).

        Args:
            size: Number of observations, with ``size >= 0``.
            seed: Integer seed, :class:`~uncertis.core.RandomStream`, or
                ``None`` for fresh operating-system entropy.

        Returns:
            Tuple of pseudo-random observations inside the bounds.

        Equation:
            [EQ-DIST-TRUNC-001].

        References:
            [REF-DEVROYE-1986, Chapter II].

        """
        count = require_non_negative_integer(size, name="size")
        generator = resolve_stream(seed).generator()
        return tuple(self.quantile(open_unit(generator)) for _ in range(count))
