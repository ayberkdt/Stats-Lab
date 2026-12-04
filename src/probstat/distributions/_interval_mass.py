"""Log mass of a Gaussian interval and its derivatives, accurate far in the tails.

Internal kernel behind the quantized, censored and truncated readings of
:mod:`probstat.design.quantized_tails` and behind the repaired far-tail and
narrow-bin branches of the quantizer likelihoods. For ``Y ~ N(mu, sigma^2)`` and
an interval ``[a, b]`` it returns ``log P(a <= Y <= b)`` together with the
derivatives of that logarithm with respect to ``mu`` and ``sigma`` (the
derivatives of the mass, never of an integer code), for every placement of
the interval: far in one tail, straddling the centre, with an infinite end,
narrow, and a zero-width one.

Method (derived here, the series and the continued fraction are classical,
see the equation records). With ``A = (a - mu)/sigma`` and ``B = (b - mu)/
sigma`` carried as double-double numbers, the interval is mirrored so that
``A + B >= 0`` (the mass, ``d log mass / d sigma`` and, with a sign change,
``d log mass / d mu`` are unchanged by ``Y -> -Y``). Then ``phi(A) >= phi(B)``
and the mass is ``phi(A) T`` with ``T = int_0^w exp(-A s - s^2/2) ds`` and
``w = (b - a)/sigma``. The derivatives are ``(1/T)/sigma`` times
``1 - E`` and ``A (1 - E) - w E`` with ``E = exp(-w (A + B)/2) = phi(B)/phi(A)``;
``1 - E`` is taken with ``expm1`` of an argument formed from the width, so no
difference of nearly equal densities appears. ``T`` is

* a Taylor series in the width for narrow intervals (no difference of
  standardized points is formed),
* ``R(A) - R(B) E`` with the Mills ratio ``R = (1 - Phi)/phi`` for wide
  intervals in one tail (``R`` is ``sf/phi`` below 35 and a continued fraction
  above), and
* absent for wide intervals that contain the centre, where ``log1p`` of minus
  the two outer tails is used.

Common pitfalls:
    - The derivative of the log mass is a derivative of the interval mass.
      The integer code of a converter is not differentiable.
    - A log mass of ``-inf`` is reported with a status, never as the silent
      result of an underflowing probability.

Layer: ``distributions`` (1).

References:
    [EQ-MEAS-DES-137]. The Taylor series, the Mills ratio and its
    continued fraction are classical and were not read.

"""

from __future__ import annotations

import math
from typing import NamedTuple

from probstat.numerics._double_double import (
    LOG_SQRT_TWO_PI,
    dd_add,
    dd_div,
    two_product,
)
from probstat.numerics.gauss_kronrod import G7_WEIGHTS, K15_NODES, K15_WEIGHTS

from ._continuous import standard_normal_sf_dd, standardized_double_double

__all__ = [
    "DITHER_FAR_CORNER",
    "DITHER_MIN_CORNER",
    "INTERVAL_EMPTY",
    "INTERVAL_OK",
    "INTERVAL_UNREPRESENTABLE",
    "DitheredMass",
    "IntervalMass",
    "dithered_far_regime",
    "dithered_nearer_corner",
    "log_dithered_interval_mass",
    "log_gaussian_density",
    "log_gaussian_interval_mass",
    "log_interval_mass_value",
]

INTERVAL_OK = "ok"
INTERVAL_EMPTY = "empty"
INTERVAL_UNREPRESENTABLE = "unrepresentable"

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_NARROW = 0.5
_MILLS_SERIES_START = 35.0
_MILLS_TERMS = 40
_MAX_STANDARD = 1.8e154
_HUGE = 1e150
_CENTRE_PHI = 35.0
_NAN = math.nan


class IntervalMass(NamedTuple):
    """Log mass of a Gaussian interval and the derivatives of the logarithm.

    Attributes:
        log_mass: ``log(Phi(B) - Phi(A))``; ``-inf`` unless ``status`` is ok.
        d_mu: ``d log mass / d mu``, NaN unless ``status`` is ok.
        d_sigma: ``d log mass / d sigma``, NaN unless ``status`` is ok.
        status: ``"ok"``, ``"empty"`` (zero width) or ``"unrepresentable"``
            (the log mass lies below the smallest double).

    References:
        [EQ-MEAS-DES-137]. No mathematical equation is evaluated.

    """

    log_mass: float
    d_mu: float
    d_sigma: float
    status: str


def _log_phi(high: float, low: float) -> float:
    """Return ``log phi(z)`` of the double-double ``z = high + low``.

    Args:
        high: Leading part of ``z``.
        low: Trailing part of ``z``.

    Returns:
        ``-z^2/2 - log sqrt(2 pi)`` with ``z^2`` formed exactly.

    References:
        [EQ-MEAS-DES-137].

    """
    if abs(high) > _HUGE:
        # ``z^2`` would overflow before ``z^2 / 2`` does.
        return (-0.5 * high) * high - LOG_SQRT_TWO_PI[0]
    square, error = two_product(high, high)
    trailing = error + 2.0 * (high * low)
    return math.fsum(
        (-0.5 * square, -0.5 * trailing, -LOG_SQRT_TWO_PI[0], -LOG_SQRT_TWO_PI[1])
    )


def _phi(high: float, low: float) -> float:
    """Return ``phi(z)`` for ``|z| < 35`` with a correctly scaled exponent.

    Args:
        high: Leading part of ``z``.
        low: Trailing part of ``z``.

    Returns:
        The standard normal density, ``exp(-z^2/2)`` split so that the large
        part of the exponent is exact.

    References:
        [EQ-MEAS-DES-137].

    """
    square, error = two_product(high, high)
    trailing = error + 2.0 * (high * low)
    return math.exp(-0.5 * square) * math.exp(-0.5 * trailing) * _INV_SQRT_2PI


def _mills(high: float, low: float) -> float:
    """Return the Mills ratio ``(1 - Phi(z))/phi(z)`` for ``z >= 0``.

    Args:
        high: Leading part of ``z``, non-negative.
        low: Trailing part of ``z``.

    Returns:
        ``sf/phi`` below 35, the continued fraction
        ``1/(z + 1/(z + 2/(z + 3/(z + ...))))`` from there on.

    References:
        [EQ-MEAS-DES-137]. Classical formulas, not read.

    """
    if high < _MILLS_SERIES_START:
        return standard_normal_sf_dd((high, low)) / _phi(high, low)
    fraction = high
    for index in range(_MILLS_TERMS, 0, -1):
        fraction = high + index / fraction
    return 1.0 / fraction


def _series_total(anchor: float, width: float) -> float:
    """Return ``int_0^w exp(-anchor s - s^2/2) ds`` by its Taylor series.

    Args:
        anchor: Finite standardized start.
        width: Positive standardized width with ``width (|anchor| + width)``
            at most one half.

    Returns:
        The integral, which equals ``mass/phi(anchor)``.

    References:
        [EQ-DIST-TN-005], [EQ-MEAS-DES-137].

    """
    previous, current = 0.0, 1.0
    power = width
    total = width
    cutoff = 0.0
    small_terms = 0
    for order in range(1, 200):
        following = (-anchor * current - previous) / order
        power *= width
        term = following * power / (order + 1)
        total += term
        previous, current = current, following
        cutoff = 1e-17 * total
        if -cutoff <= term <= cutoff:
            small_terms += 1
            if small_terms == 2:
                break
        else:
            small_terms = 0
    return total


def _plain(edge: float, mu: float, sigma: float) -> float:
    """Return ``(edge - mu)/sigma`` in one rounding step, overflow as infinity.

    Args:
        edge: Edge, possibly infinite.
        mu: Finite mean.
        sigma: Positive standard deviation.

    Returns:
        The standardized edge used to choose the branch.

    References:
        [EQ-MEAS-DES-137]. No mathematical equation is evaluated.

    """
    if math.isinf(edge):
        return edge
    z = (edge - mu) / sigma
    return z if math.isfinite(z) else math.copysign(math.inf, edge - mu)


def _standardize(edge: float, mu: float, sigma: float) -> tuple[float, float]:
    """Return the double-double standardized edge, infinities kept.

    Args:
        edge: Edge, possibly infinite.
        mu: Finite mean.
        sigma: Positive standard deviation.

    Returns:
        ``(high, low)`` of ``(edge - mu)/sigma``.

    References:
        [EQ-MEAS-DES-137].

    """
    if math.isinf(edge):
        return edge, 0.0
    high, low = standardized_double_double(edge, mu, sigma)
    if not math.isfinite(high):
        # ``(edge - mu)/sigma`` overflowed (the helper then returns NaN).
        return math.copysign(math.inf, edge - mu), 0.0
    return high, low


def log_gaussian_interval_mass(
    lower: float, upper: float, mu: float, sigma: float
) -> IntervalMass:
    """Return ``log P(lower <= Y <= upper)`` and its derivatives for a Gaussian.

    Args:
        lower: Lower edge, possibly ``-inf``.
        upper: Upper edge, possibly ``inf``, not below ``lower``.
        mu: Finite mean.
        sigma: Finite positive standard deviation.

    Returns:
        An :class:`IntervalMass`. ``d_mu`` and ``d_sigma`` are the derivatives
        of the log mass. A zero-width interval has status ``"empty"``; a log
        mass below the smallest double (a standardized edge beyond
        ``1.8e154``) has status ``"unrepresentable"``; both give ``-inf`` and
        NaN derivatives. A derivative larger than the largest double (sigma
        near ``1e-302``) is ``inf`` with status ``"ok"``. In the branch for a
        bin that contains the mean and has an outer edge beyond 35 standard
        deviations the derivatives, which are then below ``1e-260``, carry a
        relative error of about ``A^2/2`` ulp.

    Raises:
        ValueError: For NaN input, a non-finite ``mu`` or ``sigma``,
            ``sigma <= 0`` or ``lower > upper``.

    References:
        [EQ-MEAS-DES-137]. The Mills ratio and the Taylor series used are
        classical (not read).

    """
    if math.isnan(lower) or math.isnan(upper):
        raise ValueError("interval edges must not be NaN")
    if not (math.isfinite(mu) and math.isfinite(sigma)):
        raise ValueError("mu and sigma must be finite")
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")
    if lower > upper:
        raise ValueError("lower must not exceed upper")
    return _interval_mass(lower, upper, mu, sigma, True)


def log_interval_mass_value(
    lower: float, upper: float, mu: float, sigma: float
) -> float:
    """Return only ``log P(lower <= Y <= upper)`` of an already validated bin.

    Args:
        lower: Lower edge, possibly ``-inf``.
        upper: Upper edge, possibly ``inf``, with ``lower <= upper``.
        mu: Finite mean.
        sigma: Finite positive standard deviation.

    Returns:
        The log mass of :func:`log_gaussian_interval_mass`, ``-inf`` for an
        empty or unrepresentable bin. No argument is checked; the
        derivatives are not formed (this is the cheaper call used inside
        loops over many bins).

    References:
        [EQ-MEAS-DES-137].

    """
    return _interval_mass(lower, upper, mu, sigma, False).log_mass


def _interval_mass(
    lower: float, upper: float, mu: float, sigma: float, derivatives: bool
) -> IntervalMass:
    """Evaluate the kernel for validated arguments.

    Args:
        lower: Lower edge.
        upper: Upper edge, not below ``lower``.
        mu: Finite mean.
        sigma: Finite positive standard deviation.
        derivatives: Whether to form the derivatives (otherwise they are NaN).

    Returns:
        The :class:`IntervalMass`.

    References:
        [EQ-MEAS-DES-137].

    """
    if lower == upper:
        return IntervalMass(-math.inf, _NAN, _NAN, INTERVAL_EMPTY)
    if lower == -math.inf and upper == math.inf:
        return IntervalMass(0.0, 0.0, 0.0, INTERVAL_OK)
    a_plain = _plain(lower, mu, sigma)
    b_plain = _plain(upper, mu, sigma)
    if a_plain == -math.inf and b_plain == math.inf:
        return IntervalMass(0.0, 0.0, 0.0, INTERVAL_OK)
    width = (upper - lower) / sigma
    if not math.isfinite(width) and math.isfinite(a_plain + b_plain):
        width = b_plain - a_plain
    mirrored = a_plain == -math.inf or (b_plain != math.inf and a_plain + b_plain < 0.0)
    infinite = math.isinf(a_plain if mirrored else b_plain)
    near_edge, far_edge = (upper, lower) if mirrored else (lower, upper)
    sign = -1.0 if mirrored else 1.0
    if sign * (b_plain if mirrored else a_plain) >= _MAX_STANDARD:
        return IntervalMass(-math.inf, _NAN, _NAN, INTERVAL_UNREPRESENTABLE)
    a_hi, a_lo = _standardize(near_edge, mu, sigma)
    a_hi, a_lo = sign * a_hi, sign * a_lo
    anchor = a_hi + a_lo
    centre = False
    b_hi = b_lo = 0.0
    if width * (abs(anchor) + width) <= _NARROW:
        total = _series_total(a_hi, width)
        log_mass = _log_phi(a_hi, a_lo) + math.log(total)
    else:
        if not infinite:
            b_hi, b_lo = _standardize(far_edge, mu, sigma)
            b_hi, b_lo = sign * b_hi, sign * b_lo
        if a_hi >= 0.0:
            total = _mills(a_hi, a_lo)
            if not infinite:
                total -= _mills(b_hi, b_lo) * math.exp(
                    -(width * (anchor + 0.5 * width))
                )
            log_mass = _log_phi(a_hi, a_lo) + math.log(total)
        else:
            tails = standard_normal_sf_dd((-a_hi, -a_lo))
            if not infinite:
                tails += standard_normal_sf_dd((b_hi, b_lo))
            log_mass = math.log1p(-tails)
            centre = True
    if not derivatives:
        return IntervalMass(log_mass, _NAN, _NAN, INTERVAL_OK)
    if centre:
        # phi(A)/(m sigma) without forming phi(A)/m first, which underflows
        # for sigma below about 1e-130; ``phi`` itself is exact up to 35.
        if abs(a_hi) < _CENTRE_PHI:
            scale = _phi(a_hi, a_lo) / (math.exp(log_mass) * sigma)
        else:
            scale = math.exp(_log_phi(a_hi, a_lo) - log_mass - math.log(sigma))
    else:
        scale = 1.0 / (total * sigma)
    if infinite:
        one_minus_e = 1.0
        d_sigma = scale * anchor
    else:
        argument = width * (anchor + 0.5 * width)
        one_minus_e = -math.expm1(-argument)
        tail = 0.0 if argument == math.inf else width * math.exp(-argument)
        d_sigma = scale * (anchor * one_minus_e - tail)
    d_mu = scale * one_minus_e
    if mirrored:
        d_mu = -d_mu
    return IntervalMass(log_mass, d_mu, d_sigma, INTERVAL_OK)


def log_gaussian_density(
    x: float, mu: float, sigma: float
) -> tuple[float, float, float]:
    """Return ``log N(x; mu, sigma^2)`` and its derivatives in ``mu`` and ``sigma``.

    Args:
        x: Finite point.
        mu: Finite mean.
        sigma: Finite positive standard deviation.

    Returns:
        ``(value, d_mu, d_sigma)`` with ``value = -z^2/2 - log(sigma sqrt(2
        pi))``, ``d_mu = z/sigma`` and ``d_sigma = (z - 1)(z + 1)/sigma`` for
        ``z = (x - mu)/sigma`` carried as a double-double number.

    Raises:
        ValueError: For a non-finite ``x``, ``mu`` or ``sigma`` or
            ``sigma <= 0``.

    References:
        [EQ-MEAS-DES-138].

    """
    if not (math.isfinite(x) and math.isfinite(mu) and math.isfinite(sigma)):
        raise ValueError("x, mu and sigma must be finite")
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")
    high, low = standardized_double_double(x, mu, sigma)
    z = high + low
    return (
        _log_phi(high, low) - math.log(sigma),
        z / sigma,
        (z - 1.0) * (z + 1.0) / sigma,
    )


# ------------------------------------------------- non-subtractive dither

DITHER_MIN_CORNER = 4.0
DITHER_FAR_CORNER = 10.0
_DITHER_LOSS = 1e-2
_DITHER_CUT = 50.0
_DITHER_PANEL = 3.0
_DITHER_RULE = tuple(
    pair
    for index in range(7)
    for pair in (
        (K15_NODES[index], K15_WEIGHTS[index]),
        (-K15_NODES[index], K15_WEIGHTS[index]),
    )
) + ((0.0, K15_WEIGHTS[7]),)
# The seven Gauss nodes inside the Kronrod rule (entries 1, 3, 5 and the
# centre) serve a panel on which the exponential changes by less than ``e^0.7``.
_DITHER_GAUSS = tuple(
    pair
    for index, weight in zip((1, 3, 5), G7_WEIGHTS, strict=False)
    for pair in ((K15_NODES[index], weight), (-K15_NODES[index], weight))
) + ((0.0, G7_WEIGHTS[3]),)
_DITHER_SHORT = 0.35


class DitheredMass(NamedTuple):
    """Log mass of a Gaussian interval seen through a uniform dither.

    Attributes:
        log_mass: ``log P(lower <= Y + U < upper)`` with ``U`` uniform on
            ``(-width/2, width/2)``; ``-inf`` unless ``status`` is ok.
        d_mu: ``d log mass / d mu``, NaN unless ``status`` is ok.
        d_sigma: ``d log mass / d sigma``, NaN unless ``status`` is ok.
        status: ``"ok"`` or ``"unrepresentable"`` (the log mass lies below
            the smallest double or a standardized width is not a positive
            double).
        mass: The mass itself, ``0.0`` unless ``status`` is ok; for a nearer
            corner within 35 standard deviations it is formed without the
            exponential of a logarithm.

    References:
        [EQ-MEAS-DES-142]. No mathematical equation is evaluated.

    """

    log_mass: float
    d_mu: float
    d_sigma: float
    status: str
    mass: float


def _dither_frame(
    lower: float, upper: float, mu: float
) -> tuple[float, float, float, bool]:
    """Return the bin mirrored so that its centre is not above the mean.

    Args:
        lower: Lower edge.
        upper: Upper edge.
        mu: Finite mean.

    Returns:
        ``(lower', upper', mu', mirrored)``; the uniform dither is symmetric,
        so ``Y -> -Y`` keeps the mass and ``d/d sigma`` and changes the sign
        of ``d/d mu``.

    References:
        [EQ-MEAS-DES-142]. No mathematical equation is evaluated.

    """
    if 0.5 * lower + 0.5 * upper > mu:
        return -upper, -lower, -mu, True
    return lower, upper, mu, False


def dithered_nearer_corner(
    lower: float, upper: float, width: float, mu: float, sigma: float
) -> float:
    """Return the standardized corner of a dithered bin nearest to the mean.

    Args:
        lower: Lower edge of the bin of ``Y + U``.
        upper: Upper edge, above ``lower``.
        width: Dither width ``w``.
        mu: Finite mean.
        sigma: Finite positive standard deviation.

    Returns:
        ``(upper' - mu' + w/2)/sigma`` for the mirrored bin, rounded once
        (it is only used to choose a branch); non-positive for a bin whose
        mass lies on the far side of the mean. A quotient that overflows is
        the signed infinity. No argument is checked.

    References:
        [EQ-MEAS-DES-142]. No mathematical equation is evaluated.

    """
    _, hi, centre, _ = _dither_frame(lower, upper, mu)
    corner = ((hi - centre) + 0.5 * width) / sigma
    if math.isfinite(corner):
        return corner
    return math.copysign(math.inf, (hi - centre) + 0.5 * width)


def dithered_far_regime(
    lower: float,
    upper: float,
    width: float,
    mu: float,
    sigma: float,
    *,
    narrow: bool = True,
) -> bool:
    """Return whether the closed form of a dithered bin has lost digits.

    The closed form is a signed sum of four ``Psi(x) = x Phi(x) + phi(x)``
    whose rounding error is about ``eps phi(x1)`` while the mass is ``phi(x1)
    I0 / W`` for the nearer corner ``x1``, so it loses a factor ``1 / I0``,
    with ``I0`` about ``(1 - e^(-a Q)) (1 - e^(-a W)) / a^2`` for ``a = -x1``,
    the standardized box side ``Q`` and the standardized dither width ``W``.
    The box integrals of :func:`log_dithered_interval_mass` are used when
    ``a`` is at least ``DITHER_FAR_CORNER`` (every such bin has ``I0`` below
    ``1e-2``, a loss of two digits or more) and, with ``narrow``, also from
    ``DITHER_MIN_CORNER`` on when that ``I0`` is at most ``1e-2`` (a box
    narrower than a standard deviation or so). The bin law of a fine
    quantizer holds thousands of bins between four and ten standard
    deviations and calls this with ``narrow=False``.

    Args:
        lower: Lower edge of the bin of ``Y + U``.
        upper: Upper edge, above ``lower``.
        width: Dither width ``w``.
        mu: Finite mean.
        sigma: Finite positive standard deviation.
        narrow: Whether a narrow box between four and ten standard
            deviations counts.

    Returns:
        ``True`` inside that regime; ``False`` for every other bin, which
        keeps the closed form. No argument is checked.

    References:
        [EQ-MEAS-DES-142].

    """
    corner = dithered_nearer_corner(lower, upper, width, mu, sigma)
    if corner <= -DITHER_FAR_CORNER:
        return True
    if not narrow or not corner <= -DITHER_MIN_CORNER:
        return False
    alpha = -corner
    box = (-math.expm1(-alpha * ((upper - lower) / sigma))) * (
        -math.expm1(-alpha * (width / sigma))
    )
    return box <= _DITHER_LOSS * alpha * alpha


def _dither_integrals(
    alpha: float, narrow: float, wide: float
) -> tuple[float, float, float]:
    """Return the three tilted box integrals of the dithered mass.

    The variable is ``u = alpha c`` with ``c = a + b`` the sum of the two
    sides, so that the integrand falls off on a scale of one whatever the
    distance ``alpha`` is.

    Args:
        alpha: Distance ``-x1`` of the nearer corner from the mean, at least
            ``DITHER_MIN_CORNER``.
        narrow: The smaller of the two standardized box sides, positive.
        wide: The larger side, at least ``narrow``.

    Returns:
        ``(J0, J1, J2)`` with ``J_j = int rho(u) g_j(u) exp(-u - u^2 /
        (2 alpha^2)) du``, ``rho(u) = min(u, alpha narrow, alpha (narrow +
        wide) - u)`` (the density of ``alpha (a + b)`` for ``a`` and ``b``
        uniform on the two sides), ``g_0 = 1``, ``g_1 = 1 + u/alpha^2`` and
        ``g_2 = (1 + u/alpha^2)^2 - 1/alpha^2``. The integrands are positive,
        so nothing cancels. The box integrals ``I_j`` of
        EQ-MEAS-DES-142 are ``J0/alpha^2``, ``J1/alpha`` and ``J2``.

    References:
        [EQ-MEAS-DES-142].

    """
    # The trapezoid density is linear between its knots, and the exponential
    # is cut where it has fallen below exp(-cut) relative to its value at the
    # corner (more for a box so wide that its area multiplies the tail).
    cut = _DITHER_CUT + math.log1p(min(narrow * (alpha + 1.0), 1e300))
    tilt = 2.0 * cut / (alpha * alpha)
    top_u = 2.0 * cut / (1.0 + math.sqrt(1.0 + tilt))
    small = alpha * narrow
    large = alpha * wide
    total_u = alpha * (narrow + wide)
    top = min(total_u, top_u)
    knots = [0.0]
    for knot in (small, large):
        if knots[-1] < knot < top:
            knots.append(knot)
    knots.append(top)
    inverse_square = 1.0 / (alpha * alpha)
    total0 = total1 = total2 = 0.0
    for start, stop in zip(knots[:-1], knots[1:], strict=True):
        slope = 1.0 + stop * inverse_square
        panels = max(1, math.ceil((stop - start) * slope / _DITHER_PANEL))
        half = 0.5 * (stop - start) / panels
        rule = _DITHER_GAUSS if half * slope <= _DITHER_SHORT else _DITHER_RULE
        for index in range(panels):
            centre = start + (2 * index + 1) * half
            sum0 = sum1 = sum2 = 0.0
            for node, weight in rule:
                u = centre + half * node
                value = weight * min(u, small, total_u - u)
                value *= math.exp(-(1.0 + 0.5 * u * inverse_square) * u)
                if value == 0.0:
                    continue
                g = 1.0 + u * inverse_square
                sum0 += value
                sum1 += value * g
                sum2 += value * (g * g - inverse_square)
            total0 += sum0 * half
            total1 += sum1 * half
            total2 += sum2 * half
    return total0, total1, total2


def log_dithered_interval_mass(
    lower: float, upper: float, width: float, mu: float, sigma: float
) -> DitheredMass:
    """Return ``log P(lower <= Y + U < upper)`` for a uniform dither ``U``.

    ``Y ~ N(mu, sigma^2)`` and ``U`` is uniform on ``(-width/2, width/2)``,
    independent. The bin must lie far enough on one side of the mean that
    its corner nearest to the mean is at least ``DITHER_MIN_CORNER`` standard
    deviations away; nearer bins have no cancellation to repair and are not
    handled here.

    Args:
        lower: Lower edge of the bin, finite.
        upper: Upper edge, finite and above ``lower``.
        width: Dither width ``w``, finite and positive.
        mu: Finite mean.
        sigma: Finite positive standard deviation.

    Returns:
        A :class:`DitheredMass`. ``d_mu`` and ``d_sigma`` are the derivatives
        of the log mass. A log mass below the smallest double (a nearer
        corner beyond ``1.8e154`` standard deviations) or a standardized
        width that is not a positive double has status ``"unrepresentable"``.

    Raises:
        ValueError: For a non-finite argument, ``sigma <= 0``, ``width <= 0``,
            ``lower >= upper`` or a nearer corner closer than ``DITHER_MIN_CORNER``
            standard deviations.

    References:
        [EQ-MEAS-DES-142]. The tilted box integrals and the factor
        ``phi(x1)`` are derived here; the normal density and distribution
        function are classical.

    """
    for value in (lower, upper, width, mu, sigma):
        if not math.isfinite(value):
            raise ValueError("edges, width, mu and sigma must be finite")
    if sigma <= 0.0 or width <= 0.0:
        raise ValueError("sigma and width must be positive")
    if not lower < upper:
        raise ValueError("lower must be below upper")
    plain = dithered_nearer_corner(lower, upper, width, mu, sigma)
    if plain > -DITHER_MIN_CORNER:
        raise ValueError(
            f"the nearer corner must be at least {DITHER_MIN_CORNER:g} standard "
            "deviations from the mean"
        )
    lo, hi, centre, mirrored = _dither_frame(lower, upper, mu)
    box = (hi - lo) / sigma
    size = width / sigma
    if -plain >= _MAX_STANDARD or not 0.0 < box < math.inf or not 0.0 < size < math.inf:
        return DitheredMass(-math.inf, _NAN, _NAN, INTERVAL_UNREPRESENTABLE, 0.0)
    high, low = standardized_double_double(hi, centre, sigma)
    corner = dd_add((high, low), dd_div((0.5 * width, 0.0), (sigma, 0.0)))
    alpha = -corner[0]
    narrow, wide = (box, size) if box <= size else (size, box)
    j0, j1, j2 = _dither_integrals(alpha, narrow, wide)
    log_mass = _log_phi(*corner) - 2.0 * math.log(alpha) + math.log(j0 / size)
    if alpha < _CENTRE_PHI:
        mass = _phi(*corner) * (j0 / size) / (alpha * alpha)
    else:
        mass = math.exp(log_mass)
    d_mu = -(alpha * (j1 / j0)) / sigma
    return DitheredMass(
        log_mass,
        -d_mu if mirrored else d_mu,
        alpha * (alpha * (j2 / j0)) / sigma,
        INTERVAL_OK,
        mass,
    )
