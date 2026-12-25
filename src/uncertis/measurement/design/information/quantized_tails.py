"""Quantized, censored and truncated Gaussian readings, exact in the far tails.

Experimental.

A reading ``Y ~ N(mu, sigma^2)`` seen through a converter, a censoring rule or
a selection enters a likelihood through the mass of an interval,
``P(a <= Y <= b) = Phi(b') - Phi(a')`` with ``a' = (a - mu)/sigma`` and
``b' = (b - mu)/sigma``. This module evaluates that mass, and the derivatives
of its logarithm with respect to ``mu`` and ``sigma``, in log space for every
placement of the interval: a bin 1000 standard deviations from the mean, a
saturation bin with an infinite edge, a bin that straddles the mean, a very
narrow bin and a bin of zero width. The derivatives are those of the mass of
the bin; the integer code of a converter is not differentiated.

Log bin mass (EQ-MEAS-DES-137). :func:`log_bin_mass` returns
``log(Phi(b') - Phi(a'))``, ``d/d mu`` and ``d/d sigma`` of it. Nothing is
formed as ``1 - cdf``. The ratios ``phi(a')/mass`` are taken from a Mills
ratio, a Taylor series in the bin width or ``exp(log phi - log mass)`` and
combined with ``expm1`` of an argument built from the width, so a bin
40 standard deviations away keeps full relative accuracy in value and in
both derivatives, and a bin of width ``1e-9 sigma`` does not lose nine
digits to a difference of two nearly equal distribution values. A bin of zero
width is reported with status ``"empty"`` and a mass below the smallest double
with status ``"unrepresentable"``; neither is returned as ``log 0``
produced by an underflow. :func:`code_log_bin_mass` is the same for the code
``k`` of a midtread converter with clipping at the end codes.

Censored and truncated readings (EQ-MEAS-DES-138). A *censored* reading is
known only to lie in ``[l, u]`` and contributes its probability
``log P(l <= Y <= u)`` to the log-likelihood (an exact reading, ``l = u``,
contributes ``log`` of the density). A *truncated* reading belongs to a
sample that exists only because the reading fell in a selection window
``S = [s_lo, s_hi]``: its density or bin probability is renormalised by the
selection probability, ``log p(obs) - log P(Y in S)``. The two differ by that
normaliser: for a window that every observation of a sample shares, the
truncated log-likelihood is the censored one minus ``n log P(Y in S)``.
:func:`censored_log_likelihood` and :func:`truncated_log_likelihood` are kept
apart because their gradients differ by ``n`` times the gradient of that
normaliser.

Non-subtractive dither (EQ-MEAS-DES-142). :func:`quantizer_log_bin_mass` gives the log
mass of the observed code of a
:class:`~uncertis.measurement.design.information.quantized.Quantizer`, undithered or
with a non-subtractive uniform dither. A dithered bin whose corner nearest to the mean
is ten or more standard deviations away (or a narrow box at any distance) is evaluated
without the cancellation of the closed form (an integral of a positive function over the
box of the bin and the dither); a code 1000 standard deviations away has a log mass and
gradient where the probability itself is zero in double precision.

Main entry points:
    ``log_bin_mass``: log mass of an interval with derivatives.
    ``code_log_bin_mass``: the same for the code of a clipped converter.
    ``quantizer_log_bin_mass``: the same for a quantizer, dithered or not.
    ``censored_log_likelihood``: interval likelihood with gradient.
    ``truncated_log_likelihood``: selection-renormalised likelihood.

Assumptions:
    Independent readings and a Gaussian reading law with finite mean and
    positive standard deviation. Endpoints may be infinite.

Common pitfalls:
    - ``d_mu`` and ``d_sigma`` are derivatives of ``log mass``; multiply by the
      mass for the derivative of the probability itself.
    - A truncated and a censored likelihood of the same interval differ by the
      log probability of the selection window; they are not interchangeable.
    - Exact readings (``l = u``) contribute a density and intervals a
      probability, so a log-likelihood that mixes them is comparable only
      between models for the same data.

Layer: ``design`` (5).

Guide: docs/foundations/measurement-and-calibration.md

References:
    [REF-NIST-DLMF, Sections 7.2 and 7.9]. The identities above are derived
    here and checked in the tests against 50-digit evaluations.

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core.validation import require_finite_real
from uncertis.measurement.design.information.quantized import Quantizer, _bin_arrays
from uncertis.stats.distributions._interval_mass import (
    INTERVAL_OK,
    INTERVAL_UNREPRESENTABLE,
    IntervalMass,
    dithered_far_regime,
    log_dithered_interval_mass,
    log_gaussian_density,
    log_gaussian_interval_mass,
)

__all__ = [
    "IntervalLikelihood",
    "LogBinMass",
    "censored_log_likelihood",
    "code_log_bin_mass",
    "log_bin_mass",
    "quantizer_log_bin_mass",
    "truncated_log_likelihood",
]


@dataclass(frozen=True, slots=True)
class LogBinMass:
    """Log mass of a reading interval and the derivatives of the logarithm.

    Attributes:
        log_mass: ``log(Phi(b') - Phi(a'))``; ``-inf`` outside the support.
        d_mu: ``d log mass / d mu``, NaN outside the support.
        d_sigma: ``d log mass / d sigma``, NaN outside the support.
        status: ``"ok"``, ``"empty"`` (zero width) or ``"unrepresentable"``
            (the log mass is below the smallest double).

    References:
        [EQ-MEAS-DES-137]. No mathematical equation is evaluated.

    """

    log_mass: float
    d_mu: float
    d_sigma: float
    status: str

    @property
    @_equation("EQ-MEAS-DES-137")
    def in_support(self) -> bool:
        """Return whether the interval carries a representable positive mass.

        Returns:
            ``True`` only for status ``"ok"``.

        References:
            [EQ-MEAS-DES-137]. No mathematical equation is evaluated.

        """
        return self.status == INTERVAL_OK

    @property
    @_equation("EQ-MEAS-DES-137")
    def mass(self) -> float:
        """Return the mass itself (zero outside the support or on underflow).

        Returns:
            ``exp(log_mass)``, which underflows to ``0.0`` below about
            ``1e-324`` while ``log_mass`` stays finite.

        References:
            [EQ-MEAS-DES-137].

        """
        return math.exp(self.log_mass) if self.in_support else 0.0


@dataclass(frozen=True, slots=True)
class IntervalLikelihood:
    """Log-likelihood of interval or exact readings and its gradient.

    Attributes:
        log_likelihood: Sum of the log contributions; ``-inf`` when an
            observation has no representable mass.
        d_mu: Derivative with respect to ``mu`` (NaN when ``-inf``).
        d_sigma: Derivative with respect to ``sigma`` (NaN when ``-inf``).
        n_exact: Number of exact readings (zero-width intervals).
        n_interval: Number of interval readings.
        status: ``"ok"`` or the status of the first observation outside the
            support.

    References:
        [EQ-MEAS-DES-138]. No mathematical equation is evaluated.

    """

    log_likelihood: float
    d_mu: float
    d_sigma: float
    n_exact: int
    n_interval: int
    status: str


@_equation("EQ-MEAS-DES-137")
def _wrap(result: IntervalMass) -> LogBinMass:
    """Convert a kernel result to the public record.

    Args:
        result: Kernel output.

    Returns:
        The same numbers as a :class:`LogBinMass`.

    References:
        [EQ-MEAS-DES-137]. No mathematical equation is evaluated.

    """
    return LogBinMass(result.log_mass, result.d_mu, result.d_sigma, result.status)


@_equation("EQ-MEAS-DES-137")
@_scientific_method(
    "uncertis.log_bin_mass", operation="measurement.design.interval_log_mass"
)
def log_bin_mass(lower: float, upper: float, mu: float, sigma: float) -> LogBinMass:
    """Return ``log(Phi(b') - Phi(a'))`` and its derivatives in ``mu`` and ``sigma``.

    Args:
        lower: Lower edge ``a`` of the bin, possibly ``-inf``.
        upper: Upper edge ``b``, possibly ``inf``, not below ``lower``.
        mu: Finite mean of the reading.
        sigma: Finite positive standard deviation.

    Returns:
        A :class:`LogBinMass`. For ``lower == upper`` the status is
        ``"empty"`` and the log mass ``-inf``.

    Raises:
        ValueError: For NaN input, a non-finite ``mu`` or ``sigma``,
            ``sigma <= 0`` or ``lower > upper``.

    References:
        [EQ-MEAS-DES-137].

    """
    return _wrap(log_gaussian_interval_mass(lower, upper, mu, sigma))


@_equation("EQ-MEAS-DES-137")
@_scientific_method(
    "uncertis.code_log_bin_mass", operation="measurement.design.converter_code_mass"
)
def code_log_bin_mass(
    code: int,
    mu: float,
    sigma: float,
    step: float,
    *,
    offset: float = 0.0,
    code_min: int | None = None,
    code_max: int | None = None,
) -> LogBinMass:
    """Return the log mass of code ``k`` of a midtread converter.

    Code ``k`` covers ``[offset + (k - 1/2) step, offset + (k + 1/2) step)``;
    the codes ``code_min`` and ``code_max`` extend to minus and plus
    infinity (saturation bins).

    Args:
        code: Integer code.
        mu: Finite mean of the analogue reading.
        sigma: Finite positive standard deviation.
        step: Finite positive step.
        offset: Value of code zero.
        code_min: Lowest code, or ``None`` for no lower clipping.
        code_max: Highest code, or ``None`` for no upper clipping.

    Returns:
        The :class:`LogBinMass` of the bin.

    Raises:
        TypeError: If ``code`` is not an integer.
        ValueError: For a non-positive ``step`` or ``sigma``, an empty code
            range or a code outside it.

    References:
        [EQ-MEAS-DES-137].

    """
    for end in (code_min, code_max):
        if end is not None:
            _integer(end)
    k = _integer(code)
    h = require_finite_real(step, name="step")
    o = require_finite_real(offset, name="offset")
    if h <= 0.0:
        raise ValueError("step must be positive")
    if code_min is not None and code_max is not None and code_min > code_max:
        raise ValueError("code_min must not exceed code_max")
    if (code_min is not None and k < code_min) or (
        code_max is not None and k > code_max
    ):
        raise ValueError(f"code {k} is outside the code range")
    lower = -math.inf if code_min is not None and k == code_min else o + (k - 0.5) * h
    upper = math.inf if code_max is not None and k == code_max else o + (k + 0.5) * h
    return log_bin_mass(lower, upper, mu, sigma)


@_equation("EQ-MEAS-DES-131")
@_equation("EQ-MEAS-DES-137")
@_equation("EQ-MEAS-DES-142")
@_scientific_method(
    "uncertis.quantizer_log_bin_mass", operation="measurement.design.quantized_bin_law"
)
def quantizer_log_bin_mass(
    code: int, mu: float, sigma: float, quantizer: Quantizer
) -> LogBinMass:
    """Return the log mass of an observed code of a quantizer.

    Args:
        code: Integer bin index ``k``; bin ``k`` is ``[(k - 1/2) q, (k +
            1/2) q)`` for the step ``q``.
        mu: Finite mean of the analogue reading.
        sigma: Finite positive standard deviation.
        quantizer: Undithered or non-subtractively dithered quantizer.

    Returns:
        The :class:`LogBinMass` of the observed code, with the derivatives of
        the log mass in ``mu`` and ``sigma``. An undithered quantizer gives
        :func:`code_log_bin_mass`. A dithered bin in the regime of
        :func:`~uncertis.stats.distributions._interval_mass.dithered_far_regime`
        (nearer corner ten or more standard deviations from the mean, or a
        narrow box at any distance) is evaluated from the box integrals of
        EQ-MEAS-DES-142; any other dithered bin is the closed form of
        EQ-MEAS-DES-131, whose measured error is up to ``1e-12`` there, and a
        bin whose closed-form mass is not above ``1e-300`` has status
        ``"unrepresentable"``. A nearer corner beyond ``1.8e154`` standard
        deviations, or one whose slopes are not doubles (about ``1.3e154``
        for ``sigma = 1``), also has that status.

    Raises:
        TypeError: If ``code`` is not an integer.
        ValueError: For a subtractive quantizer (its reading is continuous),
            a non-finite ``mu`` or ``sigma`` or ``sigma <= 0``.

    References:
        [EQ-MEAS-DES-131], [EQ-MEAS-DES-137], [EQ-MEAS-DES-142].

    """
    k = _integer(code)
    if quantizer.dither == "subtractive":
        raise ValueError("a subtractive dither gives a continuous reading")
    if quantizer.dither == "none":
        return code_log_bin_mass(k, mu, sigma, quantizer.step)
    m = require_finite_real(mu, name="mu")
    s = require_finite_real(sigma, name="sigma")
    if s <= 0.0:
        raise ValueError("sigma must be positive")
    lower = (k - 0.5) * quantizer.step
    upper = (k + 0.5) * quantizer.step
    width = quantizer.dither_width
    if dithered_far_regime(lower, upper, width, m, s):
        far = log_dithered_interval_mass(lower, upper, width, m, s)
        return LogBinMass(far.log_mass, far.d_mu, far.d_sigma, far.status)
    law = _bin_arrays(m, s, quantizer, k, k)
    if not law.indices:
        return LogBinMass(-math.inf, math.nan, math.nan, INTERVAL_UNREPRESENTABLE)
    p = law.probabilities[0]
    return LogBinMass(math.log(p), law.d_mean[0] / p, law.d_sd[0] / p, INTERVAL_OK)


@_equation("EQ-MEAS-DES-137")
def _integer(value: int) -> int:
    """Return ``value`` if it is an integer.

    Args:
        value: Candidate code.

    Returns:
        The same integer.

    Raises:
        TypeError: If ``value`` is not an ``int``.

    References:
        [EQ-MEAS-DES-137]. No mathematical equation is evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("code must be an integer")
    return value


@_equation("EQ-MEAS-DES-138")
def _pairs(
    observations: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Validate the ``(lower, upper)`` pairs of a likelihood.

    Args:
        observations: Intervals; ``lower == upper`` marks an exact reading.

    Returns:
        The pairs as floats.

    Raises:
        ValueError: For an empty sample, NaN, ``lower > upper`` or an
            infinite exact reading.

    References:
        [EQ-MEAS-DES-138]. No mathematical equation is evaluated.

    """
    pairs = [(float(lo), float(hi)) for lo, hi in observations]
    if not pairs:
        raise ValueError("at least one observation is required")
    for lo, hi in pairs:
        if math.isnan(lo) or math.isnan(hi):
            raise ValueError("observations must not contain NaN")
        if lo > hi:
            raise ValueError("an observation has lower above upper")
        if lo == hi and math.isinf(lo):
            raise ValueError("an exact reading must be finite")
    return pairs


@_equation("EQ-MEAS-DES-138")
def _contribution(
    lower: float, upper: float, mu: float, sigma: float
) -> tuple[float, float, float, str]:
    """Return the log contribution of one reading and its derivatives.

    Args:
        lower: Lower edge; equal to ``upper`` for an exact reading.
        upper: Upper edge.
        mu: Mean.
        sigma: Standard deviation.

    Returns:
        ``(value, d_mu, d_sigma, status)``.

    References:
        [EQ-MEAS-DES-138].

    """
    if lower == upper:
        value, d_mu, d_sigma = log_gaussian_density(lower, mu, sigma)
        return value, d_mu, d_sigma, INTERVAL_OK
    res = log_gaussian_interval_mass(lower, upper, mu, sigma)
    return res.log_mass, res.d_mu, res.d_sigma, res.status


@_equation("EQ-MEAS-DES-138")
def _total(
    terms: Sequence[tuple[float, float, float, str]],
    n_exact: int,
    n_interval: int,
) -> IntervalLikelihood:
    """Sum log contributions and their derivatives.

    Args:
        terms: Per-reading ``(value, d_mu, d_sigma, status)``.
        n_exact: Count of exact readings.
        n_interval: Count of interval readings.

    Returns:
        The summed :class:`IntervalLikelihood`.

    References:
        [EQ-MEAS-DES-138].

    """
    for _, _, _, status in terms:
        if status != INTERVAL_OK:
            return IntervalLikelihood(
                -math.inf, math.nan, math.nan, n_exact, n_interval, status
            )
    return IntervalLikelihood(
        math.fsum(t[0] for t in terms),
        math.fsum(t[1] for t in terms),
        math.fsum(t[2] for t in terms),
        n_exact,
        n_interval,
        INTERVAL_OK,
    )


@_equation("EQ-MEAS-DES-138")
@_scientific_method(
    "uncertis.censored_log_likelihood",
    operation="measurement.design.interval_log_likelihood",
)
def censored_log_likelihood(
    observations: Sequence[tuple[float, float]], mu: float, sigma: float
) -> IntervalLikelihood:
    """Return the interval (censored) log-likelihood of Gaussian readings.

    A reading known to lie in ``[l, u]`` contributes ``log(Phi(u') -
    Phi(l'))``; ``l = -inf`` or ``u = inf`` is left or right censoring, a
    converter bin is a finite interval and an exact reading (``l = u``)
    contributes ``log N(l; mu, sigma^2)``. No selection renormalisation is
    applied: for that see :func:`truncated_log_likelihood`.

    Args:
        observations: ``(lower, upper)`` pairs.
        mu: Finite mean.
        sigma: Finite positive standard deviation.

    Returns:
        An :class:`IntervalLikelihood` with the gradient in ``(mu, sigma)``.

    Raises:
        ValueError: For an empty sample, NaN, ``lower > upper``, an infinite
            exact reading, a non-finite ``mu`` or ``sigma <= 0``.

    References:
        [EQ-MEAS-DES-138].

    """
    pairs = _pairs(observations)
    n_exact = sum(1 for lo, hi in pairs if lo == hi)
    terms = [_contribution(lo, hi, mu, sigma) for lo, hi in pairs]
    return _total(terms, n_exact, len(pairs) - n_exact)


@_equation("EQ-MEAS-DES-138")
@_scientific_method(
    "uncertis.truncated_log_likelihood",
    operation="measurement.design.interval_log_likelihood",
)
def truncated_log_likelihood(
    observations: Sequence[tuple[float, float]],
    selection: tuple[float, float],
    mu: float,
    sigma: float,
) -> IntervalLikelihood:
    """Return the log-likelihood of readings kept by a selection window.

    Every reading belongs to the sample only because the analogue value fell
    in ``selection = (s_lo, s_hi)``. Each contribution is the censored one
    minus ``log P(s_lo <= Y <= s_hi)``, so the likelihood is the density or
    bin probability *conditional on selection*. It differs from
    :func:`censored_log_likelihood` by ``n`` times that log probability.

    Args:
        observations: ``(lower, upper)`` pairs inside the window; ``lower ==
            upper`` is an exact reading.
        selection: ``(s_lo, s_hi)`` with ``s_lo < s_hi``, possibly infinite.
        mu: Finite mean.
        sigma: Finite positive standard deviation.

    Returns:
        An :class:`IntervalLikelihood` with the gradient in ``(mu, sigma)``.

    Raises:
        ValueError: For the conditions of :func:`censored_log_likelihood`,
            a window with ``s_lo >= s_hi`` or an observation not contained
            in the window.

    References:
        [EQ-MEAS-DES-138].

    """
    pairs = _pairs(observations)
    s_lo, s_hi = float(selection[0]), float(selection[1])
    if math.isnan(s_lo) or math.isnan(s_hi) or not s_lo < s_hi:
        raise ValueError("selection must satisfy s_lo < s_hi")
    for lo, hi in pairs:
        if lo < s_lo or hi > s_hi:
            raise ValueError("an observation lies outside the selection window")
    norm = log_gaussian_interval_mass(s_lo, s_hi, mu, sigma)
    n_exact = sum(1 for lo, hi in pairs if lo == hi)
    terms = [_contribution(lo, hi, mu, sigma) for lo, hi in pairs]
    if norm.status != INTERVAL_OK:
        return IntervalLikelihood(
            -math.inf, math.nan, math.nan, n_exact, len(pairs) - n_exact, norm.status
        )
    shifted = [
        (v - norm.log_mass, dm - norm.d_mu, ds - norm.d_sigma, st)
        for v, dm, ds, st in terms
    ]
    return _total(shifted, n_exact, len(pairs) - n_exact)
