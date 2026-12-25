"""Fisher information of Gaussian readings seen through a uniform quantizer.

Experimental.

A digital instrument reports ``k q`` when the analogue reading ``y ~
N(mu(theta; d), sigma(theta; d)^2)`` falls in the bin ``[(k - 1/2) q, (k +
1/2) q)``. The parameters then enter only through the bin probabilities, and
the Fisher information is the multinomial one. This module derives it for
three readout schemes, in the two coordinates ``(mu, sigma)`` of one reading
(a ``2 x 2`` matrix) and, through the gradients of ``mu`` and ``sigma``, for
the parameter vector ``theta`` and a design. Every formula is derived here
and checked by an independent route in the tests (dense finite differences
of the multinomial log-likelihood, bin probabilities by quadrature, and the
variance of the score by seeded simulation); no source was read for it. The
Gaussian density and the multinomial information identity are classical and
were not read.

Bin law (EQ-MEAS-DES-130). Without dither the bin probability is
``p_k = Phi(x_hi) - Phi(x_lo)`` with ``x = (b - mu) / sigma`` at the bin
edges ``b``, and the information of one reading in ``(mu, sigma)`` is
``sum_k grad p_k grad p_k' / p_k``, with ``d p_k / d mu = -(phi(x_hi) -
phi(x_lo)) / sigma`` and ``d p_k / d sigma = -(x_hi phi(x_hi) - x_lo
phi(x_lo)) / sigma``.

Non-subtractive dither (EQ-MEAS-DES-131). With an independent uniform dither
``u`` on ``(-w / 2, w / 2)`` added before the quantizer and not removed, the
output is the bin of ``y + u``, whose density is the Gaussian smoothed by
the box, ``g(t) = [Phi((t + w/2 - mu)/sigma) - Phi((t - w/2 - mu)/sigma)]
/ w``. Integrating ``g`` over a bin gives the closed form ``p_k = [T(b_hi +
w/2) - T(b_hi - w/2) - T(b_lo + w/2) + T(b_lo - w/2)] / w`` with ``T(c) =
sigma Psi((c - mu)/sigma)`` and ``Psi(x) = x Phi(x) + phi(x)``, and ``dT /
d mu = -Phi(x)``, ``dT / d sigma = phi(x)``. The width ``w = 0`` is the
undithered case, and ``w = q`` the classical dither. The four terms ``Psi``
cancel (``Psi`` is about ``phi(x) / x^2``) when the corner of the dithered
bin nearest to the mean is ten or more standard deviations away, and at any
distance when the box of the bin and the dither is narrow. Such a bin is
evaluated by :func:`uncertis.stats.distributions._interval_mass.
log_dithered_interval_mass` instead, which writes the same mass as an
integral of a positive function over that box (EQ-MEAS-DES-142;
:func:`uncertis.stats.distributions._interval_mass.dithered_far_regime` states the
regime). The bin law uses it from ten standard deviations only, because a
fine quantizer has thousands of bins nearer than ten; the score and the log
mass of one observed bin use it for a narrow box at any distance. The
information of one reading keeps the closed form for a far bin whose
error is bounded by ``1e-24 / sigma^2`` (see ``_bin_arrays``). No other
bin changes.

Subtractive dither (EQ-MEAS-DES-132). With the dither of width ``q`` removed
after the quantizer the output is ``y + e`` with ``e`` uniform on ``(-q/2,
q/2)`` independent of ``y`` (classical, not read; checked by simulation in
the tests), a continuous reading with density ``g`` of the previous
paragraph for ``w = q``. Its information is ``int grad g grad g' / g dt``,
evaluated by composite Simpson quadrature, and does not depend on ``mu``.

Limit and rate (EQ-MEAS-DES-133). As ``q -> 0`` every scheme tends to the
unquantized information ``diag(1 / sigma^2, 2 / sigma^2)``; the relative
loss of the information of ``mu`` is measured in the tests, with a
log-log slope of 2 in ``q`` for the dithered schemes (the box adds the
variance ``q^2 / 12``) and a loss beyond every power for the undithered
reading at a fixed offset, which :func:`relative_information_loss` reports.

Score and designs (EQ-MEAS-DES-134). :func:`quantized_score` is the gradient
of the log bin probability (or log density), :func:`best_quantized_design`
picks among the multisets of candidate points the one that maximises ``ln
det I`` (D) or minimises ``tr I^-1`` (A), and :func:`best_dither_width`
scans a grid of dither widths by brute force.

Main entry points:
    ``Quantizer``: step, dither scheme and dither width.
    ``bin_probabilities``: bin probabilities and their derivatives.
    ``quantized_point_information``: the ``2 x 2`` information of a reading.
    ``quantized_information``: information of a design for ``theta``.
    ``quantized_score``: score of a record.
    ``simulate_quantized_readings``: seeded records.
    ``best_quantized_design``: exhaustive D or A design.
    ``best_dither_width``: brute-force dither width.

Assumptions:
    Independent readings, a midtread quantizer ``k = floor(w / q + 1/2)``,
    a Gaussian reading law with positive standard deviation and a dither
    independent of the reading. Bins beyond ``9 sigma + w`` of the mean are
    dropped (mass below ``1e-18``).

Common pitfalls:
    - An undithered quantizer coarser than the noise carries almost no
      information about ``mu`` when ``mu`` sits near a bin centre, and a
      great deal near an edge, so the information depends on the offset
      ``mu mod q``; a subtractive dither removes that dependence and a
      non-subtractive one only narrows it.
    - A non-subtractive dither adds variance and is not undone: its
      information is smaller than the subtractive one at the same width.
    - The information of ``sigma`` in the quantized reading is not
      ``2 / sigma^2``: the spread is read only through the bin occupancy.

Layer: ``design`` (5).

Guide: docs/foundations/measurement-and-calibration.md

References:
    [REF-CHALONER-VERDINELLI-1995]. This general reference was not read for
    this module; every formula above is derived here and checked by an
    independent route in the tests.

"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core._checks import finite_real, integer_at_least
from uncertis.core.validation import (
    require_finite_real,
    require_non_negative_integer,
)
from uncertis.measurement._shared import add as _add
from uncertis.measurement.design.information.heteroscedastic import (
    HeteroscedasticModel,
    _criterion_value,
)
from uncertis.numerics.linalg import Matrix, Vector, as_vector
from uncertis.stats.distributions._interval_mass import (
    INTERVAL_OK,
    dithered_far_regime,
    dithered_nearer_corner,
    log_dithered_interval_mass,
    log_gaussian_interval_mass,
)

__all__ = [
    "BinLaw",
    "QuantizedDesign",
    "QuantizedInformation",
    "Quantizer",
    "best_dither_width",
    "best_quantized_design",
    "bin_probabilities",
    "quantized_information",
    "quantized_point_information",
    "quantized_score",
    "relative_information_loss",
    "simulate_quantized_readings",
    "subtractive_density",
]

DITHERS = ("none", "non_subtractive", "subtractive")
_SQRT2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_TAIL = 9.0
_MAX_BINS = 400_000
_MAX_DESIGNS = 200_000
_TINY = 1e-300
_NEGLIGIBLE = 1e-24
_NEARBY_CORNER = 9.0
_CLOSED_FORM_LOSS = 1e3 * 2.0**-52
# An undithered observed bin whose nearer edge is this many standard
# deviations from the mean, or whose width is so small that the difference
# of two distribution values loses digits, is scored in log space (ADR-0357).
_SCORE_FAR = 10.0
_SCORE_NARROW = 1e-2


@_equation("EQ-MEAS-DES-130")
def _pdf(x: float) -> float:
    """Return the standard normal density.

    Args:
        x: Argument.

    Returns:
        ``exp(-x^2 / 2) / sqrt(2 pi)``.

    References:
        [EQ-MEAS-DES-130].

    """
    return _INV_SQRT_2PI * math.exp(-0.5 * x * x)


@_equation("EQ-MEAS-DES-130")
def _cdf(x: float) -> float:
    """Return the standard normal distribution function.

    Args:
        x: Argument.

    Returns:
        ``erfc(-x / sqrt(2)) / 2``.

    References:
        [EQ-MEAS-DES-130].

    """
    return 0.5 * math.erfc(-x / _SQRT2)


@_equation("EQ-MEAS-DES-131")
def _psi(x: float) -> float:
    """Return the first integral of the normal distribution function.

    Args:
        x: Argument.

    Returns:
        ``x Phi(x) + phi(x)``, whose derivative is ``Phi``.

    References:
        [EQ-MEAS-DES-131].

    """
    return x * _cdf(x) + _pdf(x)


@dataclass(frozen=True, slots=True)
class Quantizer:
    """A uniform midtread quantizer with an optional dither.

    Attributes:
        step: Bin width ``q > 0``; bin ``k`` is ``[(k - 1/2) q, (k + 1/2) q)``.
        dither: ``"none"``, ``"non_subtractive"`` or ``"subtractive"``.
        width: Width ``w`` of the uniform dither. ``0`` for ``"none"``;
            for ``"subtractive"`` it equals ``step``; for
            ``"non_subtractive"`` it is positive (``step`` when omitted).

    References:
        [EQ-MEAS-DES-131]. No mathematical equation is evaluated.

    """

    step: float
    dither: str = "none"
    width: float | None = None

    @_equation("EQ-MEAS-DES-131")
    def __post_init__(self) -> None:
        """Validate the step, the scheme and the width.

        Raises:
            ValueError: For a non-positive step, an unknown scheme, a
                non-zero width without dither, or a subtractive width that
                differs from the step.

        References:
            [EQ-MEAS-DES-131]. No mathematical equation is evaluated.

        """
        step = require_finite_real(self.step, name="step")
        if step <= 0.0:
            raise ValueError("step must be positive")
        if self.dither not in DITHERS:
            raise ValueError(f"dither must be one of {DITHERS}")
        width = self.width
        if self.dither == "none":
            if width not in (None, 0.0):
                raise ValueError("an undithered quantizer has width 0")
            object.__setattr__(self, "width", 0.0)
        elif self.dither == "subtractive":
            if width is not None and width != step:
                raise ValueError("a subtractive dither has width equal to step")
            object.__setattr__(self, "width", step)
        else:
            if width is None:
                width = step
            if require_finite_real(width, name="width") <= 0.0:
                raise ValueError("a non-subtractive dither needs width > 0")
            object.__setattr__(self, "width", float(width))

    @property
    @_equation("EQ-MEAS-DES-131")
    def dither_width(self) -> float:
        """Return the dither width as a float.

        Returns:
            ``width`` (``0`` without dither).

        References:
            [EQ-MEAS-DES-131]. No mathematical equation is evaluated.

        """
        return 0.0 if self.width is None else float(self.width)

    @_equation("EQ-MEAS-DES-130")
    def index(self, value: float) -> int:
        """Return the bin index of a value.

        Args:
            value: Analogue value.

        Returns:
            ``floor(value / step + 1/2)``.

        References:
            [EQ-MEAS-DES-130].

        """
        return math.floor(value / self.step + 0.5)


@dataclass(frozen=True, slots=True)
class BinLaw:
    """Bin probabilities of one reading and their derivatives.

    Attributes:
        indices: Bin indices ``k`` kept.
        probabilities: ``p_k``.
        d_mean: ``d p_k / d mu``.
        d_sd: ``d p_k / d sigma``.

    References:
        [EQ-MEAS-DES-130]. No mathematical equation is evaluated.

    """

    indices: tuple[int, ...]
    probabilities: tuple[float, ...]
    d_mean: tuple[float, ...]
    d_sd: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class QuantizedInformation:
    """Information of a design through a quantizer and without it.

    Attributes:
        total: ``p x p`` information of the quantized records.
        unquantized: Information of the unquantized heteroscedastic model.

    References:
        [EQ-MEAS-DES-133]. No mathematical equation is evaluated.

    """

    total: Matrix
    unquantized: Matrix


@dataclass(frozen=True, slots=True)
class QuantizedDesign:
    """The best design of an exhaustive search.

    Attributes:
        points: Chosen design points.
        criterion: ``"D"`` or ``"A"``.
        value: ``ln det I`` for D or ``tr I^-1`` for A.
        information: Information of the chosen design.
        evaluated: Number of multisets enumerated.

    References:
        [EQ-MEAS-DES-134]. No mathematical equation is evaluated.

    """

    points: tuple[float, ...]
    criterion: str
    value: float
    information: Matrix
    evaluated: int


@_equation("EQ-MEAS-DES-142")
def _far_mass_bound(alpha: float) -> float:
    """Return an upper bound of the mass of a dithered bin far in a tail.

    Args:
        alpha: Standardized distance of the corner of the bin nearest to the
            mean, at least one.

    Returns:
        ``phi(alpha) / alpha``, zero beyond forty standard deviations. The
        mass is ``(1/W) int_0^W int_0^Q phi(x1 - a - b) da db`` and
        ``phi(x1 - a - b) <= phi(x1) exp(-alpha a)`` for ``a, b >= 0``, so the
        mass is at most ``phi(alpha) / alpha`` whatever the box (derived
        here).

    References:
        [EQ-MEAS-DES-142].

    """
    if alpha > 40.0:
        return 0.0
    return _INV_SQRT_2PI * math.exp(-0.5 * alpha * alpha) / alpha


@_equation("EQ-MEAS-DES-130")
@_equation("EQ-MEAS-DES-131")
@_equation("EQ-MEAS-DES-142")
def _bin_arrays(
    mean: float,
    sd: float,
    quantizer: Quantizer,
    k_lo: int,
    k_hi: int,
    negligible: float = 0.0,
) -> BinLaw:
    """Return the bin law of a non-subtractive or undithered quantizer.

    Args:
        mean: Reading mean ``mu``.
        sd: Reading standard deviation ``sigma``.
        quantizer: Step, scheme and dither width.
        k_lo: First bin index.
        k_hi: Last bin index.
        negligible: When positive, a dithered bin far in a tail keeps the
            closed form instead of the box integrals if the error that the
            closed form can put into the information, ``1e3 eps a^2 phi(a)
            (a^2 + 5)^2 / a``, is at most ``negligible / sigma^2`` (``a`` is
            the distance of the nearer corner). The factor ``phi(a)(a^2 +
            5)^2 / a`` bounds the contribution of the bin to every entry of
            the matrix: the mass is at most ``phi(a)/a``, ``|d log p / d mu|
            sigma`` at most ``a + 2/a`` and ``|d log p / d sigma| sigma`` at
            most ``a^2 + 5`` (derived here: the tilted weight of the box is
            stochastically below a Gamma(2) variable of rate ``a``). The
            factor ``1e3 eps a^2`` bounds the relative error of the closed
            form; it is an envelope of the measured errors (``9e-13`` at ten
            and ``1.6e-10`` at 36 standard deviations), not a theorem.

    Returns:
        Probabilities and derivatives for bins ``k_lo..k_hi``; bins whose
        probability underflows are dropped. A dithered bin whose nearer
        corner is ten or more standard deviations from the mean takes its
        probability and derivatives from the tilted box integrals (a bin
        whose mass is bounded by ``1e-300`` is dropped without them); every
        other bin is unchanged.

    References:
        [EQ-MEAS-DES-130], [EQ-MEAS-DES-131], [EQ-MEAS-DES-142].

    """
    q = quantizer.step
    w = quantizer.dither_width
    indices: list[int] = []
    probs: list[float] = []
    dmu: list[float] = []
    dsd: list[float] = []
    for k in range(k_lo, k_hi + 1):
        # Mirror a bin above the mean to keep the arguments of Phi small
        # or negative: p_k(mu) = p_{-k}(-mu) by the symmetry of the box.
        mirror = k * q > mean
        kk = -k if mirror else k
        mm = -mean if mirror else mean
        lo = (kk - 0.5) * q
        hi = (kk + 0.5) * q
        far_corner = 0.0
        # A bin whose nearer corner is within nine standard deviations (the
        # regime starts at ten) skips the call and its rounding of the corner.
        if (
            w != 0.0
            and ((hi - mm) + 0.5 * w) / sd <= -_NEARBY_CORNER
            and dithered_far_regime(lo, hi, w, mm, sd, narrow=False)
        ):
            far_corner = -dithered_nearer_corner(lo, hi, w, mm, sd)
            bound = _far_mass_bound(far_corner)
            if bound <= _TINY:
                continue
            square = far_corner * far_corner
            loss = _CLOSED_FORM_LOSS * square
            if bound * (square + 5.0) ** 2 * loss <= negligible:
                far_corner = 0.0
        if w == 0.0:
            x_hi = (hi - mm) / sd
            x_lo = (lo - mm) / sd
            p = _cdf(x_hi) - _cdf(x_lo)
            d_m = -(_pdf(x_hi) - _pdf(x_lo)) / sd
            d_s = -(x_hi * _pdf(x_hi) - x_lo * _pdf(x_lo)) / sd
        elif far_corner > 0.0:
            far = log_dithered_interval_mass(lo, hi, w, mm, sd)
            p = far.mass
            d_m = p * far.d_mu if p > 0.0 else 0.0
            d_s = p * far.d_sigma if p > 0.0 else 0.0
        else:
            h = 0.5 * w
            xs = [(c - mm) / sd for c in (hi + h, hi - h, lo + h, lo - h)]
            signs = (1.0, -1.0, -1.0, 1.0)
            p = sd * math.fsum(s * _psi(x) for s, x in zip(signs, xs, strict=True)) / w
            d_m = math.fsum(-s * _cdf(x) for s, x in zip(signs, xs, strict=True)) / w
            d_s = math.fsum(s * _pdf(x) for s, x in zip(signs, xs, strict=True)) / w
        if mirror:
            d_m = -d_m
        if p > _TINY:
            indices.append(k)
            probs.append(p)
            dmu.append(d_m)
            dsd.append(d_s)
    return BinLaw(tuple(indices), tuple(probs), tuple(dmu), tuple(dsd))


@_equation("EQ-MEAS-DES-130")
@_equation("EQ-MEAS-DES-131")
@_equation("EQ-MEAS-DES-142")
def _bin_law(
    mean: float, sd: float, quantizer: Quantizer, tail: float, negligible: float
) -> BinLaw:
    """Return the bin law of :func:`bin_probabilities` with an optional skip.

    Args:
        mean: Reading mean ``mu``.
        sd: Reading standard deviation ``sigma > 0``.
        quantizer: Undithered or non-subtractively dithered quantizer.
        tail: Number of standard deviations (plus the dither width) beyond
            which bins are dropped.
        negligible: Bound of ``sigma^2`` times the contribution to the
            information below which a far dithered bin keeps the closed form;
            zero keeps the box integrals for every far bin.

    Returns:
        A :class:`BinLaw`.

    Raises:
        ValueError: For a subtractive quantizer, a non-positive ``sd`` or too
            many bins.

    References:
        [EQ-MEAS-DES-130], [EQ-MEAS-DES-131], [EQ-MEAS-DES-142].

    """
    if quantizer.dither == "subtractive":
        raise ValueError("a subtractive dither gives a continuous reading")
    mu = require_finite_real(mean, name="mean")
    s = require_finite_real(sd, name="sd")
    if s <= 0.0:
        raise ValueError("sd must be positive")
    reach = tail * s + quantizer.dither_width + quantizer.step
    k_lo = math.floor((mu - reach) / quantizer.step)
    k_hi = math.ceil((mu + reach) / quantizer.step)
    if k_hi - k_lo + 1 > _MAX_BINS:
        raise ValueError("too many bins: increase the step or lower tail")
    return _bin_arrays(mu, s, quantizer, k_lo, k_hi, negligible)


@_equation("EQ-MEAS-DES-130")
@_equation("EQ-MEAS-DES-131")
@_equation("EQ-MEAS-DES-142")
@_scientific_method(
    "uncertis.bin_probabilities", operation="measurement.design.quantized_bin_law"
)
def bin_probabilities(
    mean: float, sd: float, quantizer: Quantizer, *, tail: float = _TAIL
) -> BinLaw:
    """Return the bin probabilities of a reading and their derivatives.

    Args:
        mean: Reading mean ``mu``.
        sd: Reading standard deviation ``sigma > 0``.
        quantizer: Undithered or non-subtractively dithered quantizer.
        tail: Number of standard deviations (plus the dither width) beyond
            which bins are dropped.

    Returns:
        A :class:`BinLaw` over the bins within ``tail sigma + w`` of ``mu``.
        A dithered bin whose nearer corner is ten or
        more standard deviations from the mean is evaluated without the
        cancellation of the closed form (EQ-MEAS-DES-142); every other bin is
        as before.

    Raises:
        ValueError: For a subtractive quantizer (a continuous reading), a
            non-positive ``sd`` or too many bins.

    References:
        [EQ-MEAS-DES-130], [EQ-MEAS-DES-131], [EQ-MEAS-DES-142].

    """
    return _bin_law(mean, sd, quantizer, tail, 0.0)


@_equation("EQ-MEAS-DES-132")
@_scientific_method(
    "uncertis.subtractive_density",
    operation="measurement.design.quantized_reading_density",
)
def subtractive_density(
    z: float, mean: float, sd: float, step: float
) -> tuple[float, float, float]:
    """Return the density of a subtractively dithered reading and its gradient.

    Args:
        z: Reading value.
        mean: ``mu``.
        sd: ``sigma > 0``.
        step: Step ``q`` (and dither width).

    Returns:
        ``(g, dg/dmu, dg/dsigma)`` with ``g = [Phi(x+) - Phi(x-)] / q``,
        ``x± = (z - mu ± q/2) / sigma``.

    References:
        [EQ-MEAS-DES-132].

    """
    flip = z > mean
    t = -(z - mean) if flip else (z - mean)
    x_p = (t + 0.5 * step) / sd
    x_m = (t - 0.5 * step) / sd
    g = (_cdf(x_p) - _cdf(x_m)) / step
    d_m = (-_pdf(x_p) + _pdf(x_m)) / (step * sd)
    d_s = (-x_p * _pdf(x_p) + x_m * _pdf(x_m)) / (step * sd)
    if flip:
        d_m = -d_m
    return g, d_m, d_s


@_equation("EQ-MEAS-DES-132")
def _point_info_subtractive(sd: float, step: float, panels: int) -> Matrix:
    """Return the information of a subtractively dithered reading.

    Args:
        sd: ``sigma``.
        step: ``q``.
        panels: Even number of Simpson panels.

    Returns:
        ``int grad g grad g' / g`` over ``mu ± (9 sigma + q)`` (the value
        does not depend on ``mu``; ``mu = 0`` is used).

    References:
        [EQ-MEAS-DES-132].

    """
    reach = _TAIL * sd + step
    h = 2.0 * reach / panels
    a = b = c = 0.0
    for i in range(panels + 1):
        weight = 1.0 if i in (0, panels) else (4.0 if i % 2 else 2.0)
        g, d_m, d_s = subtractive_density(-reach + i * h, 0.0, sd, step)
        if g <= _TINY:
            continue
        a += weight * d_m * d_m / g
        b += weight * d_m * d_s / g
        c += weight * d_s * d_s / g
    scale = h / 3.0
    return ((a * scale, b * scale), (b * scale, c * scale))


@_equation("EQ-MEAS-DES-130")
@_equation("EQ-MEAS-DES-131")
@_equation("EQ-MEAS-DES-132")
@_equation("EQ-MEAS-DES-142")
@_scientific_method(
    "uncertis.quantized_point_information",
    operation="measurement.design.quantized_reading_information",
)
def quantized_point_information(
    mean: float, sd: float, quantizer: Quantizer, *, panels: int = 4000
) -> Matrix:
    """Return the information of one quantized reading in ``(mu, sigma)``.

    Args:
        mean: Reading mean ``mu`` (it matters unless the dither is
            subtractive).
        sd: Reading standard deviation ``sigma > 0``.
        quantizer: Step, scheme and dither width.
        panels: Even number of Simpson panels for the subtractive scheme.

    Returns:
        The symmetric ``2 x 2`` matrix ``sum_k grad p_k grad p_k' / p_k`` or
        ``int grad g grad g' / g``.

    Raises:
        ValueError: For a non-positive ``sd`` or an odd ``panels``.

    Notes:
        A far dithered bin whose possible error in the matrix is bounded by
        ``1e-24 / sigma^2`` keeps the closed form of EQ-MEAS-DES-131 (the bound
        is derived in ``_bin_arrays``), so the box integrals are not paid for
        bins that cannot change the matrix.

    References:
        [EQ-MEAS-DES-130], [EQ-MEAS-DES-131], [EQ-MEAS-DES-132], [EQ-MEAS-DES-142].

    """
    integer_at_least(panels, "panels", 0)
    finite_real(mean, "mean")
    s = require_finite_real(sd, name="sd")
    if s <= 0.0:
        raise ValueError("sd must be positive")
    if quantizer.dither == "subtractive":
        if panels < 2 or panels % 2:
            raise ValueError("panels must be an even integer of at least 2")
        return _point_info_subtractive(s, quantizer.step, panels)
    law = _bin_law(mean, s, quantizer, _TAIL, _NEGLIGIBLE)
    a = b = c = 0.0
    for p, d_m, d_s in zip(law.probabilities, law.d_mean, law.d_sd, strict=True):
        a += d_m * d_m / p
        b += d_m * d_s / p
        c += d_s * d_s / p
    return ((a, b), (b, c))


@_equation("EQ-MEAS-DES-133")
@_scientific_method(
    "uncertis.relative_information_loss",
    operation="measurement.design.quantized_information_loss",
)
def relative_information_loss(
    mean: float, sd: float, quantizer: Quantizer
) -> tuple[float, float]:
    """Return the relative loss of the information of ``mu`` and of ``sigma``.

    Args:
        mean: Reading mean.
        sd: Reading standard deviation.
        quantizer: Step, scheme and dither width.

    Returns:
        ``(1 - I_mm sigma^2, 1 - I_ss sigma^2 / 2)``, the shortfall against
        the unquantized ``1 / sigma^2`` and ``2 / sigma^2``.

    References:
        [EQ-MEAS-DES-133].

    """
    info = quantized_point_information(mean, sd, quantizer)
    return 1.0 - info[0][0] * sd * sd, 1.0 - info[1][1] * sd * sd / 2.0


@_equation("EQ-MEAS-DES-104")
def _gradients(
    model: HeteroscedasticModel, theta: Sequence[float], d: float
) -> tuple[float, float, Vector, Vector]:
    """Return the moments and gradients of a reading.

    Args:
        model: Measurement model.
        theta: Parameter vector.
        d: Design point.

    Returns:
        ``(mu, sigma, grad mu, grad sigma)``.

    References:
        [EQ-MEAS-DES-104].

    """
    mu, sigma = model.moments(theta, d)
    g_mu, g_sd = model.gradients(theta, d)
    return mu, sigma, g_mu, g_sd


@_equation("EQ-MEAS-DES-104")
def _push(info: Matrix, g_mu: Vector, g_sd: Vector) -> Matrix:
    """Map a ``(mu, sigma)`` information to the parameter vector.

    Args:
        info: ``2 x 2`` information.
        g_mu: ``grad mu``.
        g_sd: ``grad sigma``.

    Returns:
        ``J' info J`` with the Jacobian rows ``grad mu`` and ``grad sigma``.

    References:
        [EQ-MEAS-DES-104].

    """
    p = len(g_mu)
    return tuple(
        tuple(
            info[0][0] * g_mu[i] * g_mu[j]
            + info[0][1] * (g_mu[i] * g_sd[j] + g_sd[i] * g_mu[j])
            + info[1][1] * g_sd[i] * g_sd[j]
            for j in range(p)
        )
        for i in range(p)
    )


@_equation("EQ-MEAS-DES-104")
@_equation("EQ-MEAS-DES-130")
@_equation("EQ-MEAS-DES-133")
@_scientific_method(
    "uncertis.quantized_information",
    operation="measurement.design.quantized_fisher_information",
)
def quantized_information(
    model: HeteroscedasticModel,
    theta: Sequence[float],
    design: Sequence[float],
    quantizer: Quantizer,
    *,
    panels: int = 4000,
) -> QuantizedInformation:
    """Return the information of a design read through a quantizer.

    Args:
        model: Gaussian model with mean and noise functions of ``(theta, d)``.
        theta: Parameter vector.
        design: Design points ``d_j`` (repeats allowed).
        quantizer: Step, scheme and dither width.
        panels: Simpson panels of the subtractive scheme.

    Returns:
        :class:`QuantizedInformation` with the quantized information and the
        unquantized one ``sum_j [grad mu grad mu' + 2 grad sigma grad sigma']
        / sigma^2``.

    Raises:
        ValueError: For an empty design.

    References:
        [EQ-MEAS-DES-130], [EQ-MEAS-DES-133], [EQ-MEAS-DES-104].

    """
    points = as_vector(design, name="design")
    if not points:
        raise ValueError("design must not be empty")
    p = model.dimension
    total: Matrix = tuple(tuple(0.0 for _ in range(p)) for _ in range(p))
    free = total
    for d in points:
        mu, sigma, g_mu, g_sd = _gradients(model, theta, d)
        total = _add(
            total,
            _push(
                quantized_point_information(mu, sigma, quantizer, panels=panels),
                g_mu,
                g_sd,
            ),
        )
        free = _add(
            free,
            _push(((1.0 / sigma**2, 0.0), (0.0, 2.0 / sigma**2)), g_mu, g_sd),
        )
    return QuantizedInformation(total, free)


@_equation("EQ-MEAS-DES-139")
def _score_in_log_space(mean: float, sd: float, k: int, step: float) -> bool:
    """Return whether an undithered observed bin is scored in log space.

    Args:
        mean: Reading mean ``mu``.
        sd: Reading standard deviation ``sigma``.
        k: Observed bin index.
        step: Bin width ``q``.

    Returns:
        ``True`` when the nearer standardized edge is at least ten in
        magnitude (the difference of the two distribution values has lost
        digits there and underflows near 38) or ``width (nearer edge +
        width) <= 1e-2`` for the standardized width; ``False`` elsewhere,
        where the direct route is kept bit for bit.

    References:
        [EQ-MEAS-DES-139].

    """
    z_lo = ((k - 0.5) * step - mean) / sd
    z_hi = ((k + 0.5) * step - mean) / sd
    near = 0.0 if z_lo < 0.0 < z_hi else min(abs(z_lo), abs(z_hi))
    width = z_hi - z_lo
    return near >= _SCORE_FAR or width * (near + width) <= _SCORE_NARROW


@_equation("EQ-MEAS-DES-134")
@_equation("EQ-MEAS-DES-139")
@_equation("EQ-MEAS-DES-142")
def quantized_score(
    model: HeteroscedasticModel,
    theta: Sequence[float],
    design: Sequence[float],
    readings: Sequence[float],
    quantizer: Quantizer,
) -> Vector:
    """Return the score of one record of quantized readings.

    An undithered bin whose nearer edge is ten or more standard deviations from the
    mean, or whose standardized width is tiny, is scored from the log bin mass of
    :func:`uncertis.measurement.design.information.quantized_tails.log_bin_mass`; a bin
    beyond about ``38 sigma`` then has a score where the direct bin probability
    underflows. A non-subtractively dithered bin in the regime of
    :func:`~uncertis.stats.distributions._interval_mass.dithered_far_regime`
    (nearer corner ten or more standard deviations from the mean, or a narrow
    box at any distance) is scored from the log mass of
    :func:`uncertis.stats.distributions._interval_mass.log_dithered_interval_mass`
    and has a score as long as the log probability and both slopes are
    doubles (a nearer corner up to about ``1.3e154`` standard deviations for
    ``sigma = 1``).
    Every other value is unchanged.

    Args:
        model: Gaussian model.
        theta: Parameter vector.
        design: Design points.
        readings: Bin indices (``"none"``, ``"non_subtractive"``) or reading
            values (``"subtractive"``), one per design point.
        quantizer: Step, scheme and dither width.

    Returns:
        ``sum_j [(d log p_j / d mu) grad mu_j + (d log p_j / d sigma) grad
        sigma_j]``; its mean is zero and its covariance is the information.

    Raises:
        ValueError: If the lengths differ, a bin has zero probability, or
            the log probability of a dithered bin or one of its slopes is not
            a double (a nearer corner beyond about ``1.3e154`` standard
            deviations).

    References:
        [EQ-MEAS-DES-134], [EQ-MEAS-DES-139], [EQ-MEAS-DES-142].

    """
    points = as_vector(design, name="design")
    if len(readings) != len(points):
        raise ValueError("readings and design must have the same length")
    out = [0.0] * model.dimension
    for d, r in zip(points, readings, strict=True):
        mu, sigma, g_mu, g_sd = _gradients(model, theta, d)
        if quantizer.dither == "subtractive":
            g, d_m, d_s = subtractive_density(float(r), mu, sigma, quantizer.step)
        else:
            k = int(r)
            if quantizer.dither == "none" and _score_in_log_space(
                mu, sigma, k, quantizer.step
            ):
                log_mass = log_gaussian_interval_mass(
                    (k - 0.5) * quantizer.step,
                    (k + 0.5) * quantizer.step,
                    mu,
                    sigma,
                )
                if not math.isfinite(log_mass.log_mass):
                    raise ValueError("the observed bin has zero probability")
                for i in range(model.dimension):
                    out[i] += log_mass.d_mu * g_mu[i] + log_mass.d_sigma * g_sd[i]
                continue
            if quantizer.dither == "non_subtractive":
                lo, hi = (k - 0.5) * quantizer.step, (k + 0.5) * quantizer.step
                w = quantizer.dither_width
                if dithered_far_regime(lo, hi, w, mu, sigma):
                    far = log_dithered_interval_mass(lo, hi, w, mu, sigma)
                    if far.status != INTERVAL_OK:
                        raise ValueError(
                            "the log probability of the observed bin or its "
                            "slopes are not representable as doubles"
                        )
                    for i in range(model.dimension):
                        out[i] += far.d_mu * g_mu[i] + far.d_sigma * g_sd[i]
                    continue
            law = _bin_arrays(mu, sigma, quantizer, k, k)
            if not law.indices:
                raise ValueError("the observed bin has zero probability")
            g, d_m, d_s = law.probabilities[0], law.d_mean[0], law.d_sd[0]
        if g <= _TINY:
            raise ValueError("the observed reading has zero density")
        for i in range(model.dimension):
            out[i] += (d_m * g_mu[i] + d_s * g_sd[i]) / g
    return tuple(out)


@_equation("EQ-MEAS-DES-131")
@_equation("EQ-MEAS-DES-132")
@_scientific_method(
    "uncertis.simulate_quantized_readings",
    operation="measurement.design.quantized_record_simulation",
)
def simulate_quantized_readings(
    model: HeteroscedasticModel,
    theta: Sequence[float],
    design: Sequence[float],
    quantizer: Quantizer,
    generator: random.Random,
) -> tuple[float, ...]:
    """Draw one record through the quantizer by its mechanism.

    Args:
        model: Gaussian model.
        theta: Parameter vector.
        design: Design points.
        quantizer: Step, scheme and dither width.
        generator: A ``random.Random``.

    Returns:
        Bin indices (as floats) for no dither and a non-subtractive dither,
        and ``q k - u`` for a subtractive dither with ``k`` the bin of ``y +
        u``, the dither ``u`` uniform on ``(-q/2, q/2)``.

    References:
        [EQ-MEAS-DES-131], [EQ-MEAS-DES-132].

    """
    out = []
    w = quantizer.dither_width
    for d in as_vector(design, name="design"):
        mu, sigma = model.moments(theta, d)
        y = mu + sigma * generator.gauss(0.0, 1.0)
        u = generator.uniform(-0.5 * w, 0.5 * w) if w > 0.0 else 0.0
        k = quantizer.index(y + u)
        if quantizer.dither == "subtractive":
            out.append(k * quantizer.step - u)
        else:
            out.append(float(k))
    return tuple(out)


@_equation("EQ-MEAS-DES-134")
@_scientific_method(
    "uncertis.best_quantized_design",
    operation="measurement.design.quantized_design_search",
)
def best_quantized_design(
    model: HeteroscedasticModel,
    theta: Sequence[float],
    candidates: Sequence[float],
    runs: int,
    quantizer: Quantizer,
    *,
    criterion: str = "D",
    panels: int = 4000,
) -> QuantizedDesign:
    """Return the best multiset of candidate points by exhaustive search.

    Args:
        model: Gaussian model.
        theta: Parameter vector.
        candidates: Candidate design points.
        runs: Number of readings ``n``.
        quantizer: Step, scheme and dither width.
        criterion: ``"D"`` (maximise ``ln det I``) or ``"A"`` (minimise
            ``tr I^-1``).
        panels: Simpson panels of the subtractive scheme.

    Returns:
        A :class:`QuantizedDesign`; the first multiset in index order wins a
        tie.

    Raises:
        ValueError: For an unknown criterion, empty candidates, ``runs < 1``
            or more than 200000 multisets.

    References:
        [EQ-MEAS-DES-134].

    """
    if criterion not in ("D", "A"):
        raise ValueError("criterion must be 'D' or 'A'")
    points = as_vector(candidates, name="candidates")
    n = require_non_negative_integer(runs, name="runs")
    if not points or n < 1:
        raise ValueError("candidates must be non-empty and runs at least 1")
    if math.comb(len(points) + n - 1, n) > _MAX_DESIGNS:
        raise ValueError("too many multisets to enumerate")
    p = model.dimension
    blocks = []
    for d in points:
        mu, sigma, g_mu, g_sd = _gradients(model, theta, d)
        blocks.append(
            _push(
                quantized_point_information(mu, sigma, quantizer, panels=panels),
                g_mu,
                g_sd,
            )
        )
    best: tuple[float, tuple[int, ...], Matrix] | None = None
    count = 0
    zero: Matrix = tuple(tuple(0.0 for _ in range(p)) for _ in range(p))
    for combo in itertools.combinations_with_replacement(range(len(points)), n):
        info = zero
        for i in combo:
            info = _add(info, blocks[i])
        value = _criterion_value(info, criterion)
        count += 1
        better = best is None or (
            value > best[0] if criterion == "D" else value < best[0]
        )
        if better:
            best = (value, combo, info)
    assert best is not None
    return QuantizedDesign(
        tuple(points[i] for i in best[1]), criterion, best[0], best[2], count
    )


@_equation("EQ-MEAS-DES-134")
@_scientific_method(
    "uncertis.best_dither_width", operation="measurement.design.dither_width_selection"
)
def best_dither_width(
    model: HeteroscedasticModel,
    theta: Sequence[float],
    design: Sequence[float],
    step: float,
    widths: Sequence[float],
    *,
    criterion: str = "D",
) -> tuple[float, float, tuple[float, ...]]:
    """Return the non-subtractive dither width that is best on a grid.

    Args:
        model: Gaussian model.
        theta: Parameter vector.
        design: Design points.
        step: Quantizer step ``q``.
        widths: Candidate widths ``w >= 0``; ``0`` is the undithered reading.
        criterion: ``"D"`` or ``"A"``.

    Returns:
        ``(best width, its criterion value, the values on the grid)``; the
        first width wins a tie.

    Raises:
        ValueError: For an unknown criterion or an empty grid.

    References:
        [EQ-MEAS-DES-134].

    """
    if criterion not in ("D", "A"):
        raise ValueError("criterion must be 'D' or 'A'")
    grid = as_vector(widths, name="widths")
    if not grid:
        raise ValueError("widths must not be empty")
    values = []
    for w in grid:
        quantizer = (
            Quantizer(step) if w == 0.0 else Quantizer(step, "non_subtractive", w)
        )
        info = quantized_information(model, theta, design, quantizer).total
        values.append(_criterion_value(info, criterion))
    pick = 0
    for i, v in enumerate(values):
        if (v > values[pick]) if criterion == "D" else (v < values[pick]):
            pick = i
    return grid[pick], values[pick], tuple(values)
