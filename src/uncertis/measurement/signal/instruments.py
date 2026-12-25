"""Instrument response, quantization and a Gaussian-quantized observation chain.

An observation is the end of a chain: a physical quantity ``q``, an
instrument response ``r = h(q)``, analog noise, then clipping and
quantization to an integer code. This module gives the pieces with their
exact laws:

- a saturating quantizer whose code probabilities are the Gaussian mass of
  each bin, the tails assigned to the end codes, evaluated with stable tails
  and log-differences; its log-likelihood and the Fisher information it
  retains [EQ-MEAS-INST-001];
- the mean and variance of one quantized reading, which show that averaging
  readings of a constant, undithered input keeps the quantization bias, and
  a resolution assessment that reports the resolution bound instead of
  ``s / sqrt(n)`` when the readings do not span several codes
  [EQ-MEAS-INST-002];
- static responses (affine and polynomial with a calibrated range, dead
  band, backlash with explicit initial memory) and the exact rotation of a
  misaligned axis [EQ-MEAS-INST-003];
- a first-order sensor with exact zero-order-hold discretization and resets
  [EQ-MEAS-INST-004];
- an exposure (window-average) operator with its matrix-free adjoint
  [EQ-MEAS-INST-005];
- the covariance of affine sensors that share an offset, and an observation
  chain ``affine response + Gaussian noise + quantizer`` with an exact
  likelihood [EQ-MEAS-INST-006].

These are analytical instrument surrogates, not instrument drivers: the
user supplies the hardware limits and the calibration evidence.

References:
    [REF-JCGM-200-2012, entries 4.12, 4.14, 4.16 and 4.17],
    [REF-JCGM-GUM-6-2020].

"""

from __future__ import annotations

import math
import numbers
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import finite_entries, integer_at_least
from uncertis.stats.distributions._interval_mass import log_interval_mass_value

__all__ = [
    "AffineResponse",
    "Backlash",
    "ExposureOperator",
    "FirstOrderSensor",
    "GaussianQuantizedChain",
    "LatentFit",
    "PolynomialResponse",
    "QuantizedReading",
    "Quantizer",
    "ReadingMoments",
    "ResolutionAssessment",
    "affine_observation_covariance",
    "dead_band",
    "resolution_assessment",
    "rotation_matrix",
    "small_angle_rotation",
]

_SQRT2 = math.sqrt(2.0)
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
# Beyond this standardized distance the five-term asymptotic series of
# ``_log_upper_tail`` is off by up to 1e-11, and below this width measure the
# subtraction in ``_log_bin_probability`` loses digits (ADR-0357).
_FAR_TAIL = 25.0
_NARROW_BIN = 1e-2
# Largest number of codes whose probabilities are enumerated in one call.
_MAX_CODES = 1_000_000
# Codes of this size or smaller are exact in a float, so the edge correction
# of ``Quantizer.quantize`` is meaningful.
_EXACT_CODE = 2.0**52


@_equation("EQ-MEAS-INST-005")
def _require_integer(value: object, name: str) -> None:
    """Refuse a value that is not an integer (a boolean or a float is not).

    Args:
        value: Candidate integer.
        name: Field name used in the message.

    Raises:
        ValueError: If ``value`` is not an integer.

    References:
        [EQ-MEAS-INST-005]. No mathematical equation is evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer")


@_equation("EQ-MEAS-INST-001")
def _upper_tail(z: float) -> float:
    """Return ``P(Z > z)`` for a standard normal ``Z``.

    Args:
        z: Standardized value; infinities allowed.

    Returns:
        The upper tail probability.

    References:
        [EQ-MEAS-INST-001].

    """
    return 0.5 * math.erfc(z / _SQRT2)


@_equation("EQ-MEAS-INST-001")
def _log_upper_tail(z: float) -> float:
    """Return ``log P(Z > z)`` without underflow for large ``z``.

    Args:
        z: Standardized value.

    Returns:
        The log upper tail; the asymptotic series of the Mills ratio is used
        beyond ``z = 25``.

    References:
        [EQ-MEAS-INST-001].

    """
    if z == math.inf:
        return -math.inf
    if z < 25.0:
        return math.log(_upper_tail(z))
    inv = 1.0 / (z * z)
    series = 1.0 - inv + 3.0 * inv**2 - 15.0 * inv**3 + 105.0 * inv**4
    return -0.5 * z * z - math.log(z) - _LOG_SQRT_2PI + math.log(series)


@_equation("EQ-MEAS-INST-001")
def _log_bin_probability(lo: float, hi: float) -> float:
    """Return ``log P(lo < Z <= hi)`` by a stable log-difference.

    Args:
        lo: Lower standardized edge (may be ``-inf``).
        hi: Upper standardized edge (may be ``inf``), ``hi > lo``.

    Returns:
        The log probability of the interval.

    References:
        [EQ-MEAS-INST-001].

    """
    if lo >= 0.0:
        a, b = _log_upper_tail(lo), _log_upper_tail(hi)
    elif hi <= 0.0:
        a, b = _log_upper_tail(-hi), _log_upper_tail(-lo)
    else:
        return math.log1p(-(_upper_tail(-lo) + _upper_tail(hi)))
    if b == -math.inf:
        return a
    return a + math.log1p(-math.exp(b - a))


@_equation("EQ-MEAS-DES-139")
def _needs_stable_mass(lo: float, hi: float) -> bool:
    """Return whether the log-difference route of a bin loses digits.

    Args:
        lo: Lower standardized edge (may be ``-inf``).
        hi: Upper standardized edge (may be ``inf``), ``hi > lo``.

    Returns:
        ``True`` for a bin lying in one tail with an edge at least 25
        standard deviations from the mean, the nearer one or a finite
        farther one (the old route evaluates the asymptotic series at either
        edge, and the loss is amplified in a narrow bin), or a bin so narrow
        that ``width (nearer edge + width)`` is at most ``1e-2`` (the
        subtraction then loses digits). ``False`` elsewhere, where the old
        route is kept bit for bit.

    References:
        [EQ-MEAS-DES-139].

    """
    one_tail = not lo < 0.0 < hi
    near = min(abs(lo), abs(hi)) if one_tail else 0.0
    if one_tail and (
        near >= _FAR_TAIL or _FAR_TAIL <= max(abs(lo), abs(hi)) < math.inf
    ):
        return True
    width = hi - lo
    return width * (near + width) <= _NARROW_BIN


@_equation("EQ-MEAS-INST-001")
def _density(z: float) -> float:
    """Return the standard normal density, zero at infinity.

    Args:
        z: Standardized value.

    Returns:
        ``phi(z)``.

    References:
        [EQ-MEAS-INST-001].

    """
    if math.isinf(z):
        return 0.0
    return math.exp(-0.5 * z * z - _LOG_SQRT_2PI)


@dataclass(frozen=True)
class QuantizedReading:
    """One quantized reading with its raw integer code.

    Attributes:
        code: Raw integer code as produced.
        value: ``offset + code * step``.
        status: ``"ok"``, ``"low_saturated"`` or ``"high_saturated"``: the
            analog value lay beyond the nominal bin of the end code. The
            code alone cannot tell; its likelihood is the whole tail mass.

    References:
        [EQ-MEAS-INST-001]. No mathematical equation is evaluated.

    """

    code: int
    value: float
    status: str


@dataclass(frozen=True)
class ReadingMoments:
    """Mean and variance of one quantized reading of a Gaussian input.

    Attributes:
        mean: Expected quantized value.
        variance: Variance of the quantized value.
        bias: ``mean - mu``; the mean of ``n`` independent readings keeps
            this bias and has variance ``variance / n``.
        uniform_model_variance: ``sigma^2 + step^2 / 12``, the conventional
            approximation, valid only when the noise spans the step and no
            code saturates.

    References:
        [EQ-MEAS-INST-002]. No mathematical equation is evaluated.

    """

    mean: float
    variance: float
    bias: float
    uniform_model_variance: float


@dataclass(frozen=True)
class Quantizer:
    """A uniform quantizer with round-to-nearest codes and optional clipping.

    Code ``k`` covers ``[offset + (k - 1/2) step, offset + (k + 1/2) step)``:
    ties round up. Codes outside ``[code_min, code_max]`` are clipped to the
    end codes, whose bins then extend to infinity.

    Attributes:
        step: Quantization step, positive.
        offset: Value of code 0.
        code_min: Lowest code, or ``None`` for no lower clipping.
        code_max: Highest code, or ``None`` for no upper clipping.

    References:
        [EQ-MEAS-INST-001], [REF-JCGM-200-2012, entry 4.14].

    """

    step: float
    offset: float = 0.0
    code_min: int | None = None
    code_max: int | None = None

    @_equation("EQ-MEAS-INST-001")
    def __post_init__(self) -> None:
        """Validate the step and the code range.

        References:
            [EQ-MEAS-INST-001]. No mathematical equation is evaluated.

        """
        if not (math.isfinite(self.step) and self.step > 0.0):
            raise ValueError("step must be positive and finite")
        require_finite_real(self.offset, name="offset")
        if (
            self.code_min is not None
            and self.code_max is not None
            and self.code_min > self.code_max
        ):
            raise ValueError("code_min must not exceed code_max")

    @_equation("EQ-MEAS-INST-001")
    def value(self, code: int) -> float:
        """Return the value represented by ``code``.

        Args:
            code: Integer code.

        Returns:
            ``offset + code * step``.

        References:
            [EQ-MEAS-INST-001]. No mathematical equation is evaluated.

        """
        return self.offset + code * self.step

    @_equation("EQ-MEAS-INST-001")
    @_scientific_method(
        "uncertis.quantizer.edges", operation="measurement.quantization.code_interval"
    )
    def edges(self, code: int) -> tuple[float, float]:
        """Return the analog interval that produces ``code``.

        Args:
            code: Integer code inside the range.

        Returns:
            ``(lower, upper)``; infinite at a saturated end.

        References:
            [EQ-MEAS-INST-001].

        """
        lower = self.offset + (code - 0.5) * self.step
        upper = self.offset + (code + 0.5) * self.step
        if self.code_min is not None and code == self.code_min:
            lower = -math.inf
        if self.code_max is not None and code == self.code_max:
            upper = math.inf
        return lower, upper

    @_equation("EQ-MEAS-INST-001")
    def quantize(self, analog: float) -> QuantizedReading:
        """Quantize one analog value, keeping the raw code and its status.

        Args:
            analog: Analog value.

        Returns:
            The reading. The code ``k`` satisfies
            ``lower <= analog < upper`` for ``edges(k)`` computed with the
            same float expressions, so a value just below a half step is not
            rounded up by the addition of ``0.5``.

        Raises:
            ValueError: If ``|analog - offset| / step`` exceeds the largest
                float and the end of the code range on that side is not
                clipped (the code is not representable). A clipped side
                returns the saturated end code instead.

        References:
            [EQ-MEAS-INST-001]. No mathematical equation is evaluated.

        """
        x = require_finite_real(analog, name="analog")
        z = (x - self.offset) / self.step
        status = "ok"
        if not math.isfinite(z):
            if z > 0.0 and self.code_max is not None:
                return QuantizedReading(
                    self.code_max, self.value(self.code_max), "high_saturated"
                )
            if z < 0.0 and self.code_min is not None:
                return QuantizedReading(
                    self.code_min, self.value(self.code_min), "low_saturated"
                )
            raise ValueError(
                f"analog value {x!r} is too far from the offset for step "
                f"{self.step!r}: its code is not representable"
            )
        code = math.floor(z + 0.5)
        if abs(z) < _EXACT_CODE:
            for _ in range(4):
                if x < self.offset + (code - 0.5) * self.step:
                    code -= 1
                elif x >= self.offset + (code + 0.5) * self.step:
                    code += 1
                else:
                    break
        if self.code_min is not None and code < self.code_min:
            code, status = self.code_min, "low_saturated"
        if self.code_max is not None and code > self.code_max:
            code, status = self.code_max, "high_saturated"
        return QuantizedReading(code, self.value(code), status)

    @_equation("EQ-MEAS-INST-001")
    def _codes(self, mu: float, sigma: float) -> range:
        """Return the codes that carry probability for ``N(mu, sigma^2)``.

        Args:
            mu: Mean of the analog value.
            sigma: Standard deviation.

        Returns:
            The full range when clipped at both ends, otherwise the codes
            within 39 standard deviations (beyond which a normal tail is
            zero in double precision).

        References:
            [EQ-MEAS-INST-001]. No mathematical equation is evaluated.

        """
        reach = 39.0 * sigma + self.step
        lo = self._support_end((mu - reach - self.offset) / self.step, math.floor)
        hi = self._support_end((mu + reach - self.offset) / self.step, math.ceil)
        if self.code_min is not None:
            lo = max(lo, self.code_min)
            hi = max(hi, self.code_min)
        if self.code_max is not None:
            hi = min(hi, self.code_max)
            lo = min(lo, self.code_max)
        if hi - lo + 1 > _MAX_CODES:
            raise ValueError(
                f"the probability support spans {hi - lo + 1} codes (sigma / step "
                f"is too large), above the limit of {_MAX_CODES}; use a larger "
                "step or clip the quantizer"
            )
        return range(lo, hi + 1)

    @_equation("EQ-MEAS-INST-001")
    def _support_end(self, z: float, rounder: Any) -> int:
        """Return one end of the code support from a position in steps.

        Args:
            z: Position of the end in units of the step, possibly infinite.
            rounder: ``math.floor`` for the lower end, ``math.ceil`` for the
                upper end.

        Returns:
            The integer end; an infinite position gives the clipped end code.

        Raises:
            ValueError: If the position is infinite and that side is not
                clipped.

        References:
            [EQ-MEAS-INST-001]. No mathematical equation is evaluated.

        """
        if math.isfinite(z):
            return int(rounder(z))
        end = self.code_min if z < 0.0 else self.code_max
        if end is None:
            raise ValueError(
                "the probability support is not representable: mu and sigma are "
                "too large for the step and the quantizer is not clipped"
            )
        return end

    @_equation("EQ-MEAS-DES-139")
    @_equation("EQ-MEAS-INST-001")
    def _log_code_mass(self, code: int, mu: float, sigma: float) -> float:
        """Return ``log P(code)`` for ``N(mu, sigma^2)``.

        Args:
            code: Integer code inside the range.
            mu: Mean of the analog value.
            sigma: Standard deviation, positive.

        Returns:
            The log probability: the log-difference of the two tails, or,
            where that route loses digits (far tail, very narrow bin), the
            interval kernel of EQ-MEAS-DES-139.

        References:
            [EQ-MEAS-INST-001], [EQ-MEAS-DES-139].

        """
        lo, hi = self.edges(code)
        if not lo < hi:
            raise ValueError(
                f"the step {self.step!r} is below the floating-point resolution "
                f"of the bin edges at code {code}: the bin has no width"
            )
        zl, zh = (lo - mu) / sigma, (hi - mu) / sigma
        if _needs_stable_mass(zl, zh):
            return log_interval_mass_value(lo, hi, mu, sigma)
        return _log_bin_probability(zl, zh)

    @_equation("EQ-MEAS-INST-001")
    @_scientific_method(
        "uncertis.quantizer.code_probabilities",
        operation="measurement.quantization.code_distribution",
    )
    def code_probabilities(self, mu: float, sigma: float) -> dict[int, float]:
        """Return ``P(code = k)`` for a Gaussian analog value.

        Args:
            mu: Mean of the analog value.
            sigma: Its standard deviation; zero gives a single code.

        Returns:
            Code probabilities, saturated tails included; they sum to one.

        Raises:
            ValueError: If ``sigma`` is negative or not finite, if the
                support spans more than one million codes, if it is not
                representable for an unclipped quantizer, or if the step is
                below the floating-point resolution of the bin edges at
                ``mu`` (so that a bin has no width and the masses would not
                sum to one).

        References:
            [EQ-MEAS-INST-001].

        """
        m = require_finite_real(mu, name="mu")
        s = require_finite_real(sigma, name="sigma")
        if s < 0.0:
            raise ValueError("sigma must be non-negative")
        if s == 0.0:
            return {self.quantize(m).code: 1.0}
        out: dict[int, float] = {}
        for k in self._codes(m, s):
            out[k] = math.exp(self._log_code_mass(k, m, s))
        return out

    @_equation("EQ-MEAS-INST-001")
    def log_likelihood(self, codes: Sequence[int], mu: float, sigma: float) -> float:
        """Return the exact log-likelihood of observed codes.

        A saturated code contributes the log of its tail mass, never the
        density at the end value.

        Args:
            codes: Observed codes inside the range.
            mu: Mean of the analog value.
            sigma: Its standard deviation, positive.

        Returns:
            ``sum log P(code_i)``; ``-inf`` if a code is impossible.

        References:
            [EQ-MEAS-INST-001].

        """
        m = require_finite_real(mu, name="mu")
        s = require_finite_real(sigma, name="sigma")
        if s <= 0.0:
            raise ValueError("sigma must be positive")
        total = 0.0
        for k in codes:
            if (self.code_min is not None and k < self.code_min) or (
                self.code_max is not None and k > self.code_max
            ):
                raise ValueError(f"code {k} is outside the code range")
            total += self._log_code_mass(k, m, s)
        return total

    @_equation("EQ-MEAS-INST-001")
    def fisher_information(self, mu: float, sigma: float) -> float:
        """Return the Fisher information about ``mu`` in one quantized code.

        Args:
            mu: Mean of the analog value.
            sigma: Its standard deviation, positive.

        Returns:
            ``sum_k (dP_k / dmu)^2 / P_k``; never more than the analog
            information ``1 / sigma^2``.

        References:
            [EQ-MEAS-INST-001].

        """
        s = require_finite_real(sigma, name="sigma")
        if s <= 0.0:
            raise ValueError("sigma must be positive")
        terms = []
        for k, p in self.code_probabilities(mu, s).items():
            if p <= 0.0:
                continue
            lo, hi = self.edges(k)
            dp = (_density((lo - mu) / s) - _density((hi - mu) / s)) / s
            terms.append(dp * dp / p)
        return math.fsum(terms)

    @_equation("EQ-MEAS-INST-002")
    @_scientific_method(
        "uncertis.quantizer.reading_moments",
        operation="measurement.quantization.reading_statistics",
    )
    def reading_moments(self, mu: float, sigma: float) -> ReadingMoments:
        """Return the mean and variance of one quantized reading.

        Args:
            mu: Mean of the analog value (a constant input when ``sigma`` is
                the input noise).
            sigma: Standard deviation of the analog noise; zero allowed.

        Returns:
            The exact moments and the bias against ``mu``.

        References:
            [EQ-MEAS-INST-002].

        """
        probs = self.code_probabilities(mu, sigma)
        # Centre on the nearest code value to keep the sums well conditioned.
        centre = self.quantize(mu).value
        mean_dev = math.fsum((self.value(k) - centre) * p for k, p in probs.items())
        mean = centre + mean_dev
        var = math.fsum(
            (self.value(k) - centre - mean_dev) ** 2 * p for k, p in probs.items()
        )
        bias = (centre - mu) + mean_dev
        return ReadingMoments(mean, var, bias, sigma**2 + self.step**2 / 12.0)


@dataclass(frozen=True)
class ResolutionAssessment:
    """What the spread of quantized readings can say about their mean.

    Attributes:
        n: Number of readings.
        distinct_codes: Number of different codes observed (readings more
            than half a step apart are different codes).
        spans_codes: Whether at least ``min_codes`` different values occur.
        mean: Arithmetic mean.
        u_mean: ``s / sqrt(n)`` when the readings span the codes, else
            ``None``.
        resolution_bound: ``step / sqrt(12)``, the standard uncertainty of
            a rectangular resolution error.
        possible_bias: ``step / 2``, the largest bias a constant undithered
            input can leave in the mean.
        message: Plain statement of which of the two applies.

    References:
        [EQ-MEAS-INST-002]. No mathematical equation is evaluated.

    """

    n: int
    distinct_codes: int
    spans_codes: bool
    mean: float
    u_mean: float | None
    resolution_bound: float
    possible_bias: float
    message: str


@_equation("EQ-MEAS-INST-002")
def _distinct_codes(values: Sequence[float], step: float) -> int:
    """Count the groups of readings that lie more than half a step apart.

    Readings of one code differ by rounding only and readings of different
    codes by at least a step, so sorting the readings and opening a new group
    when a reading is more than ``step / 2`` above the first of the current
    group counts the codes without reference to the offset of the code grid
    and without dividing the readings by the step.

    Args:
        values: Finite readings.
        step: Positive quantization step.

    Returns:
        The number of groups.

    References:
        [EQ-MEAS-INST-002]. No mathematical equation is evaluated.

    """
    half = 0.5 * step
    count = 0
    anchor = math.nan
    for v in sorted(values):
        if count == 0 or v - anchor > half:
            count += 1
            anchor = v
    return count


@_equation("EQ-MEAS-INST-002")
def _sample_deviation(values: Sequence[float], mean: float) -> float:
    """Return the sample standard deviation without squaring raw deviations.

    Args:
        values: Finite readings, at least two.
        mean: Their mean.

    Returns:
        ``sqrt(sum (v - mean)^2 / (n - 1))``, computed from deviations
        divided by the largest one.

    Raises:
        ValueError: If a deviation or the result exceeds the largest float.

    References:
        [EQ-MEAS-INST-002].

    """
    devs = [v - mean for v in values]
    peak = max(abs(d) for d in devs)
    if peak == 0.0:
        return 0.0
    s = peak * math.sqrt(math.fsum((d / peak) ** 2 for d in devs) / (len(devs) - 1))
    if not math.isfinite(s):
        raise ValueError(
            f"the standard deviation of readings of magnitude "
            f"{max(abs(v) for v in values):.3g} is not representable; rescale "
            "the readings"
        )
    return s


@_equation("EQ-MEAS-INST-002")
@_scientific_method(
    "uncertis.resolution_assessment",
    operation="measurement.quantization.averaging_assessment",
)
def resolution_assessment(
    readings: Sequence[float], step: float, *, min_codes: int = 3
) -> ResolutionAssessment:
    """Decide whether ``s / sqrt(n)`` describes the mean of quantized readings.

    Args:
        readings: Quantized readings.
        step: Quantization step.
        min_codes: Distinct values required before ``s / sqrt(n)`` is
            reported. The default of three is a convention of this library,
            not a published threshold.

    Returns:
        The assessment; with fewer distinct values the resolution bound and
        the possible bias are reported instead. Readings belong to different
        codes when they differ by more than half a step, whatever the offset
        of the code grid, so ``0.5, 1.5, 2.5`` are three codes and readings
        that differ only by rounding are one.

    Raises:
        ValueError: If fewer than two readings are given, a reading is not
            finite, ``step`` is not positive, or the sample standard
            deviation is not representable (readings of a magnitude whose
            spread exceeds the largest float).

    References:
        [EQ-MEAS-INST-002].

    """
    integer_at_least(min_codes, "min_codes", 0)
    xs = [require_finite_real(v, name="readings") for v in readings]
    if len(xs) < 2:
        raise ValueError("at least two readings are required")
    h = require_finite_real(step, name="step")
    if h <= 0.0:
        raise ValueError("step must be positive")
    n = len(xs)
    distinct = _distinct_codes(xs, h)
    try:
        mean = math.fsum(xs) / n
    except OverflowError:
        mean = math.fsum(v / n for v in xs)
    spans = distinct >= min_codes
    bound = h / math.sqrt(12.0)
    if spans:
        s = _sample_deviation(xs, mean)
        return ResolutionAssessment(
            n,
            distinct,
            True,
            mean,
            s / math.sqrt(n),
            bound,
            h / 2.0,
            "readings span several codes; s / sqrt(n) is reported",
        )
    return ResolutionAssessment(
        n,
        distinct,
        False,
        mean,
        None,
        bound,
        h / 2.0,
        f"only {distinct} distinct code(s): averaging does not reduce the "
        "resolution error; report the resolution bound and a possible bias "
        "of up to half a step",
    )


@dataclass(frozen=True)
class AffineResponse:
    """Indication ``r = gain * q + offset`` with a calibrated range.

    Attributes:
        gain: Sensitivity.
        offset: Indication at ``q = 0``.
        valid_range: Calibrated interval of ``q``, or ``None``.

    References:
        [EQ-MEAS-INST-003], [REF-JCGM-200-2012, entry 4.12].

    """

    gain: float
    offset: float = 0.0
    valid_range: tuple[float, float] | None = None

    @_equation("EQ-MEAS-INST-003")
    def forward(self, q: Any) -> Any:
        """Return the indication for the quantity ``q``.

        Args:
            q: Quantity value (a dual number is accepted).

        Returns:
            ``gain * q + offset``.

        References:
            [EQ-MEAS-INST-003].

        """
        return self.gain * q + self.offset

    @_equation("EQ-MEAS-INST-003")
    def inverse(self, r: float) -> float:
        """Return the quantity that gives the noiseless indication ``r``.

        Args:
            r: Indication.

        Returns:
            ``(r - offset) / gain``.

        Raises:
            ValueError: If the gain is zero.

        References:
            [EQ-MEAS-INST-003].

        """
        if self.gain == 0.0:
            raise ValueError("a zero gain has no inverse")
        return (require_finite_real(r, name="r") - self.offset) / self.gain

    @_equation("EQ-MEAS-INST-003")
    def extrapolated(self, q: float) -> bool:
        """Return whether ``q`` lies outside the calibrated range.

        Args:
            q: Quantity value.

        Returns:
            ``True`` outside ``valid_range``; ``False`` when no range is set.

        References:
            [EQ-MEAS-INST-003]. No mathematical equation is evaluated.

        """
        if self.valid_range is None:
            return False
        return not (self.valid_range[0] <= q <= self.valid_range[1])


@dataclass(frozen=True)
class PolynomialResponse:
    """Indication ``r = sum_j c_j q^j`` on a calibrated range.

    Attributes:
        coefficients: ``c_0, c_1, ...`` in ascending powers.
        valid_range: Calibrated interval of ``q``; required, because the
            inverse is searched there.

    References:
        [EQ-MEAS-INST-003].

    """

    coefficients: tuple[float, ...]
    valid_range: tuple[float, float]

    @_equation("EQ-MEAS-INST-003")
    def forward(self, q: Any) -> Any:
        """Return the indication for ``q`` by Horner's rule.

        Args:
            q: Quantity value (a dual number is accepted).

        Returns:
            The polynomial value.

        References:
            [EQ-MEAS-INST-003].

        """
        acc: Any = 0.0
        for c in reversed(self.coefficients):
            acc = acc * q + c
        return acc

    @_equation("EQ-MEAS-INST-003")
    def inverse(self, r: float, *, grid: int = 2000) -> float:
        """Return the unique ``q`` in the calibrated range with ``h(q) = r``.

        Sign changes of ``h(q) - r`` are located on a uniform grid and
        refined by bisection. A double root that touches ``r`` without
        crossing it is not detected.

        Args:
            r: Indication.
            grid: Number of grid intervals.

        Returns:
            The root.

        Raises:
            ValueError: If ``grid`` is not a positive integer, a coefficient
                is not finite, the response is constant (no coefficient
                beyond ``c_0`` is non-zero, including no coefficients),
                ``valid_range`` is not a finite interval with lower end
                below the upper, or no root or more than one root lies in
                the range.

        References:
            [EQ-MEAS-INST-003].

        """
        target = require_finite_real(r, name="r")
        if isinstance(grid, bool) or not isinstance(grid, numbers.Integral) or grid < 1:
            raise ValueError("grid must be a positive integer")
        for c in self.coefficients:
            require_finite_real(c, name="coefficients")
        if all(c == 0.0 for c in self.coefficients[1:]):
            raise ValueError("a constant response has no inverse")
        a = require_finite_real(self.valid_range[0], name="valid_range")
        b = require_finite_real(self.valid_range[1], name="valid_range")
        if not a < b:
            raise ValueError("valid_range must have its lower end below its upper end")

        def g(q: float) -> float:
            """Return ``h(q) - r``.

            References:
                [EQ-MEAS-INST-003].

            """
            return float(self.forward(q)) - target

        xs = [a + (b - a) * i / grid for i in range(grid + 1)]
        values = [g(x) for x in xs]
        brackets = []
        for i in range(grid):
            if values[i] == 0.0:
                brackets.append((xs[i], xs[i]))
            elif values[i] * values[i + 1] < 0.0:
                brackets.append((xs[i], xs[i + 1]))
        if values[-1] == 0.0:
            brackets.append((xs[-1], xs[-1]))
        if not brackets:
            raise ValueError("no inverse in the calibrated range")
        if len(brackets) > 1:
            raise ValueError(
                f"ambiguous inverse: {len(brackets)} roots in the calibrated range"
            )
        lo, hi = brackets[0]
        g_lo = g(lo)
        for _ in range(200):
            if hi - lo <= 4e-16 * max(1.0, abs(lo)):
                break
            mid = 0.5 * (lo + hi)
            g_mid = g(mid)
            if g_mid == 0.0:
                return mid
            if (g_mid < 0.0) == (g_lo < 0.0):
                lo, g_lo = mid, g_mid
            else:
                hi = mid
        return 0.5 * (lo + hi)


@_equation("EQ-MEAS-INST-003")
@_source(
    "REF-JCGM-200-2012",
    where="entry 4.17",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (www.bipm.org).",
)
@_scientific_method(
    "uncertis.dead_band", operation="measurement.signal.dead_band_response"
)
def dead_band(value: float, half_width: float) -> float:
    """Apply a symmetric dead band to an input change.

    Args:
        value: Input relative to the band centre.
        half_width: Half-width of the band, non-negative.

    Returns:
        ``0`` inside the band, ``value - half_width`` above it and
        ``value + half_width`` below it.

    References:
        [EQ-MEAS-INST-003], [REF-JCGM-200-2012, entry 4.17].

    """
    x = require_finite_real(value, name="value")
    w = require_finite_real(half_width, name="half_width")
    if w < 0.0:
        raise ValueError("half_width must be non-negative")
    if x > w:
        return x - w
    if x < -w:
        return x + w
    return 0.0


@dataclass(frozen=True)
class Backlash:
    """Backlash (play) with an explicit initial memory.

    The output follows the input only when the input leaves a band of
    width ``width`` around the output:
    ``y_k = max(x_k - width / 2, min(x_k + width / 2, y_(k-1)))``.

    Attributes:
        width: Total play, non-negative.
        initial_output: Output before the first input; required because the
            response depends on it.

    References:
        [EQ-MEAS-INST-003].

    """

    width: float
    initial_output: float

    @_equation("EQ-MEAS-INST-003")
    def run(self, inputs: Sequence[float]) -> tuple[float, ...]:
        """Return the outputs for an input path.

        Args:
            inputs: Input sequence.

        Returns:
            One output per input; the same final input reached along
            different paths can give different outputs.

        Raises:
            ValueError: If ``width`` is negative or not finite, or the
                initial output or an input is not finite.

        References:
            [EQ-MEAS-INST-003].

        """
        width = require_finite_real(self.width, name="width")
        if width < 0.0:
            raise ValueError("width must be non-negative")
        half = 0.5 * width
        y = require_finite_real(self.initial_output, name="initial_output")
        out = []
        for value in inputs:
            x = require_finite_real(value, name="inputs")
            y = max(x - half, min(x + half, y))
            out.append(y)
        return tuple(out)


Matrix3 = tuple[tuple[float, float, float], ...]


@_equation("EQ-MEAS-INST-003")
@_scientific_method(
    "uncertis.rotation_matrix", operation="measurement.signal.rotation_about_axis"
)
def rotation_matrix(axis: Sequence[float], angle: float) -> Matrix3:
    """Return the exact right-handed rotation about ``axis`` by ``angle``.

    The axis is divided by its largest component magnitude before it is
    normalized, so every finite non-zero axis (magnitudes from the smallest
    subnormal to the largest float) gives the rotation about its direction.

    Args:
        axis: Rotation axis (normalized here).
        angle: Angle in radians; positive is counter-clockwise looking
            down the axis towards the origin.

    Returns:
        The orthogonal matrix of Rodrigues' formula, determinant one.

    Raises:
        ValueError: If the axis does not have three components, has a
            non-finite component or is zero, or the angle is not finite.

    References:
        [EQ-MEAS-INST-003].

    """
    if len(axis) != 3:
        raise ValueError("axis must have three components")
    comps = tuple(require_finite_real(a, name="axis") for a in axis)
    theta = require_finite_real(angle, name="angle")
    peak = max(abs(a) for a in comps)
    if peak == 0.0:
        raise ValueError("axis must be non-zero")
    scaled = tuple(a / peak for a in comps)
    norm = math.sqrt(math.fsum(a * a for a in scaled))
    x, y, z = (a / norm for a in scaled)
    c, s = math.cos(theta), math.sin(theta)
    t = 1.0 - c
    return (
        (c + x * x * t, x * y * t - z * s, x * z * t + y * s),
        (y * x * t + z * s, c + y * y * t, y * z * t - x * s),
        (z * x * t - y * s, z * y * t + x * s, c + z * z * t),
    )


@_equation("EQ-MEAS-INST-003")
@_scientific_method(
    "uncertis.small_angle_rotation",
    operation="measurement.rotation.linearized_rotation",
)
def small_angle_rotation(angles: Sequence[float]) -> Matrix3:
    """Return the small-angle approximation ``I + [theta]_x`` of a rotation.

    It is not orthogonal: it stretches vectors by up to
    ``sqrt(1 + |theta|^2)``. Use it only where that error is negligible.

    Args:
        angles: Rotation vector ``(theta_x, theta_y, theta_z)`` in radians.

    Returns:
        The first-order matrix.

    References:
        [EQ-MEAS-INST-003].

    """
    if len(angles) != 3:
        raise ValueError("angles must have three components")
    a, b, c = (float(v) for v in angles)
    return ((1.0, -c, b), (c, 1.0, -a), (-b, a, 1.0))


@dataclass(frozen=True)
class FirstOrderSensor:
    """First-order lag sensor with exact zero-order-hold discretization.

    State update ``s_(k+1) = a s_k + (1 - a) q_k`` with ``a = exp(-dt / tau)``;
    output ``r_k = s_k``.

    Attributes:
        tau: Time constant, positive.
        dt: Sampling interval, positive.
        initial_state: State at the start and after each reset.

    References:
        [EQ-MEAS-INST-004].

    """

    tau: float
    dt: float
    initial_state: float = 0.0

    @property
    @_equation("EQ-MEAS-INST-004")
    def pole(self) -> float:
        """Return the discrete pole ``a = exp(-dt / tau)``.

        References:
            [EQ-MEAS-INST-004].

        """
        if not (self.tau > 0.0 and self.dt > 0.0):
            raise ValueError("tau and dt must be positive")
        return math.exp(-self.dt / self.tau)

    @property
    @_equation("EQ-MEAS-INST-004")
    @_equation("EQ-MEAS-SIG-004")
    def hold_gain(self) -> float:
        """Return the input gain ``1 - a`` as ``-expm1(-dt / tau)``.

        The ``expm1`` form keeps full precision when ``dt << tau``, where
        ``1 - a`` cancels.

        References:
            [EQ-MEAS-INST-004], [EQ-MEAS-SIG-004].

        """
        if not (self.tau > 0.0 and self.dt > 0.0):
            raise ValueError("tau and dt must be positive")
        return -math.expm1(-self.dt / self.tau)

    @_equation("EQ-MEAS-INST-004")
    def run(
        self, inputs: Sequence[float], *, resets: Sequence[int] = ()
    ) -> tuple[float, ...]:
        """Return the outputs for held inputs, with optional resets.

        Args:
            inputs: Input held over each interval.
            resets: Sample indices at which the state returns to
                ``initial_state`` before the output is read.

        Returns:
            One output per input.

        Raises:
            ValueError: If a number is missing or infinite.

        References:
            [EQ-MEAS-INST-004].

        """
        finite_entries(inputs, "inputs")
        for step in resets:
            integer_at_least(step, "resets", 0)
        a = self.pole
        b = self.hold_gain
        reset_set = set(resets)
        s = self.initial_state
        out = []
        for k, q in enumerate(inputs):
            if k in reset_set:
                s = self.initial_state
            out.append(s)
            s = a * s + b * q
        return tuple(out)


@dataclass(frozen=True)
class ExposureOperator:
    """Weighted window average of a finely sampled signal, with its adjoint.

    Output ``i`` is ``sum_j w_j x_(delay + i * stride + j)``; the weights
    sum to one (an exposure average for equal weights, a sensor footprint
    otherwise).

    Attributes:
        n_input: Length of the fine signal.
        weights: Window weights, non-negative, summing to one.
        stride: Distance between window starts.
        delay: Start of the first window.

    References:
        [EQ-MEAS-INST-005].

    """

    n_input: int
    weights: tuple[float, ...]
    stride: int
    delay: int = 0
    n_output: int = field(init=False)

    @_equation("EQ-MEAS-INST-005")
    def __post_init__(self) -> None:
        """Validate the sizes and weights and compute the number of outputs.

        Raises:
            ValueError: If ``n_input``, ``stride`` or ``delay`` is not an
                integer, a weight is not finite, the weights are empty,
                negative or do not sum to one, or the window does not fit.

        References:
            [EQ-MEAS-INST-005]. No mathematical equation is evaluated.

        """
        for name in ("n_input", "stride", "delay"):
            _require_integer(getattr(self, name), name)
        for w in self.weights:
            require_finite_real(w, name="weights")
        if not self.weights or any(w < 0.0 for w in self.weights):
            raise ValueError("weights must be non-empty and non-negative")
        if abs(math.fsum(self.weights) - 1.0) > 1e-12:
            raise ValueError("weights must sum to one")
        if self.stride < 1 or self.delay < 0:
            raise ValueError("stride must be positive and delay non-negative")
        span = self.n_input - self.delay - len(self.weights)
        if span < 0:
            raise ValueError("the window does not fit in the input")
        object.__setattr__(self, "n_output", span // self.stride + 1)

    @_equation("EQ-MEAS-INST-005")
    def apply(self, x: Sequence[float]) -> tuple[float, ...]:
        """Return the window averages of ``x``.

        Args:
            x: Fine signal of length ``n_input``.

        Returns:
            ``n_output`` averages.

        Raises:
            ValueError: If a number is missing or infinite.

        References:
            [EQ-MEAS-INST-005].

        """
        finite_entries(x, "x")
        if len(x) != self.n_input:
            raise ValueError("x has the wrong length")
        out = []
        for i in range(self.n_output):
            start = self.delay + i * self.stride
            out.append(math.fsum(w * x[start + j] for j, w in enumerate(self.weights)))
        return tuple(out)

    @_equation("EQ-MEAS-INST-005")
    def adjoint(self, y: Sequence[float]) -> tuple[float, ...]:
        """Return the adjoint applied to ``y``, without forming a matrix.

        Args:
            y: Output-space vector of length ``n_output``.

        Returns:
            Fine-space vector with ``<A x, y> = <x, A^T y>``.

        References:
            [EQ-MEAS-INST-005].

        """
        if len(y) != self.n_output:
            raise ValueError("y has the wrong length")
        out = [0.0] * self.n_input
        for i, yi in enumerate(y):
            start = self.delay + i * self.stride
            for j, w in enumerate(self.weights):
                out[start + j] += w * yi
        return tuple(out)


@_equation("EQ-MEAS-INST-006")
@_scientific_method(
    "uncertis.affine_observation_covariance",
    operation="measurement.signal.observation_covariance",
)
def affine_observation_covariance(
    gains: Sequence[float],
    input_covariance: Sequence[Sequence[float]],
    shared_offset_variance: float,
    noise_variances: Sequence[float],
) -> tuple[tuple[float, ...], ...]:
    """Return the covariance of affine sensors that share one offset.

    Args:
        gains: Gain of each sensor.
        input_covariance: Covariance of the measured quantities.
        shared_offset_variance: Variance of the offset common to all
            sensors.
        noise_variances: Independent noise variance of each sensor.

    Returns:
        ``G Sigma_q G + var_b 1 1^T + diag(var_e)``.

    Raises:
        ValueError: If a gain, an entry of ``input_covariance`` or a
            variance is not finite, the shapes disagree, a variance is
            negative, or ``input_covariance`` is not symmetric (entries
            that differ by more than ``1e-12`` of the largest entry).

    References:
        [EQ-MEAS-INST-006].

    """
    n = len(gains)
    if len(input_covariance) != n or any(len(row) != n for row in input_covariance):
        raise ValueError("input_covariance must be n x n")
    if len(noise_variances) != n:
        raise ValueError("noise_variances must have one entry per sensor")
    g = tuple(require_finite_real(v, name="gains") for v in gains)
    cov = tuple(
        tuple(require_finite_real(v, name="input_covariance") for v in row)
        for row in input_covariance
    )
    vb = require_finite_real(shared_offset_variance, name="shared_offset_variance")
    ve = tuple(require_finite_real(v, name="noise_variances") for v in noise_variances)
    if vb < 0.0 or any(v < 0.0 for v in ve):
        raise ValueError("variances must be non-negative")
    largest = max((abs(v) for row in cov for v in row), default=0.0)
    if any(
        abs(cov[i][j] - cov[j][i]) > 1e-12 * largest for i in range(n) for j in range(i)
    ):
        raise ValueError("input_covariance must be symmetric")
    return tuple(
        tuple(
            g[i] * cov[i][j] * g[j] + vb + (ve[i] if i == j else 0.0) for j in range(n)
        )
        for i in range(n)
    )


@dataclass(frozen=True)
class LatentFit:
    """Maximum-likelihood estimate of the latent quantity from codes.

    Attributes:
        estimate: The estimate.
        standard_error: ``1 / sqrt(n I(q))`` from the Fisher information of
            the quantized chain at the estimate.
        log_likelihood: Log-likelihood at the estimate.
        n: Number of codes.

    References:
        [EQ-MEAS-INST-006]. No mathematical equation is evaluated.

    """

    estimate: float
    standard_error: float
    log_likelihood: float
    n: int


@dataclass(frozen=True)
class GaussianQuantizedChain:
    """Observation chain ``code = Q(gain * q + offset + e)``, ``e ~ N(0, sigma^2)``.

    The order of the stages is fixed: response, analog noise, clipping and
    quantization. The likelihood marginalizes the analog noise exactly over
    each bin.

    Attributes:
        response: Affine instrument response.
        noise_sd: Standard deviation of the analog noise, positive.
        quantizer: Quantizer of the noisy indication.

    References:
        [EQ-MEAS-INST-006], [EQ-MEAS-INST-001].

    """

    response: AffineResponse
    noise_sd: float
    quantizer: Quantizer

    @property
    @_equation("EQ-MEAS-INST-006")
    def capabilities(self) -> dict[str, bool]:
        """Return what the chain supports.

        Returns:
            ``exact_likelihood`` (bin probabilities, no approximation),
            ``invertible`` (a code does not determine the indication) and
            ``differentiable`` (the code is a step function of ``q``).

        References:
            [EQ-MEAS-INST-006]. No mathematical equation is evaluated.

        """
        return {"exact_likelihood": True, "invertible": False, "differentiable": False}

    @_equation("EQ-MEAS-INST-006")
    def predict_latent(self, q: float) -> float:
        """Return the noiseless analog indication for ``q``.

        Args:
            q: Quantity value.

        Returns:
            ``gain * q + offset``, before noise and quantization.

        References:
            [EQ-MEAS-INST-006]. No mathematical equation is evaluated.

        """
        return float(self.response.forward(q))

    @_equation("EQ-MEAS-INST-006")
    def simulate(
        self, q: float, n: int, rng: random.Random
    ) -> tuple[QuantizedReading, ...]:
        """Return ``n`` simulated readings of the quantity ``q``.

        Args:
            q: Quantity value.
            n: Number of readings.
            rng: Seeded generator; the caller owns the seed.

        Returns:
            Readings with raw codes and saturation status.

        Raises:
            ValueError: If ``noise_sd`` is negative or not finite, or ``n``
                is not a non-negative integer.

        References:
            [EQ-MEAS-INST-006]. No mathematical equation is evaluated.

        """
        sd = require_finite_real(self.noise_sd, name="noise_sd")
        if sd < 0.0:
            raise ValueError("noise_sd must be non-negative")
        if isinstance(n, bool) or not isinstance(n, numbers.Integral) or n < 0:
            raise ValueError("n must be a non-negative integer")
        r = self.predict_latent(q)
        return tuple(self.quantizer.quantize(r + rng.gauss(0.0, sd)) for _ in range(n))

    @_equation("EQ-MEAS-INST-001")
    def code_probabilities(self, q: float) -> dict[int, float]:
        """Return the code probabilities for the quantity ``q``.

        Args:
            q: Quantity value.

        Returns:
            ``P(code = k | q)``.

        References:
            [EQ-MEAS-INST-001].

        """
        return self.quantizer.code_probabilities(self.predict_latent(q), self.noise_sd)

    @_equation("EQ-MEAS-INST-001")
    def log_likelihood(self, codes: Sequence[int], q: float) -> float:
        """Return the exact log-likelihood of ``codes`` at ``q``.

        Args:
            codes: Observed codes.
            q: Quantity value.

        Returns:
            The log-likelihood.

        References:
            [EQ-MEAS-INST-001].

        """
        return self.quantizer.log_likelihood(
            codes, self.predict_latent(q), self.noise_sd
        )

    @_equation("EQ-MEAS-INST-006")
    def fit_latent(
        self, codes: Sequence[int], bounds: tuple[float, float]
    ) -> LatentFit:
        """Return the maximum-likelihood ``q`` within ``bounds``.

        The bin probability of a Gaussian is log-concave in its mean, so the
        log-likelihood has a single maximum; golden-section search finds it.

        Args:
            codes: Observed codes.
            bounds: Search interval ``(lower, upper)`` for ``q``.

        Returns:
            The estimate and its Fisher standard error.

        Raises:
            ValueError: If the gain is zero, ``codes`` is empty, or
                ``bounds`` is not a pair of finite numbers with
                ``lower <= upper``.

        References:
            [EQ-MEAS-INST-006].

        """
        if self.response.gain == 0.0:
            raise ValueError("a zero gain carries no information about q")
        if not codes:
            raise ValueError("codes must not be empty")
        if len(bounds) != 2:
            raise ValueError("bounds must be a pair (lower, upper)")
        lo = require_finite_real(bounds[0], name="bounds")
        hi = require_finite_real(bounds[1], name="bounds")
        if lo > hi:
            raise ValueError("bounds must satisfy lower <= upper")
        ratio = (math.sqrt(5.0) - 1.0) / 2.0

        def f(q: float) -> float:
            """Return the negative log-likelihood.

            References:
                [EQ-MEAS-INST-006].

            """
            return -self.log_likelihood(codes, q)

        c = hi - ratio * (hi - lo)
        d = lo + ratio * (hi - lo)
        fc, fd = f(c), f(d)
        for _ in range(200):
            if hi - lo <= 1e-12 * max(1.0, abs(c)):
                break
            if fc < fd:
                hi, d, fd = d, c, fc
                c = hi - ratio * (hi - lo)
                fc = f(c)
            else:
                lo, c, fc = c, d, fd
                d = lo + ratio * (hi - lo)
                fd = f(d)
        q = 0.5 * (lo + hi)
        info = self.quantizer.fisher_information(self.predict_latent(q), self.noise_sd)
        info *= self.response.gain**2
        se = 1.0 / math.sqrt(len(codes) * info) if info > 0.0 else math.inf
        return LatentFit(q, se, -f(q), len(codes))
