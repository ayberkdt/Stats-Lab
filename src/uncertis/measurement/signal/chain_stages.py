"""Extension stages for the measurement chain.

The stages plug into the :class:`~uncertis.measurement.MeasurementChain`
protocol of :mod:`uncertis.measurement.signal.instrument_chain` (``apply``,
``apply_latent``, ``derivative``) and add the effects that module leaves out:

- :class:`HeteroscedasticNoiseStage`: standard deviation ``a + b |x|`` or a
  user function of the noise-free value, with the exact Gaussian
  log-likelihood [EQ-MEAS-NOISE-007];
- :class:`OutlierMixtureNoiseStage`: contaminated normal
  ``(1 - p) N(0, s^2) + p N(0, (k s)^2)`` with closed-form moments, exact
  log-likelihood and simulation [EQ-MEAS-NOISE-008];
- :class:`CrossChannelNoiseStage`: correlated noise across the channels of a
  vector reading from a declared covariance, sampled and evaluated with its
  Cholesky factor [EQ-MEAS-NOISE-009];
- :class:`TemperatureResponseStage`: gain and offset that depend linearly on
  a declared temperature input, with the linearization in the quantity and
  in the temperature [EQ-MEAS-INST-007];
- :class:`HysteresisStage`: the play (backlash) operator of width ``h`` from
  a declared initial memory, deterministic and path dependent
  [EQ-MEAS-INST-008].

:class:`ExtendedMeasurementChain` subclasses the chain without changing it.
It reports the likelihood capabilities of the new stages and refuses a
likelihood that has no closed form instead of approximating it: noise that
enters before a hysteresis, and noise after a hysteresis unless the caller
states that the input path is the actual one (``path_known=True``)
[EQ-MEAS-INST-009].

Layout of vector readings: a record of ``n`` samples of ``c`` channels is the
flat list ``[s0c0, s0c1, ..., s1c0, ...]`` (sample-major); the response
stages act value by value.

These are analytical instrument surrogates, not instrument drivers.

Common pitfalls:
    - The standard deviation of a heteroscedastic stage is evaluated at the
      stage input. It is the noise-free value only when no noise stage comes
      before it; the exact likelihood needs that.
    - A mixture is not a normal: the standard deviation of a contaminated
      normal exceeds ``s`` and its excess kurtosis is positive, so a
      Gaussian fit to its draws understates the tails.
    - The likelihood of a hysteretic sensor is conditional on the input path
      and the declared initial memory. ``path_known=True`` asserts both.

References:
    [REF-JCGM-100-2008], [REF-JCGM-GUM-6-2020], [REF-JCGM-200-2012],
    [REF-HUBER-1964].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import positive_real
from uncertis.measurement.signal.instrument_chain import (
    ChainStage,
    MeasurementChain,
    NoiseStage,
)
from uncertis.measurement.signal.instruments import Backlash
from uncertis.measurement.signal.noise_models import WhiteNoise
from uncertis.numerics.linalg import cholesky, solve_lower

__all__ = [
    "CrossChannelNoiseStage",
    "ExtendedMeasurementChain",
    "HeteroscedasticNoiseStage",
    "HysteresisStage",
    "LikelihoodStatus",
    "OutlierMixtureNoiseStage",
    "TemperatureLinearization",
    "TemperatureResponseStage",
    "as_extended",
    "exact_log_likelihood",
]

_HALF_LOG_TWO_PI = 0.5 * math.log(2.0 * math.pi)


@_equation("EQ-MEAS-NOISE-006")
def _finite_seq(values: Sequence[float], name: str) -> list[float]:
    """Return ``values`` as a list of finite floats.

    Args:
        values: Numbers.
        name: Name used in error messages.

    Returns:
        The values as floats.

    Raises:
        ValueError: If a value is not finite.

    References:
        [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

    """
    return [require_finite_real(v, name=name) for v in values]


@_equation("EQ-MEAS-NOISE-007")
def _log_normal_pdf(x: float, sd: float) -> float:
    """Return ``log N(x; 0, sd^2)``.

    Args:
        x: Value.
        sd: Standard deviation, positive.

    Returns:
        ``-log(sd) - log(2 pi) / 2 - x^2 / (2 sd^2)``.

    References:
        [EQ-MEAS-NOISE-007].

    """
    z = x / sd
    return -math.log(sd) - _HALF_LOG_TWO_PI - 0.5 * z * z


# ----------------------------------------------------- heteroscedastic noise


class HeteroscedasticNoiseStage(ChainStage):
    """Additive Gaussian noise with a value-dependent standard deviation.

    ``e_k ~ N(0, s(x_k)^2)`` with ``s(x) = a + b |x|`` or a user function of
    the stage input ``x_k`` (the noise-free value when no noise comes
    first). The samples are independent.

    References:
        [EQ-MEAS-NOISE-007].

    """

    name = "heteroscedastic_noise"

    @_equation("EQ-MEAS-NOISE-007")
    def __init__(
        self,
        offset_sd: float = 0.0,
        slope_sd: float = 0.0,
        *,
        function: Callable[[float], float] | None = None,
    ) -> None:
        """Store the standard-deviation law.

        Args:
            offset_sd: ``a >= 0``, the standard deviation at ``x = 0``.
            slope_sd: ``b >= 0``, the growth per unit of ``|x|``.
            function: Optional ``s(x)`` replacing ``a + b |x|``; it must be
                finite and positive wherever it is evaluated.

        Raises:
            ValueError: If ``a`` or ``b`` is negative or not finite, or both
                vanish without a function.

        References:
            [EQ-MEAS-NOISE-007]. No mathematical equation is evaluated.

        """
        a = require_finite_real(offset_sd, name="offset_sd")
        b = require_finite_real(slope_sd, name="slope_sd")
        if a < 0.0 or b < 0.0:
            raise ValueError("offset_sd and slope_sd must not be negative")
        if function is None and a == 0.0 and b == 0.0:
            raise ValueError("a + b |x| needs a positive offset_sd or slope_sd")
        self.offset_sd = a
        self.slope_sd = b
        self.function = function

    @_equation("EQ-MEAS-NOISE-007")
    def sd(self, x: float) -> float:
        """Return the noise standard deviation at the value ``x``.

        Args:
            x: Noise-free value.

        Returns:
            ``a + b |x|`` or ``function(x)``.

        Raises:
            ValueError: If the result is not finite and positive.

        References:
            [EQ-MEAS-NOISE-007].

        """
        if self.function is None:
            s = self.offset_sd + self.slope_sd * abs(x)
        else:
            s = float(self.function(x))
        if not math.isfinite(s) or s <= 0.0:
            raise ValueError(f"the noise standard deviation at {x:g} is not positive")
        return s

    @_equation("EQ-MEAS-NOISE-007")
    def apply(self, values: list[float], dt: float, rng: random.Random) -> list[float]:
        """Return ``x_k + N(0, s(x_k)^2)``.

        Args:
            values: Stage input.
            dt: Sampling interval (unused).
            rng: Generator private to this stage.

        Returns:
            The noisy values.

        References:
            [EQ-MEAS-NOISE-007].

        """
        positive_real(dt, "dt")
        return [v + rng.gauss(0.0, self.sd(v)) for v in values]

    @_equation("EQ-MEAS-NOISE-007")
    def log_likelihood(self, observed: Sequence[float], mean: Sequence[float]) -> float:
        """Return the exact log-likelihood of ``observed`` around ``mean``.

        Args:
            observed: Recorded values.
            mean: Noise-free values, same length; the standard deviation is
                evaluated at them.

        Returns:
            ``sum_k [-log s_k - log(sqrt(2 pi)) - (y_k - m_k)^2 / (2 s_k^2)]``.

        Raises:
            ValueError: If the lengths differ.

        References:
            [EQ-MEAS-NOISE-007].

        """
        if len(observed) != len(mean):
            raise ValueError("observed and mean must have the same length")
        return math.fsum(
            _log_normal_pdf(y - m, self.sd(m))
            for y, m in zip(observed, mean, strict=True)
        )


# ----------------------------------------------------------- outlier mixture


class OutlierMixtureNoiseStage(ChainStage):
    """Contaminated-normal noise ``(1 - p) N(0, s^2) + p N(0, (k s)^2)``.

    References:
        [EQ-MEAS-NOISE-008], [REF-HUBER-1964].

    """

    name = "outlier_mixture_noise"

    @_equation("EQ-MEAS-NOISE-008")
    def __init__(self, sigma: float, fraction: float, scale_ratio: float) -> None:
        """Store the mixture.

        Args:
            sigma: Standard deviation ``s`` of the nominal component,
                positive.
            fraction: Outlier probability ``p`` in ``[0, 1]``.
            scale_ratio: ``k >= 1``, the ratio of the outlier standard
                deviation to ``s``.

        Raises:
            ValueError: If an argument is out of range.

        References:
            [EQ-MEAS-NOISE-008]. No mathematical equation is evaluated.

        """
        s = require_finite_real(sigma, name="sigma")
        p = require_finite_real(fraction, name="fraction")
        k = require_finite_real(scale_ratio, name="scale_ratio")
        if s <= 0.0:
            raise ValueError("sigma must be positive")
        if not 0.0 <= p <= 1.0:
            raise ValueError("fraction must lie in [0, 1]")
        if k < 1.0:
            raise ValueError("scale_ratio must be at least 1")
        self.sigma = s
        self.fraction = p
        self.scale_ratio = k

    @property
    @_equation("EQ-MEAS-NOISE-008")
    def variance(self) -> float:
        """Return ``s^2 (1 - p + p k^2)``.

        Returns:
            The variance of one noise draw.

        References:
            [EQ-MEAS-NOISE-008].

        """
        p, k = self.fraction, self.scale_ratio
        return self.sigma**2 * (1.0 - p + p * k * k)

    @property
    @_equation("EQ-MEAS-NOISE-008")
    def fourth_moment(self) -> float:
        """Return ``3 s^4 (1 - p + p k^4)``.

        Returns:
            ``E[e^4]`` of one noise draw.

        References:
            [EQ-MEAS-NOISE-008].

        """
        p, k = self.fraction, self.scale_ratio
        return 3.0 * self.sigma**4 * (1.0 - p + p * k**4)

    @property
    @_equation("EQ-MEAS-NOISE-008")
    def excess_kurtosis(self) -> float:
        """Return ``E[e^4] / Var^2 - 3``.

        Returns:
            The excess kurtosis; zero for ``p = 0``, ``p = 1`` or ``k = 1``.

        References:
            [EQ-MEAS-NOISE-008].

        """
        return self.fourth_moment / self.variance**2 - 3.0

    @_equation("EQ-MEAS-NOISE-008")
    def log_pdf(self, e: float) -> float:
        """Return the log of the mixture density at ``e``.

        Args:
            e: Noise value.

        Returns:
            ``log[(1 - p) N(e; 0, s^2) + p N(e; 0, (k s)^2)]`` by a stable
            log-sum-exp.

        References:
            [EQ-MEAS-NOISE-008].

        """
        p = self.fraction
        terms: list[float] = []
        if p < 1.0:
            terms.append(math.log1p(-p) + _log_normal_pdf(e, self.sigma))
        if p > 0.0:
            terms.append(
                math.log(p) + _log_normal_pdf(e, self.scale_ratio * self.sigma)
            )
        top = max(terms)
        return top + math.log(math.fsum(math.exp(t - top) for t in terms))

    @_equation("EQ-MEAS-NOISE-008")
    def pdf(self, e: float) -> float:
        """Return the mixture density at ``e``.

        Args:
            e: Noise value.

        Returns:
            ``exp(log_pdf(e))``.

        References:
            [EQ-MEAS-NOISE-008].

        """
        return math.exp(self.log_pdf(e))

    @_equation("EQ-MEAS-NOISE-008")
    def outlier_probability(self, e: float) -> float:
        """Return the posterior probability that ``e`` came from the wide part.

        Args:
            e: Residual.

        Returns:
            ``p N(e; 0, (k s)^2) / pdf(e)``.

        References:
            [EQ-MEAS-NOISE-008].

        """
        p = self.fraction
        if p == 0.0:
            return 0.0
        wide = math.log(p) + _log_normal_pdf(e, self.scale_ratio * self.sigma)
        return math.exp(wide - self.log_pdf(e))

    @_equation("EQ-MEAS-NOISE-008")
    def apply(self, values: list[float], dt: float, rng: random.Random) -> list[float]:
        """Return ``x_k + e_k`` with independent mixture draws.

        Args:
            values: Stage input.
            dt: Sampling interval (unused).
            rng: Generator private to this stage.

        Returns:
            The contaminated values: each draw is an outlier with
            probability ``p``.

        References:
            [EQ-MEAS-NOISE-008].

        """
        positive_real(dt, "dt")
        out = []
        for v in values:
            wide = rng.random() < self.fraction
            sd = self.scale_ratio * self.sigma if wide else self.sigma
            out.append(v + rng.gauss(0.0, sd))
        return out

    @_equation("EQ-MEAS-NOISE-008")
    def log_likelihood(self, observed: Sequence[float], mean: Sequence[float]) -> float:
        """Return the exact log-likelihood of ``observed`` around ``mean``.

        Args:
            observed: Recorded values.
            mean: Noise-free values, same length.

        Returns:
            ``sum_k log pdf(y_k - m_k)``.

        Raises:
            ValueError: If the lengths differ.

        References:
            [EQ-MEAS-NOISE-008].

        """
        if len(observed) != len(mean):
            raise ValueError("observed and mean must have the same length")
        return math.fsum(
            self.log_pdf(y - m) for y, m in zip(observed, mean, strict=True)
        )


# ------------------------------------------------------ cross-channel noise


class CrossChannelNoiseStage(ChainStage):
    """Noise correlated across the channels of a vector reading.

    Each sample is one vector of ``c`` channels with noise ``N(0, Sigma)``
    from a declared covariance; different samples are independent. The
    record is sample-major (see the module text).

    References:
        [EQ-MEAS-NOISE-009].

    """

    name = "cross_channel_noise"

    @_equation("EQ-MEAS-NOISE-009")
    def __init__(self, covariance: Sequence[Sequence[float]]) -> None:
        """Factor the covariance.

        Args:
            covariance: Symmetric positive-definite ``c x c`` matrix.

        Raises:
            ValueError: If the matrix is not square, not symmetric to
                ``1e-12`` of its largest entry, or not positive definite.

        References:
            [EQ-MEAS-NOISE-009].

        """
        rows = tuple(tuple(_finite_seq(r, "covariance")) for r in covariance)
        c = len(rows)
        if c == 0 or any(len(r) != c for r in rows):
            raise ValueError("covariance must be a non-empty square matrix")
        scale = max(abs(x) for r in rows for x in r)
        for i in range(c):
            for j in range(i):
                if abs(rows[i][j] - rows[j][i]) > 1e-12 * scale:
                    raise ValueError("covariance must be symmetric")
        self.covariance = rows
        self.channels = c
        self.lower = cholesky(rows)

    @property
    @_equation("EQ-MEAS-NOISE-009")
    def log_det(self) -> float:
        """Return ``log det Sigma = 2 sum log L_ii``.

        Returns:
            The log-determinant of the declared covariance.

        References:
            [EQ-MEAS-NOISE-009].

        """
        return 2.0 * math.fsum(math.log(self.lower[i][i]) for i in range(self.channels))

    @_equation("EQ-MEAS-NOISE-009")
    def _samples(self, n_values: int) -> int:
        """Return the number of vector samples in a flat record.

        Args:
            n_values: Length of the flat record.

        Returns:
            ``n_values / c``.

        Raises:
            ValueError: If the length is not a multiple of the channels.

        References:
            [EQ-MEAS-NOISE-009]. No mathematical equation is evaluated.

        """
        if n_values % self.channels != 0:
            raise ValueError("the record length must be a multiple of the channels")
        return n_values // self.channels

    @_equation("EQ-MEAS-NOISE-009")
    def apply(self, values: list[float], dt: float, rng: random.Random) -> list[float]:
        """Return ``x + L z`` per sample with ``z ~ N(0, I)``.

        Args:
            values: Flat sample-major record.
            dt: Sampling interval (unused).
            rng: Generator private to this stage.

        Returns:
            The noisy record.

        References:
            [EQ-MEAS-NOISE-009].

        """
        positive_real(dt, "dt")
        c = self.channels
        out: list[float] = []
        for s in range(self._samples(len(values))):
            z = [rng.gauss(0.0, 1.0) for _ in range(c)]
            for i in range(c):
                e = math.fsum(self.lower[i][j] * z[j] for j in range(i + 1))
                out.append(values[s * c + i] + e)
        return out

    @_equation("EQ-MEAS-NOISE-009")
    def log_likelihood(self, observed: Sequence[float], mean: Sequence[float]) -> float:
        """Return the exact multivariate normal log-likelihood.

        Args:
            observed: Flat sample-major record.
            mean: Noise-free record, same length.

        Returns:
            ``sum_s [-c/2 log(2 pi) - 1/2 log det Sigma
            - 1/2 r_s' Sigma^-1 r_s]`` with ``r_s = y_s - m_s``, evaluated
            as ``|L^-1 r_s|^2``.

        Raises:
            ValueError: If the lengths differ or are not a multiple of the
                channels.

        References:
            [EQ-MEAS-NOISE-009].

        """
        if len(observed) != len(mean):
            raise ValueError("observed and mean must have the same length")
        c = self.channels
        n = self._samples(len(observed))
        total = 0.0
        for s in range(n):
            r = tuple(observed[s * c + i] - mean[s * c + i] for i in range(c))
            w = solve_lower(self.lower, r)
            total += -c * _HALF_LOG_TWO_PI - 0.5 * math.fsum(x * x for x in w)
        return total - 0.5 * n * self.log_det


# ------------------------------------------------------------- temperature


@dataclass(frozen=True)
class TemperatureLinearization:
    """Derivatives of a temperature-dependent response.

    Attributes:
        d_quantity: ``dr/dq = g(T)`` per sample.
        d_temperature: ``dr/dT = g' q + b'`` per sample.
        warnings: Messages for temperatures outside the declared validity.

    References:
        [EQ-MEAS-INST-007]. No mathematical equation is evaluated.

    """

    d_quantity: tuple[float, ...]
    d_temperature: tuple[float, ...]
    warnings: tuple[str, ...]


class TemperatureResponseStage(ChainStage):
    """Response ``r = g(T) q + b(T)`` with linear temperature dependence.

    ``g(T) = g0 + g1 (T - T_ref)`` and ``b(T) = b0 + b1 (T - T_ref)``. The
    temperature is a declared input: one value for the record or one per
    sample.

    References:
        [EQ-MEAS-INST-007].

    """

    name = "temperature_response"

    @_equation("EQ-MEAS-INST-007")
    def __init__(
        self,
        gain: float,
        offset: float,
        gain_slope: float,
        offset_slope: float,
        reference_temperature: float,
        temperature: float | Sequence[float],
        valid_temperature: tuple[float, float] | None = None,
    ) -> None:
        """Store the response and the temperature input.

        Args:
            gain: ``g0``, the gain at the reference temperature.
            offset: ``b0``, the offset at the reference temperature.
            gain_slope: ``g1``, gain change per unit temperature.
            offset_slope: ``b1``, offset change per unit temperature.
            reference_temperature: ``T_ref``.
            temperature: Temperature at the sensor, a number or one per
                sample.
            valid_temperature: Optional ``(low, high)`` environmental
                validity; outside it a warning is given.

        Raises:
            ValueError: If a value is not finite or the validity interval is
                empty.

        References:
            [EQ-MEAS-INST-007]. No mathematical equation is evaluated.

        """
        self.gain = require_finite_real(gain, name="gain")
        self.offset = require_finite_real(offset, name="offset")
        self.gain_slope = require_finite_real(gain_slope, name="gain_slope")
        self.offset_slope = require_finite_real(offset_slope, name="offset_slope")
        self.reference_temperature = require_finite_real(
            reference_temperature, name="reference_temperature"
        )
        if isinstance(temperature, (int, float)):
            self.temperature: float | tuple[float, ...] = require_finite_real(
                temperature, name="temperature"
            )
        else:
            self.temperature = tuple(_finite_seq(temperature, "temperature"))
        if (
            valid_temperature is not None
            and not valid_temperature[0] < (valid_temperature[1])
        ):
            raise ValueError("valid_temperature must be an increasing pair")
        self.valid_temperature = valid_temperature

    @_equation("EQ-MEAS-INST-007")
    def gain_at(self, temperature: float) -> float:
        """Return ``g(T)``.

        Args:
            temperature: ``T``.

        Returns:
            ``g0 + g1 (T - T_ref)``.

        References:
            [EQ-MEAS-INST-007].

        """
        return self.gain + self.gain_slope * (temperature - self.reference_temperature)

    @_equation("EQ-MEAS-INST-007")
    def offset_at(self, temperature: float) -> float:
        """Return ``b(T)``.

        Args:
            temperature: ``T``.

        Returns:
            ``b0 + b1 (T - T_ref)``.

        References:
            [EQ-MEAS-INST-007].

        """
        return self.offset + self.offset_slope * (
            temperature - self.reference_temperature
        )

    @_equation("EQ-MEAS-INST-007")
    def _temperatures(self, n: int) -> list[float]:
        """Return the temperature of each of ``n`` samples.

        Args:
            n: Number of samples.

        Returns:
            The declared temperatures.

        Raises:
            ValueError: If a per-sample temperature has the wrong length.

        References:
            [EQ-MEAS-INST-007]. No mathematical equation is evaluated.

        """
        if isinstance(self.temperature, float):
            return [self.temperature] * n
        if len(self.temperature) != n:
            raise ValueError("temperature needs one value per sample")
        return list(self.temperature)

    @_equation("EQ-MEAS-INST-007")
    def apply(self, values: list[float], dt: float, rng: random.Random) -> list[float]:
        """Return ``g(T_k) q_k + b(T_k)``.

        Args:
            values: Quantity values.
            dt: Sampling interval (unused).
            rng: Generator (unused).

        Returns:
            The indications.

        References:
            [EQ-MEAS-INST-007].

        """
        del rng
        return self.apply_latent(values, dt)

    @_equation("EQ-MEAS-INST-007")
    def apply_latent(self, values: list[float], dt: float) -> list[float]:
        """Return ``g(T_k) q_k + b(T_k)``; the response is deterministic.

        Args:
            values: Quantity values.
            dt: Sampling interval (unused).

        Returns:
            The indications.

        References:
            [EQ-MEAS-INST-007].

        """
        positive_real(dt, "dt")
        temps = self._temperatures(len(values))
        return [
            self.gain_at(t) * v + self.offset_at(t)
            for v, t in zip(values, temps, strict=True)
        ]

    @_equation("EQ-MEAS-INST-007")
    def derivative(self, value: float) -> tuple[float, str | None]:
        """Return ``dr/dq`` at ``value`` for a record with one temperature.

        Args:
            value: Quantity value (unused: the response is linear in q).

        Returns:
            ``g(T)`` and a validity warning if any; ``nan`` with a warning
            when the temperature varies by sample, because the chain passes
            no sample index (use :meth:`linearize`).

        References:
            [EQ-MEAS-INST-007].

        """
        del value
        if not isinstance(self.temperature, float):
            return math.nan, "temperature varies by sample: use linearize()"
        warn = self._validity_warning(self.temperature)
        return self.gain_at(self.temperature), warn

    @_equation("EQ-MEAS-INST-007")
    def _validity_warning(self, temperature: float) -> str | None:
        """Return a warning if ``temperature`` is outside the validity range.

        Args:
            temperature: ``T``.

        Returns:
            The message, or ``None``.

        References:
            [EQ-MEAS-INST-007]. No mathematical equation is evaluated.

        """
        rng = self.valid_temperature
        if rng is not None and not rng[0] <= temperature <= rng[1]:
            return f"temperature {temperature:g} lies outside the validity range"
        return None

    @_equation("EQ-MEAS-INST-007")
    def linearize(self, q: Sequence[float]) -> TemperatureLinearization:
        """Return the derivatives in the quantity and in the temperature.

        Args:
            q: Quantity values.

        Returns:
            ``dr/dq = g(T_k)`` and ``dr/dT = g1 q_k + b1``, with a warning
            for each sample outside the declared temperature validity.

        References:
            [EQ-MEAS-INST-007].

        """
        values = _finite_seq(q, "q")
        temps = self._temperatures(len(values))
        notes = []
        for k, t in enumerate(temps):
            w = self._validity_warning(t)
            if w is not None:
                notes.append(f"sample {k}: {w}")
        return TemperatureLinearization(
            tuple(self.gain_at(t) for t in temps),
            tuple(self.gain_slope * v + self.offset_slope for v in values),
            tuple(notes),
        )

    @_equation("EQ-MEAS-INST-007")
    @_source(
        "REF-JCGM-100-2008",
        where="Sections 5.1.2–5.1.3, Eqs. (10)–(11)",
        review="equation_read",
        relation="background",
    )
    def standard_uncertainty(
        self,
        q: Sequence[float],
        u_quantity: float,
        u_temperature: float,
        correlation: float = 0.0,
    ) -> tuple[float, ...]:
        """Return the first-order standard uncertainty of the indication.

        Args:
            q: Quantity values.
            u_quantity: Standard uncertainty of ``q``.
            u_temperature: Standard uncertainty of the temperature.
            correlation: Correlation of ``q`` and ``T`` in ``[-1, 1]``.

        Returns:
            ``sqrt(c_q^2 u_q^2 + c_T^2 u_T^2 + 2 rho c_q c_T u_q u_T)`` per
            sample with the sensitivity coefficients of :meth:`linearize`.

        References:
            [EQ-MEAS-INST-007], [REF-JCGM-100-2008].

        """
        if not -1.0 <= correlation <= 1.0:
            raise ValueError("correlation must lie in [-1, 1]")
        lin = self.linearize(q)
        out = []
        for cq, ct in zip(lin.d_quantity, lin.d_temperature, strict=True):
            var = (
                (cq * u_quantity) ** 2
                + (ct * u_temperature) ** 2
                + 2.0 * correlation * cq * ct * u_quantity * u_temperature
            )
            out.append(math.sqrt(max(var, 0.0)))
        return tuple(out)


# -------------------------------------------------------------- hysteresis


class HysteresisStage(ChainStage):
    """Play (backlash) operator of width ``h`` with an explicit initial memory.

    ``y_k = max(x_k - h / 2, min(x_k + h / 2, y_(k-1)))``. The output depends
    on the path of the input and on ``y_0``; the stage is deterministic and
    has no derivative from the value alone.

    References:
        [EQ-MEAS-INST-008], [EQ-MEAS-INST-003].

    """

    name = "hysteresis"
    path_dependent = True

    @_equation("EQ-MEAS-INST-008")
    def __init__(self, width: float, initial_output: float) -> None:
        """Store the play.

        Args:
            width: Total play ``h >= 0``.
            initial_output: ``y_0``, the memory before the first sample.

        Raises:
            ValueError: If an argument is not finite or the width is
                negative.

        References:
            [EQ-MEAS-INST-008]. No mathematical equation is evaluated.

        """
        w = require_finite_real(width, name="width")
        if w < 0.0:
            raise ValueError("width must not be negative")
        self.backlash = Backlash(
            w, require_finite_real(initial_output, name="initial_output")
        )

    @property
    @_equation("EQ-MEAS-INST-008")
    def width(self) -> float:
        """Return the total play ``h``.

        Returns:
            The width.

        References:
            [EQ-MEAS-INST-008]. No mathematical equation is evaluated.

        """
        return self.backlash.width

    @_equation("EQ-MEAS-INST-008")
    def apply(self, values: list[float], dt: float, rng: random.Random) -> list[float]:
        """Return the play output along the path ``values``.

        Args:
            values: Input path.
            dt: Sampling interval (unused).
            rng: Generator (unused).

        Returns:
            The outputs.

        References:
            [EQ-MEAS-INST-008].

        """
        del rng
        return self.apply_latent(values, dt)

    @_equation("EQ-MEAS-INST-008")
    def apply_latent(self, values: list[float], dt: float) -> list[float]:
        """Return the play output along the path; it is deterministic.

        Args:
            values: Input path.
            dt: Sampling interval (unused).

        Returns:
            The outputs.

        References:
            [EQ-MEAS-INST-008].

        """
        positive_real(dt, "dt")
        return list(self.backlash.run(values))

    @_equation("EQ-MEAS-INST-008")
    def derivative(self, value: float) -> tuple[float, str | None]:
        """Return ``nan``: the slope is 1 or 0 depending on the path.

        Args:
            value: Input value (unused).

        Returns:
            ``nan`` and a warning.

        References:
            [EQ-MEAS-INST-008].

        """
        del value
        return math.nan, "the play operator has no derivative from the value alone"


# ------------------------------------------------------------ the chain


@dataclass(frozen=True)
class LikelihoodStatus:
    """Whether a chain has a closed-form likelihood and why.

    Attributes:
        available: ``True`` when the exact log-likelihood can be evaluated.
        reason: What holds (if available) or what is missing.

    References:
        [EQ-MEAS-INST-009]. No mathematical equation is evaluated.

    """

    available: bool
    reason: str


_EXT_NOISE = (
    HeteroscedasticNoiseStage,
    OutlierMixtureNoiseStage,
    CrossChannelNoiseStage,
)


class ExtendedMeasurementChain(MeasurementChain):
    """A :class:`MeasurementChain` that knows the extension stages.

    It changes nothing in the chain's simulation or latent prediction. It
    adds the capabilities of the new stages and an exact likelihood for the
    continuous record (no quantizer) with deterministic stages followed by
    one noise stage as the last stage, and refuses every case without a
    closed form.

    References:
        [EQ-MEAS-INST-009], [EQ-MEAS-NOISE-006].

    """

    @_equation("EQ-MEAS-INST-009")
    def _noise_indices(self) -> list[int]:
        """Return the positions of the noise stages.

        Returns:
            Indices of noise stages of the base chain and of the extension.

        References:
            [EQ-MEAS-INST-009]. No mathematical equation is evaluated.

        """
        return [
            i
            for i, s in enumerate(self.stages)
            if isinstance(s, (NoiseStage, *_EXT_NOISE))
        ]

    @_equation("EQ-MEAS-INST-009")
    @_scientific_method(
        "uncertis.extended_measurement_chain.likelihood_status",
        operation="measurement.likelihood.availability_status",
    )
    def likelihood_status(self, path_known: bool = False) -> LikelihoodStatus:
        """Return whether the exact likelihood is available.

        Args:
            path_known: The caller asserts that ``q`` is the actual input
                path from the declared initial memory of every hysteresis.

        Returns:
            The status with its reason.

        References:
            [EQ-MEAS-INST-009].

        """
        noise = self._noise_indices()
        hyst = [i for i, s in enumerate(self.stages) if isinstance(s, HysteresisStage)]
        if not noise:
            return LikelihoodStatus(
                False, "no noise stage: the output is deterministic"
            )
        if len(noise) > 1:
            return LikelihoodStatus(False, "more than one noise stage")
        if hyst and noise[0] < max(hyst):
            return LikelihoodStatus(
                False,
                "noise enters before the hysteresis: the output is a "
                "path-dependent function of the noisy input and has no "
                "closed-form likelihood",
            )
        if hyst and not path_known:
            return LikelihoodStatus(
                False,
                "hysteresis with noise: the likelihood is conditional on the "
                "input path and the initial memory; pass path_known=True to "
                "state that q is the actual path",
            )
        stage = self.stages[noise[0]]
        quant = self.quantize_stage
        if quant is not None:
            if self._exact_noise_sd() is None:
                return LikelihoodStatus(
                    False,
                    "a quantizer needs one white Gaussian noise stage directly "
                    "before it and no dither",
                )
            return LikelihoodStatus(True, "bin probabilities of a white Gaussian stage")
        if noise[0] != len(self.stages) - 1:
            return LikelihoodStatus(
                False, "a stage after the noise makes the density a pushforward"
            )
        if isinstance(stage, NoiseStage) and not isinstance(stage.model, WhiteNoise):
            return LikelihoodStatus(False, "correlated noise: use its own covariance")
        return LikelihoodStatus(True, "deterministic stages and one last noise stage")

    @property
    @_equation("EQ-MEAS-INST-009")
    def capabilities(self) -> dict[str, bool]:
        """Return what the chain supports, including the extension stages.

        Returns:
            The keys of the base chain, corrected for the extension stages
            (``stochastic`` counts them; ``invertible`` is false with noise
            or hysteresis; ``differentiable`` is false with hysteresis;
            ``exact_likelihood`` follows :meth:`likelihood_status` with
            ``path_known=False``) and ``path_dependent``,
            ``heteroscedastic``, ``outlier_mixture``, ``cross_channel`` and
            ``likelihood_needs_known_path``.

        References:
            [EQ-MEAS-INST-009].

        """
        caps = dict(super().capabilities)
        kinds = {type(s) for s in self.stages}
        has_hyst = HysteresisStage in kinds
        ext_noise = bool(kinds & set(_EXT_NOISE))
        caps["stochastic"] = caps["stochastic"] or ext_noise
        caps["invertible"] = caps["invertible"] and not (has_hyst or ext_noise)
        caps["differentiable"] = caps["differentiable"] and not has_hyst
        caps["exact_likelihood"] = self.likelihood_status(False).available
        caps["path_dependent"] = has_hyst
        caps["heteroscedastic"] = HeteroscedasticNoiseStage in kinds
        caps["outlier_mixture"] = OutlierMixtureNoiseStage in kinds
        caps["cross_channel"] = CrossChannelNoiseStage in kinds
        caps["likelihood_needs_known_path"] = (
            has_hyst
            and not caps["exact_likelihood"]
            and self.likelihood_status(True).available
        )
        return caps

    @_equation("EQ-MEAS-INST-009")
    @_equation("EQ-MEAS-NOISE-007")
    @_equation("EQ-MEAS-NOISE-008")
    @_equation("EQ-MEAS-NOISE-009")
    @_scientific_method(
        "uncertis.extended_measurement_chain.log_likelihood",
        operation="measurement.likelihood.record_log_density",
    )
    def log_likelihood(
        self,
        codes: Sequence[float],
        q: Sequence[float],
        dt: float = 1.0,
        *,
        path_known: bool = False,
    ) -> float:
        """Return the exact log-likelihood of a record given the quantities.

        Args:
            codes: Recorded values (the integer codes for a chain with a
                quantizer), one per sample.
            q: Quantity values, same length.
            dt: Sampling interval, positive.
            path_known: The caller asserts that ``q`` is the actual input
                path (needed with hysteresis, see :meth:`likelihood_status`).

        Returns:
            For a quantizer, the chain's bin-probability likelihood;
            otherwise the log-likelihood of the last noise stage around the
            latent prediction.

        Raises:
            ValueError: If the lengths differ or there is no closed form.

        References:
            [EQ-MEAS-INST-009], [EQ-MEAS-NOISE-007], [EQ-MEAS-NOISE-008],
            [EQ-MEAS-NOISE-009].

        """
        status = self.likelihood_status(path_known)
        if not status.available:
            raise ValueError(f"no exact likelihood: {status.reason}")
        if len(codes) != len(q):
            raise ValueError("codes and q must have the same length")
        if self.quantize_stage is not None:
            return super().log_likelihood(
                [int(c) for c in codes], q, dt, path_known=path_known
            )
        mean = self.predict_latent(q, dt)
        stage = self.stages[-1]
        if isinstance(stage, NoiseStage):
            sigma = stage.model.sigma if isinstance(stage.model, WhiteNoise) else 0.0
            return math.fsum(
                _log_normal_pdf(y - m, sigma) for y, m in zip(codes, mean, strict=True)
            )
        assert isinstance(stage, _EXT_NOISE)
        return stage.log_likelihood(codes, mean)


@_equation("EQ-MEAS-INST-009")
def as_extended(chain: MeasurementChain) -> ExtendedMeasurementChain:
    """Return an :class:`ExtendedMeasurementChain` with the stages of ``chain``.

    Args:
        chain: Any chain.

    Returns:
        The same stages and instrument record in the extended chain.

    References:
        [EQ-MEAS-INST-009]. No mathematical equation is evaluated.

    """
    if isinstance(chain, ExtendedMeasurementChain):
        return chain
    return ExtendedMeasurementChain(chain.stages, chain.spec)


@_equation("EQ-MEAS-INST-009")
@_scientific_method(
    "uncertis.exact_log_likelihood",
    operation="measurement.signal.chain_exact_log_likelihood",
)
def exact_log_likelihood(
    chain: MeasurementChain,
    observed: Sequence[float],
    q: Sequence[float],
    dt: float = 1.0,
    *,
    path_known: bool = False,
) -> float:
    """Return the exact log-likelihood of a record for any chain, or refuse.

    Args:
        chain: The chain.
        observed: Recorded values (codes with a quantizer).
        q: Quantity values.
        dt: Sampling interval.
        path_known: See :meth:`ExtendedMeasurementChain.log_likelihood`.

    Returns:
        The log-likelihood.

    Raises:
        ValueError: If the likelihood has no closed form.

    References:
        [EQ-MEAS-INST-009].

    """
    return as_extended(chain).log_likelihood(observed, q, dt, path_known=path_known)
