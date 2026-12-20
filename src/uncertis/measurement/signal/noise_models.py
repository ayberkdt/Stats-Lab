"""Instrument noise, drift, timing jitter and dither with their exact laws.

The analog noise of an instrument is rarely white. This module gives the
common models in a form that can be checked against a spectrum or an Allan
variance, each with its closed-form moments:

- white noise, and the first-order Gauss-Markov (autoregressive of order
  one) process with its autocovariance and power spectral density
  [EQ-MEAS-NOISE-001];
- the random walk, whose variance grows as ``q t``, and a linear drift
  [EQ-MEAS-NOISE-002];
- flicker (``1 / f``) noise approximated by a sum of Gauss-Markov terms
  with log-spaced corner frequencies; the accuracy of the approximation in
  a stated band is computed, not assumed [EQ-MEAS-NOISE-003];
- timing jitter of the sampling instant, with the first-order variance
  ``(dx/dt)^2 sigma_t^2`` and the exact mean-square error of a sinusoid
  [EQ-MEAS-NOISE-004];
- rectangular and triangular dither, subtractive and not, with the exact
  mean and variance of the error and the conditions under which the
  uniform ``h^2 / 12`` model holds [EQ-MEAS-NOISE-005].

The noise PSD and the variance carry different units: a PSD is in units of
the quantity squared per hertz, a variance in units squared. All PSDs here
are one-sided, as in :func:`uncertis.measurement.signal.signal.welch_psd`.

These are analytical instrument surrogates, not drivers. Whether a given
instrument follows any of them is a question for its data; a noise model
that is not identified from data is an assumption and must be reported as
one.

References:
    [REF-JCGM-200-2012, entries 4.12 and 4.14], [REF-ALLAN-1966].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.measurement.signal.instruments import QuantizedReading, Quantizer

__all__ = [
    "Dither",
    "DitherMoments",
    "DitheredReading",
    "FlickerApproximation",
    "GaussMarkov",
    "LinearDrift",
    "NoiseModel",
    "RandomWalk",
    "WhiteNoise",
    "dither_moments",
    "dithered_reading",
    "jitter_variance_first_order",
    "sample_with_jitter",
    "sinusoid_jitter_mse",
]


@_equation("EQ-MEAS-NOISE-001")
def _positive(value: float, name: str) -> float:
    """Return ``value`` as a positive finite float.

    Args:
        value: Number to check.
        name: Name used in the error message.

    Returns:
        The value as a float.

    Raises:
        ValueError: If the value is not finite and positive.

    References:
        [EQ-MEAS-NOISE-001]. No mathematical equation is evaluated.

    """
    x = require_finite_real(value, name=name)
    if x <= 0.0:
        raise ValueError(f"{name} must be positive")
    return x


@_equation("EQ-MEAS-NOISE-001")
def _count(n: int) -> int:
    """Return ``n`` as a non-negative sample count.

    Args:
        n: Number of samples.

    Returns:
        The count.

    Raises:
        ValueError: If ``n`` is negative.

    References:
        [EQ-MEAS-NOISE-001]. No mathematical equation is evaluated.

    """
    if n < 0:
        raise ValueError("n must not be negative")
    return int(n)


class NoiseModel(Protocol):
    """A zero-mean additive noise process sampled at a fixed interval.

    References:
        [EQ-MEAS-NOISE-001]. No mathematical equation is evaluated.

    """

    @_equation("EQ-MEAS-NOISE-001")
    def simulate(self, n: int, dt: float, rng: random.Random) -> tuple[float, ...]:
        """Return ``n`` samples spaced ``dt`` apart.

        Args:
            n: Number of samples.
            dt: Sampling interval, positive.
            rng: Seeded generator; the caller owns the seed.

        Returns:
            The samples.

        References:
            [EQ-MEAS-NOISE-001]. No mathematical equation is evaluated.

        """
        ...

    @_equation("EQ-MEAS-NOISE-001")
    def psd(self, f: float, dt: float) -> float:
        """Return the one-sided PSD of the sampled process at ``f`` hertz.

        Args:
            f: Frequency in hertz, inside ``[0, 1 / (2 dt)]``.
            dt: Sampling interval, positive.

        Returns:
            The density in units squared per hertz.

        References:
            [EQ-MEAS-NOISE-001]. No mathematical equation is evaluated.

        """
        ...


@dataclass(frozen=True)
class WhiteNoise:
    """Independent samples of variance ``sigma^2``.

    Attributes:
        sigma: Standard deviation, positive.

    References:
        [EQ-MEAS-NOISE-001].

    """

    sigma: float

    @_equation("EQ-MEAS-NOISE-001")
    def __post_init__(self) -> None:
        """Validate the standard deviation.

        References:
            [EQ-MEAS-NOISE-001]. No mathematical equation is evaluated.

        """
        _positive(self.sigma, "sigma")

    @_equation("EQ-MEAS-NOISE-001")
    def simulate(self, n: int, dt: float, rng: random.Random) -> tuple[float, ...]:
        """Return ``n`` independent ``N(0, sigma^2)`` samples.

        Args:
            n: Number of samples.
            dt: Sampling interval (unused by white noise, validated).
            rng: Seeded generator.

        Returns:
            The samples.

        References:
            [EQ-MEAS-NOISE-001].

        """
        _positive(dt, "dt")
        return tuple(rng.gauss(0.0, self.sigma) for _ in range(_count(n)))

    @_equation("EQ-MEAS-NOISE-001")
    def psd(self, f: float, dt: float) -> float:
        """Return the one-sided PSD ``2 sigma^2 dt``, flat in ``f``.

        Args:
            f: Frequency in hertz (the density does not depend on it).
            dt: Sampling interval, positive.

        Returns:
            ``2 sigma^2 dt`` in units squared per hertz.

        References:
            [EQ-MEAS-NOISE-001].

        """
        del f
        return 2.0 * self.sigma**2 * _positive(dt, "dt")


@dataclass(frozen=True)
class GaussMarkov:
    """First-order Gauss-Markov process of standard deviation ``sigma``.

    The sampled process is ``x_(k+1) = phi x_k + w_k`` with
    ``phi = exp(-dt / tau)`` and innovations of variance
    ``sigma^2 (1 - phi^2)``, so that the stationary variance is
    ``sigma^2`` for every ``dt``.

    Attributes:
        sigma: Stationary standard deviation, positive.
        tau: Correlation time, positive, in the unit of ``dt``.

    References:
        [EQ-MEAS-NOISE-001].

    """

    sigma: float
    tau: float

    @_equation("EQ-MEAS-NOISE-001")
    def __post_init__(self) -> None:
        """Validate the parameters.

        References:
            [EQ-MEAS-NOISE-001]. No mathematical equation is evaluated.

        """
        _positive(self.sigma, "sigma")
        _positive(self.tau, "tau")

    @_equation("EQ-MEAS-NOISE-001")
    def phi(self, dt: float) -> float:
        """Return the one-step coefficient ``exp(-dt / tau)``.

        Args:
            dt: Sampling interval, positive.

        Returns:
            ``phi`` in ``(0, 1)``.

        References:
            [EQ-MEAS-NOISE-001].

        """
        return math.exp(-_positive(dt, "dt") / self.tau)

    @_equation("EQ-MEAS-NOISE-001")
    def innovation_sd(self, dt: float) -> float:
        """Return the standard deviation of one innovation.

        Args:
            dt: Sampling interval, positive.

        Returns:
            ``sigma sqrt(1 - phi^2)``, evaluated with ``expm1`` so that a
            short ``dt`` does not cancel.

        References:
            [EQ-MEAS-NOISE-001].

        """
        one_minus_phi_sq = -math.expm1(-2.0 * _positive(dt, "dt") / self.tau)
        return self.sigma * math.sqrt(one_minus_phi_sq)

    @_equation("EQ-MEAS-NOISE-001")
    def autocovariance(self, lag: int, dt: float) -> float:
        """Return ``Cov(x_k, x_(k+lag))``.

        Args:
            lag: Lag in samples, any integer (the value is symmetric).
            dt: Sampling interval, positive.

        Returns:
            ``sigma^2 exp(-|lag| dt / tau)``.

        References:
            [EQ-MEAS-NOISE-001].

        """
        return self.sigma**2 * math.exp(-abs(lag) * _positive(dt, "dt") / self.tau)

    @_equation("EQ-MEAS-NOISE-001")
    def psd(self, f: float, dt: float) -> float:
        """Return the one-sided PSD of the sampled process.

        Args:
            f: Frequency in hertz, inside ``[0, 1 / (2 dt)]``.
            dt: Sampling interval, positive.

        Returns:
            ``2 dt sigma^2 (1 - phi^2) / (1 - 2 phi cos(2 pi f dt) + phi^2)``.

        References:
            [EQ-MEAS-NOISE-001].

        """
        phi = self.phi(dt)
        half = math.pi * require_finite_real(f, name="f") * dt
        one_minus_phi = -math.expm1(-dt / self.tau)
        one_minus_phi_sq = -math.expm1(-2.0 * dt / self.tau)
        # 1 - 2 phi cos(w) + phi^2 = (1 - phi)^2 + 4 phi sin^2(w / 2)
        denom = one_minus_phi**2 + 4.0 * phi * math.sin(half) ** 2
        return 2.0 * dt * self.sigma**2 * one_minus_phi_sq / denom

    @_equation("EQ-MEAS-NOISE-001")
    def continuous_psd(self, f: float) -> float:
        """Return the one-sided PSD of the continuous-time process.

        Args:
            f: Frequency in hertz.

        Returns:
            ``4 sigma^2 tau / (1 + (2 pi f tau)^2)``; the sampled PSD
            approaches it for ``f << 1 / (2 dt)``.

        References:
            [EQ-MEAS-NOISE-001].

        """
        w = 2.0 * math.pi * require_finite_real(f, name="f") * self.tau
        return 4.0 * self.sigma**2 * self.tau / (1.0 + w * w)

    @_equation("EQ-MEAS-NOISE-001")
    def simulate(
        self,
        n: int,
        dt: float,
        rng: random.Random,
        *,
        initial: float | None = None,
    ) -> tuple[float, ...]:
        """Return ``n`` samples of the process.

        Args:
            n: Number of samples.
            dt: Sampling interval, positive.
            rng: Seeded generator.
            initial: First sample. ``None`` draws it from the stationary
                law ``N(0, sigma^2)``, which makes the record stationary
                from its first sample; a number sets an explicit state at a
                reset boundary.

        Returns:
            The samples, the first being ``initial`` or its stationary draw.

        References:
            [EQ-MEAS-NOISE-001].

        """
        count = _count(n)
        phi = self.phi(dt)
        sd = self.innovation_sd(dt)
        x = rng.gauss(0.0, self.sigma) if initial is None else float(initial)
        out: list[float] = []
        for _ in range(count):
            out.append(x)
            x = phi * x + rng.gauss(0.0, sd)
        return tuple(out)


@dataclass(frozen=True)
class RandomWalk:
    """Random walk ``x(t)`` with independent increments of variance ``q dt``.

    Attributes:
        intensity: Variance growth rate ``q``, positive, in units squared per
            time unit. A random-walk drift of an indication is this model.

    References:
        [EQ-MEAS-NOISE-002].

    """

    intensity: float

    @_equation("EQ-MEAS-NOISE-002")
    def __post_init__(self) -> None:
        """Validate the intensity.

        References:
            [EQ-MEAS-NOISE-002]. No mathematical equation is evaluated.

        """
        _positive(self.intensity, "intensity")

    @_equation("EQ-MEAS-NOISE-002")
    def variance(self, t: float) -> float:
        """Return the variance of ``x(t) - x(0)``.

        Args:
            t: Elapsed time, non-negative.

        Returns:
            ``q t``.

        Raises:
            ValueError: If ``t`` is negative.

        References:
            [EQ-MEAS-NOISE-002].

        """
        t = require_finite_real(t, name="t")
        if t < 0.0:
            raise ValueError("t must not be negative")
        return self.intensity * t

    @_equation("EQ-MEAS-NOISE-002")
    def psd(self, f: float, dt: float) -> float:
        """Return the one-sided PSD of the sampled walk.

        Args:
            f: Frequency in hertz, inside ``(0, 1 / (2 dt)]``.
            dt: Sampling interval, positive.

        Returns:
            ``2 dt (q dt) / (2 - 2 cos(2 pi f dt))``, which is
            ``q / (2 pi^2 f^2)`` for ``f << 1 / (2 dt)``.

        Raises:
            ValueError: If ``f`` is zero (the density is infinite).

        References:
            [EQ-MEAS-NOISE-002].

        """
        dt = _positive(dt, "dt")
        w = 2.0 * math.pi * require_finite_real(f, name="f") * dt
        denom = 2.0 - 2.0 * math.cos(w)
        if denom == 0.0:
            raise ValueError("the random-walk density is infinite at f = 0")
        return 2.0 * dt * self.intensity * dt / denom

    @_equation("EQ-MEAS-NOISE-002")
    def continuous_psd(self, f: float) -> float:
        """Return the one-sided PSD of the continuous-time walk.

        Args:
            f: Frequency in hertz, non-zero.

        Returns:
            ``q / (2 pi^2 f^2)``.

        References:
            [EQ-MEAS-NOISE-002].

        """
        f = require_finite_real(f, name="f")
        if f == 0.0:
            raise ValueError("the random-walk density is infinite at f = 0")
        return self.intensity / (2.0 * math.pi**2 * f * f)

    @_equation("EQ-MEAS-NOISE-002")
    def simulate(
        self,
        n: int,
        dt: float,
        rng: random.Random,
        *,
        initial: float = 0.0,
    ) -> tuple[float, ...]:
        """Return ``n`` samples ``x_0 = initial, x_(k+1) = x_k + w_k``.

        Args:
            n: Number of samples.
            dt: Sampling interval, positive.
            rng: Seeded generator.
            initial: Starting value, the state at the reset boundary.

        Returns:
            The samples; increments are ``N(0, q dt)``.

        References:
            [EQ-MEAS-NOISE-002].

        """
        count = _count(n)
        sd = math.sqrt(self.intensity * _positive(dt, "dt"))
        x = float(initial)
        out: list[float] = []
        for _ in range(count):
            out.append(x)
            x += rng.gauss(0.0, sd)
        return tuple(out)


@dataclass(frozen=True)
class LinearDrift:
    """Deterministic drift ``d(t) = initial + rate t``.

    Attributes:
        rate: Drift rate in indication units per time unit.
        initial: Drift at ``t = 0``.

    References:
        [EQ-MEAS-NOISE-002], [REF-JCGM-200-2012].

    """

    rate: float
    initial: float = 0.0

    @_equation("EQ-MEAS-NOISE-002")
    def value(self, t: float) -> float:
        """Return the drift at time ``t``.

        Args:
            t: Time since the start of the campaign.

        Returns:
            ``initial + rate t``.

        References:
            [EQ-MEAS-NOISE-002].

        """
        return self.initial + self.rate * require_finite_real(t, name="t")

    @_equation("EQ-MEAS-NOISE-002")
    def series(self, n: int, dt: float) -> tuple[float, ...]:
        """Return the drift at ``t = 0, dt, 2 dt, ...``.

        Args:
            n: Number of samples.
            dt: Sampling interval, positive.

        Returns:
            ``n`` values.

        References:
            [EQ-MEAS-NOISE-002].

        """
        dt = _positive(dt, "dt")
        return tuple(self.value(k * dt) for k in range(_count(n)))


@dataclass(frozen=True)
class FlickerApproximation:
    """Flicker noise ``S(f) = level / f`` by a sum of Gauss-Markov terms.

    Terms with corner frequencies ``f_c = 1 / (2 pi tau)`` spaced by the
    ratio ``r = 10^(1 / terms_per_decade)`` each have variance
    ``level ln r``; the sum of their Lorentzian densities is
    ``level / f`` up to a ripple and the end effects of truncation. The
    corners extend ``margin_decades`` beyond the band on each side. The
    relative deviation inside the band is computed by
    :meth:`max_relative_error`, so the accuracy is a stated number for the
    chosen parameters.

    Attributes:
        level: ``S(f) f`` in units squared, positive.
        f_low: Lower edge of the band, hertz, positive.
        f_high: Upper edge of the band, hertz, above ``f_low``.
        terms_per_decade: Gauss-Markov terms per decade of corner frequency.
        margin_decades: Decades of corners beyond each band edge.

    References:
        [EQ-MEAS-NOISE-003].

    """

    level: float
    f_low: float
    f_high: float
    terms_per_decade: int = 2
    margin_decades: float = 1.5

    @_equation("EQ-MEAS-NOISE-003")
    def __post_init__(self) -> None:
        """Validate the parameters.

        References:
            [EQ-MEAS-NOISE-003]. No mathematical equation is evaluated.

        """
        _positive(self.level, "level")
        _positive(self.f_low, "f_low")
        _positive(self.f_high, "f_high")
        if self.f_high <= self.f_low:
            raise ValueError("f_high must exceed f_low")
        if self.terms_per_decade < 1:
            raise ValueError("terms_per_decade must be at least 1")
        if self.margin_decades < 0.0:
            raise ValueError("margin_decades must not be negative")

    @property
    @_equation("EQ-MEAS-NOISE-003")
    def corner_frequencies(self) -> tuple[float, ...]:
        """Return the corner frequencies of the terms, ascending.

        Returns:
            ``f_low 10^(-m) r^i`` up to at least ``f_high 10^m``.

        References:
            [EQ-MEAS-NOISE-003].

        """
        ratio = 10.0 ** (1.0 / self.terms_per_decade)
        lo = self.f_low / 10.0**self.margin_decades
        hi = self.f_high * 10.0**self.margin_decades
        count = math.ceil(math.log(hi / lo) / math.log(ratio) - 1e-9) + 1
        return tuple(lo * ratio**i for i in range(count))

    @property
    @_equation("EQ-MEAS-NOISE-003")
    def term_variance(self) -> float:
        """Return the variance ``level ln r`` of each term.

        Returns:
            The common variance of the Gauss-Markov terms.

        References:
            [EQ-MEAS-NOISE-003].

        """
        return self.level * math.log(10.0) / self.terms_per_decade

    @property
    @_equation("EQ-MEAS-NOISE-003")
    def terms(self) -> tuple[GaussMarkov, ...]:
        """Return the Gauss-Markov terms.

        Returns:
            One :class:`GaussMarkov` per corner frequency.

        References:
            [EQ-MEAS-NOISE-003].

        """
        sd = math.sqrt(self.term_variance)
        return tuple(
            GaussMarkov(sd, 1.0 / (2.0 * math.pi * fc))
            for fc in self.corner_frequencies
        )

    @property
    @_equation("EQ-MEAS-NOISE-003")
    def variance(self) -> float:
        """Return the total variance of the approximation.

        Returns:
            The number of terms times ``level ln r``.

        References:
            [EQ-MEAS-NOISE-003].

        """
        return len(self.corner_frequencies) * self.term_variance

    @_equation("EQ-MEAS-NOISE-003")
    def continuous_psd(self, f: float) -> float:
        """Return the PSD of the sum of continuous-time terms.

        Args:
            f: Frequency in hertz.

        Returns:
            The sum of the Lorentzian densities; ``level / f`` inside the
            band within :meth:`max_relative_error`.

        References:
            [EQ-MEAS-NOISE-003].

        """
        return math.fsum(term.continuous_psd(f) for term in self.terms)

    @_equation("EQ-MEAS-NOISE-003")
    def psd(self, f: float, dt: float) -> float:
        """Return the one-sided PSD of the sampled sum.

        Args:
            f: Frequency in hertz, inside ``[0, 1 / (2 dt)]``.
            dt: Sampling interval, positive.

        Returns:
            The sum of the sampled Gauss-Markov densities.

        References:
            [EQ-MEAS-NOISE-003].

        """
        return math.fsum(term.psd(f, dt) for term in self.terms)

    @_equation("EQ-MEAS-NOISE-003")
    def max_relative_error(self, points: int = 400) -> float:
        """Return the largest ``|S(f) f / level - 1|`` over the band.

        Args:
            points: Log-spaced test frequencies from ``f_low`` to
                ``f_high``, at least 2.

        Returns:
            The worst relative deviation of the continuous-time density
            from ``level / f`` on the grid.

        References:
            [EQ-MEAS-NOISE-003].

        """
        if points < 2:
            raise ValueError("points must be at least 2")
        terms = self.terms
        ratio = self.f_high / self.f_low
        worst = 0.0
        for i in range(points):
            f = self.f_low * ratio ** (i / (points - 1))
            s = math.fsum(t.continuous_psd(f) for t in terms)
            worst = max(worst, abs(s * f / self.level - 1.0))
        return worst

    @_equation("EQ-MEAS-NOISE-003")
    def simulate(self, n: int, dt: float, rng: random.Random) -> tuple[float, ...]:
        """Return ``n`` samples, the sum of independent stationary terms.

        Args:
            n: Number of samples.
            dt: Sampling interval, positive; the band should lie below
                ``1 / (2 dt)``.
            rng: Seeded generator.

        Returns:
            The samples.

        References:
            [EQ-MEAS-NOISE-003].

        """
        total = [0.0] * _count(n)
        for term in self.terms:
            for k, x in enumerate(term.simulate(n, dt, rng)):
                total[k] += x
        return tuple(total)


# ----------------------------------------------------------------- jitter


@_equation("EQ-MEAS-NOISE-004")
@_scientific_method(
    "uncertis.jitter_variance_first_order",
    operation="measurement.noise.timing_jitter_variance",
)
def jitter_variance_first_order(slope: float, sigma_t: float) -> float:
    """Return the first-order variance of the sample error from timing jitter.

    Args:
        slope: Signal derivative ``dx/dt`` at the sampling instant.
        sigma_t: Standard deviation of the sampling-instant error, non-negative.

    Returns:
        ``slope^2 sigma_t^2``.

    References:
        [EQ-MEAS-NOISE-004].

    """
    s = require_finite_real(slope, name="slope")
    sigma = require_finite_real(sigma_t, name="sigma_t")
    if sigma < 0.0:
        raise ValueError("sigma_t must not be negative")
    return s * s * sigma * sigma


@_equation("EQ-MEAS-NOISE-004")
@_scientific_method(
    "uncertis.sinusoid_jitter_mse",
    operation="measurement.timing.jitter_mean_square_error",
)
def sinusoid_jitter_mse(amplitude: float, omega: float, sigma_t: float) -> float:
    """Return the exact phase-averaged mean-square error of a jittered sinusoid.

    For ``x(t) = A sin(omega t + phi)`` sampled at ``t + e`` with
    ``e ~ N(0, sigma_t^2)`` and a phase uniform over a period,
    ``E[(x(t + e) - x(t))^2] = A^2 (1 - exp(-omega^2 sigma_t^2 / 2))``.

    Args:
        amplitude: Amplitude ``A``.
        omega: Angular frequency, radians per time unit.
        sigma_t: Standard deviation of the timing error, non-negative.

    Returns:
        The mean-square error; it tends to ``A^2 omega^2 sigma_t^2 / 2``,
        the phase average of :func:`jitter_variance_first_order`, for small
        ``omega sigma_t``, and to ``A^2`` (uncorrelated samples) for large.

    References:
        [EQ-MEAS-NOISE-004].

    """
    a = require_finite_real(amplitude, name="amplitude")
    w = require_finite_real(omega, name="omega")
    sigma = require_finite_real(sigma_t, name="sigma_t")
    if sigma < 0.0:
        raise ValueError("sigma_t must not be negative")
    return a * a * -math.expm1(-0.5 * w * w * sigma * sigma)


@_equation("EQ-MEAS-NOISE-004")
@_scientific_method(
    "uncertis.sample_with_jitter", operation="measurement.signal.jittered_sampling"
)
def sample_with_jitter(
    signal: Callable[[float], float],
    times: tuple[float, ...] | list[float],
    sigma_t: float,
    rng: random.Random,
    *,
    offset: float = 0.0,
    scale: float = 1.0,
) -> tuple[float, ...]:
    """Return ``signal`` sampled at jittered instants of a drifting clock.

    The instant actually sampled for the nominal time ``t`` is
    ``offset + scale t + e`` with ``e ~ N(0, sigma_t^2)``.

    Args:
        signal: The continuous signal ``x(t)``.
        times: Nominal sampling times.
        sigma_t: Standard deviation of the jitter, non-negative.
        rng: Seeded generator.
        offset: Clock offset, in time units.
        scale: Clock scale factor (1 for a perfect clock), positive.

    Returns:
        ``x(offset + scale t_k + e_k)`` for every nominal time.

    References:
        [EQ-MEAS-NOISE-004].

    """
    sigma = require_finite_real(sigma_t, name="sigma_t")
    if sigma < 0.0:
        raise ValueError("sigma_t must not be negative")
    off = require_finite_real(offset, name="offset")
    sc = _positive(scale, "scale")
    return tuple(signal(off + sc * t + rng.gauss(0.0, sigma)) for t in times)


# ----------------------------------------------------------------- dither


@dataclass(frozen=True)
class Dither:
    """A dither signal added before quantization.

    Attributes:
        kind: ``"rectangular"`` (uniform on ``[-h/2, h/2)``) or
            ``"triangular"`` (the sum of two independent rectangular draws,
            support ``(-h, h)``), ``h`` the quantizer step.
        subtractive: ``True`` if the same dither value is subtracted from
            the quantized output, which needs the dither to be known at the
            reader.

    References:
        [EQ-MEAS-NOISE-005].

    """

    kind: str = "rectangular"
    subtractive: bool = False

    @_equation("EQ-MEAS-NOISE-005")
    def __post_init__(self) -> None:
        """Validate the kind.

        References:
            [EQ-MEAS-NOISE-005]. No mathematical equation is evaluated.

        """
        if self.kind not in ("rectangular", "triangular"):
            raise ValueError("kind must be 'rectangular' or 'triangular'")

    @property
    @_equation("EQ-MEAS-NOISE-005")
    def conditions(self) -> tuple[str, ...]:
        """Return the conditions under which the stated error model holds.

        Returns:
            Statements the chain must declare: no saturation, a dither
            independent of the signal, and what the model then gives.

        References:
            [EQ-MEAS-NOISE-005]. No mathematical equation is evaluated.

        """
        common = (
            "the quantizer does not saturate for any dithered input",
            "the dither is independent of the signal and of the other noise",
            "the step is constant over the range",
        )
        if self.subtractive:
            return (
                *common,
                "the dither value is known and subtracted exactly",
                "the error is then uniform on [-h/2, h/2) with variance h^2/12, "
                "independent of the signal",
            )
        if self.kind == "rectangular":
            return (
                *common,
                "the mean error is zero, but its variance h^2 f (1 - f) "
                "depends on the signal (f: fractional position between codes)",
            )
        return (
            *common,
            "the mean error is zero and its variance h^2/4 does not depend "
            "on the signal",
        )

    @_equation("EQ-MEAS-NOISE-005")
    def half_width(self, step: float) -> float:
        """Return the half-width of the dither support.

        Args:
            step: Quantizer step ``h``, positive.

        Returns:
            ``h / 2`` (rectangular) or ``h`` (triangular).

        References:
            [EQ-MEAS-NOISE-005]. No mathematical equation is evaluated.

        """
        h = _positive(step, "step")
        return 0.5 * h if self.kind == "rectangular" else h

    @_equation("EQ-MEAS-NOISE-005")
    def draw(self, step: float, rng: random.Random) -> float:
        """Return one dither value.

        Args:
            step: Quantizer step ``h``, positive.
            rng: Seeded generator.

        Returns:
            A draw from the dither law.

        References:
            [EQ-MEAS-NOISE-005].

        """
        h = _positive(step, "step")
        d = (rng.random() - 0.5) * h
        if self.kind == "triangular":
            d += (rng.random() - 0.5) * h
        return d

    @_equation("EQ-MEAS-NOISE-005")
    def cdf(self, step: float, t: float) -> float:
        """Return ``P(dither <= t)``.

        Args:
            step: Quantizer step ``h``, positive.
            t: Argument; infinities allowed.

        Returns:
            The distribution function of the dither.

        References:
            [EQ-MEAS-NOISE-005].

        """
        h = _positive(step, "step")
        w = self.half_width(h)
        if t <= -w:
            return 0.0
        if t >= w:
            return 1.0
        if self.kind == "rectangular":
            return (t + w) / h
        if t <= 0.0:
            return (t + h) ** 2 / (2.0 * h * h)
        return 1.0 - (h - t) ** 2 / (2.0 * h * h)


@dataclass(frozen=True)
class DitheredReading:
    """One dithered reading.

    Attributes:
        reading: The raw code, its value and its status.
        dither: The dither value that was added.
        estimate: ``reading.value`` for non-subtractive dither,
            ``reading.value - dither`` for subtractive dither.

    References:
        [EQ-MEAS-NOISE-005]. No mathematical equation is evaluated.

    """

    reading: QuantizedReading
    dither: float
    estimate: float


@_equation("EQ-MEAS-NOISE-005")
def dithered_reading(
    quantizer: Quantizer, x: float, dither: Dither, rng: random.Random
) -> DitheredReading:
    """Return one reading of ``x`` quantized with dither added.

    Args:
        quantizer: The quantizer.
        x: Analog value.
        dither: The dither law.
        rng: Seeded generator.

    Returns:
        The reading with its raw code, the dither and the estimate.

    References:
        [EQ-MEAS-NOISE-005].

    """
    d = dither.draw(quantizer.step, rng)
    reading = quantizer.quantize(require_finite_real(x, name="x") + d)
    estimate = reading.value - d if dither.subtractive else reading.value
    return DitheredReading(reading, d, estimate)


@dataclass(frozen=True)
class DitherMoments:
    """Mean and variance of the error of a dithered reading.

    Attributes:
        mean_error: ``E[estimate] - x``.
        variance: ``Var[estimate]``.
        uniform_model_variance: ``h^2 / 12``, the undithered-uniform model
            to compare against.

    References:
        [EQ-MEAS-NOISE-005]. No mathematical equation is evaluated.

    """

    mean_error: float
    variance: float
    uniform_model_variance: float


@_equation("EQ-MEAS-NOISE-005")
@_scientific_method(
    "uncertis.dither_moments", operation="measurement.noise.dither_error_moments"
)
def dither_moments(quantizer: Quantizer, x: float, dither: Dither) -> DitherMoments:
    """Return the exact mean error and variance of a dithered reading of ``x``.

    Subtractive dither gives an error uniform on ``[-h/2, h/2)``,
    independent of ``x`` (mean 0, variance ``h^2 / 12``). Without
    subtraction, ``P(code k) = F(u_k - x) - F(l_k - x)`` for the dither
    distribution function ``F`` and the bin ``[l_k, u_k)``, summed over the
    codes the dither can reach.

    Args:
        quantizer: A quantizer without clipping.
        x: The constant analog input.
        dither: The dither law.

    Returns:
        The moments of the estimate.

    Raises:
        ValueError: If the quantizer clips: the conditions of the model are
            not met and saturation would bias the result.

    References:
        [EQ-MEAS-NOISE-005].

    """
    if quantizer.code_min is not None or quantizer.code_max is not None:
        raise ValueError("the dither error model needs a quantizer without clipping")
    h = quantizer.step
    xv = require_finite_real(x, name="x")
    uniform = h * h / 12.0
    if dither.subtractive:
        return DitherMoments(0.0, uniform, uniform)
    w = dither.half_width(h)
    lo = math.floor((xv - w - quantizer.offset) / h) - 1
    hi = math.ceil((xv + w - quantizer.offset) / h) + 1
    probs: list[tuple[float, float]] = []
    for k in range(lo, hi + 1):
        edge_lo, edge_hi = quantizer.edges(k)
        p = dither.cdf(h, edge_hi - xv) - dither.cdf(h, edge_lo - xv)
        if p > 0.0:
            probs.append((quantizer.value(k), p))
    total = math.fsum(p for _, p in probs)
    mean = math.fsum(v * p for v, p in probs) / total
    var = math.fsum(p * (v - mean) ** 2 for v, p in probs) / total
    return DitherMoments(mean - xv, var, uniform)
