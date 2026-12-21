"""Gaussian kernel density estimation with rule-of-thumb or selected bandwidths."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import coerce_finite_sample
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.core.validation import (
    require_non_negative_integer,
    require_probability,
)
from uncertis.numerics.optimize import brent_root
from uncertis.stats.descriptive.bandwidth_selection import (
    METHODS as CROSS_VALIDATION_METHODS,
)
from uncertis.stats.descriptive.bandwidth_selection import select_kde_bandwidth
from uncertis.stats.descriptive.descriptive import (
    _sample_mean,
    standard_deviation,
    variance,
)
from uncertis.stats.descriptive.order import quantile
from uncertis.stats.distributions.location_scale.normal import Normal

_SQRT2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


@_equation("EQ-STAT-KDE-001")
@_equation("EQ-STAT-KDE-003")
@_equation("EQ-STAT-KDE-004")
@_equation("EQ-STAT-KDE-005")
@_source("REF-R-CORE-TEAM", where=None, relation="background")
@_source("REF-SCOTT-2015", where=None, relation="background")
@_source("REF-SILVERMAN-1986", where="Section 3.4.2", relation="background")
@_scientific_method(
    "uncertis.kde_bandwidth", operation="stats.density.bandwidth_selection"
)
def kde_bandwidth(values: Iterable[float], *, rule: str = "silverman") -> float:
    """Return a rule-of-thumb or cross-validated bandwidth for a Gaussian kernel.

    ``silverman``: ``0.9 min(s, IQR/1.34) n^(-1/5)`` (R's ``bw.nrd0``),
    robust to heavy tails and mild multimodality; ``normal``:
    ``1.06 s n^(-1/5)``, optimal for normal data; ``nrd``:
    ``1.06 min(s, IQR/1.34) n^(-1/5)`` (R's ``bw.nrd``). A zero IQR falls
    back to ``s`` (R's ``bw.nrd`` returns zero there). ``likelihood``,
    ``ucv``, and ``bcv`` run :func:`select_kde_bandwidth` with its default
    search interval and return the selected bandwidth.

    Args:
        values: At least two finite observations.
        rule: ``"silverman"``, ``"normal"``, ``"nrd"``, ``"likelihood"``,
            ``"ucv"``, or ``"bcv"``.

    Returns:
        Positive bandwidth, or ``0`` for a constant sample with a rule of
        thumb.

    The standard deviation is formed from deviations divided by a power of
    two, so the bandwidth is the value for unit-scale data times the scale of
    the data for every scale at which it is representable.

    Raises:
        ValueError: For fewer than two observations, an unknown rule, a
            constant sample with a cross-validation rule, or a standard
            deviation above the largest double.

    Equation:
        [EQ-STAT-KDE-001], [EQ-STAT-KDE-003], [EQ-STAT-KDE-004],
        [EQ-STAT-KDE-005].

    References:
        [REF-SILVERMAN-1986, Section 3.4.2], [REF-SCOTT-2015],
        [REF-R-CORE-TEAM].

    """
    sample = coerce_finite_sample(values, name="values")
    size = len(sample)
    if size < 2:
        raise ValueError("a bandwidth needs at least two observations")
    if rule in CROSS_VALIDATION_METHODS:
        return select_kde_bandwidth(sample, method=rule).bandwidth
    if rule not in ("silverman", "normal", "nrd"):
        raise ValueError(
            "rule must be 'silverman', 'normal', 'nrd', 'likelihood', 'ucv', or 'bcv'"
        )
    try:
        sd = standard_deviation(sample, ddof=1)
    except OverflowError:
        raise ValueError(
            "the standard deviation behind the bandwidth exceeds the largest double"
        ) from None
    if rule == "normal":
        spread, factor = sd, 1.06
    else:
        iqr = quantile(sample, 0.75) - quantile(sample, 0.25)
        spread = min(sd, iqr / 1.34) if iqr > 0.0 else sd
        factor = 0.9 if rule == "silverman" else 1.06
    return factor * math.pow(size, -0.2) * spread


@dataclass(frozen=True, slots=True)
class KernelDensity:
    """Gaussian kernel density estimate ``f_h(x) = (1/nh) sum phi((x - x_i)/h)``.

    Args:
        sample: Observations in ascending order.
        bandwidth: Kernel standard deviation ``h > 0``.

    References:
        [REF-SILVERMAN-1986, Chapter 3].

    """

    sample: tuple[float, ...]
    bandwidth: float

    @_equation("EQ-STAT-KDE-001")
    @_source("REF-SILVERMAN-1986", where="Section 3.3", relation="background")
    def pdf(self, x: float) -> float:
        """Return the estimated density at ``x``.

        Equation:
            [EQ-STAT-KDE-001].

        References:
            [REF-SILVERMAN-1986, Section 3.3].

        """
        h = self.bandwidth
        scores = [(x - v) / h for v in self.sample]
        terms = (math.exp(-0.5 * z * z) for z in scores)
        return math.fsum(terms) * _INV_SQRT_2PI / (len(self.sample) * h)

    @_equation("EQ-STAT-KDE-001")
    @_source("REF-SILVERMAN-1986", where="Section 3.3", relation="background")
    def cdf(self, x: float) -> float:
        """Return the estimated distribution function at ``x``.

        Equation:
            [EQ-STAT-KDE-001].

        References:
            [REF-SILVERMAN-1986, Section 3.3].

        """
        h = self.bandwidth
        # Phi(z) = erfc(-z / sqrt 2) / 2 keeps relative accuracy in the lower
        # tail, where 0.5 (1 + erf(z / sqrt 2)) cancels to zero.
        return math.fsum(
            0.5 * math.erfc(-(x - v) / (h * _SQRT2)) for v in self.sample
        ) / len(self.sample)

    @_equation("EQ-STAT-KDE-001")
    @_source("REF-SILVERMAN-1986", where="Section 3.3", relation="background")
    def sf(self, x: float) -> float:
        """Return the estimated survival function ``1 - F_h(x)`` without cancellation.

        Equation:
            [EQ-STAT-KDE-001].

        References:
            [REF-SILVERMAN-1986, Section 3.3].

        """
        h = self.bandwidth
        return math.fsum(
            0.5 * math.erfc((x - v) / (h * _SQRT2)) for v in self.sample
        ) / len(self.sample)

    @_equation("EQ-STAT-KDE-002")
    @_source("REF-BRENT-1973", where="Chapter 4", relation="background")
    @_source("REF-SILVERMAN-1986", where="Section 3.3", relation="background")
    def quantile(self, probability: float) -> float:
        """Return ``x`` with ``F_h(x) = p`` by Brent's method.

        The root lies in ``[min x_i + h z_p, max x_i + h z_p]`` where
        ``z_p`` is the standard normal quantile, because ``F_h`` is an average
        of ``Phi((x - x_i)/h)``; in the upper half the residual ``q - S_h(x)``
        is used so upper-tail quantiles keep their accuracy.

        Args:
            probability: Probability in ``[0, 1]``.

        Returns:
            Quantile (``-inf``/``inf`` at ``0``/``1``).

        Raises:
            ValueError: If ``probability`` lies outside ``[0, 1]``.

        Equation:
            [EQ-STAT-KDE-002].

        References:
            [REF-SILVERMAN-1986, Section 3.3], [REF-BRENT-1973, Chapter 4].

        """
        p = require_probability(probability, name="probability")
        if p == 0.0:
            return -math.inf
        if p == 1.0:
            return math.inf
        standard = Normal()
        h = self.bandwidth
        if p <= 0.5:
            z = standard.quantile(p)

            def residual(t: float) -> float:
                """Return ``F_h(t) - p``.

                References:
                    [EQ-STAT-KDE-002]. No new equation.

                """
                return self.cdf(t) - p

        else:
            q = 1.0 - p
            z = standard.isf(q)

            def residual(t: float) -> float:
                """Return ``S_h(t) - q`` (decreasing in ``t``).

                References:
                    [EQ-STAT-KDE-002]. No new equation.

                """
                return self.sf(t) - q

        low = self.sample[0] + h * z
        high = self.sample[-1] + h * z
        if low == high:
            return low
        tolerance = 1e-13 * max(h, abs(low), abs(high))
        return brent_root(residual, low, high, tolerance=tolerance).root

    @property
    @_equation("EQ-STAT-KDE-002")
    @_source("REF-SILVERMAN-1986", where="Section 3.3", relation="background")
    def mean(self) -> float:
        """Return the mean of the estimate, the sample mean.

        Equation:
            [EQ-STAT-KDE-002].

        References:
            [REF-SILVERMAN-1986, Section 3.3].

        """
        return _sample_mean(self.sample)

    @property
    @_equation("EQ-STAT-KDE-002")
    @_source("REF-SILVERMAN-1986", where="Section 3.3", relation="background")
    def variance(self) -> float:
        """Return ``sum (x_i - xbar)^2 / n + h^2``, the variance of the estimate.

        Raises:
            OverflowError: If the variance exceeds the largest double.

        Equation:
            [EQ-STAT-KDE-002].

        References:
            [REF-SILVERMAN-1986, Section 3.3].

        """
        return variance(self.sample) + self.bandwidth * self.bandwidth

    @_equation("EQ-STAT-KDE-002")
    @_source("REF-SILVERMAN-1986", where="Section 6.4", relation="background")
    def draw(
        self, size: int = 1, *, seed: int | RandomStream | None = None
    ) -> tuple[float, ...]:
        """Draw from the estimate: a resampled observation plus ``h Z``.

        (Named ``draw`` because ``sample`` is the data field.)

        Args:
            size: Number of draws, with ``size >= 0``.
            seed: Integer seed, :class:`~uncertis.core.RandomStream`, or
                ``None`` for fresh operating-system entropy.

        Returns:
            Tuple of pseudo-random observations.

        Equation:
            [EQ-STAT-KDE-002].

        References:
            [REF-SILVERMAN-1986, Section 6.4].

        """
        count = require_non_negative_integer(size, name="size")
        generator = resolve_stream(seed).generator()
        return tuple(
            generator.choice(self.sample) + self.bandwidth * generator.gauss(0.0, 1.0)
            for _ in range(count)
        )

    @_source("REF-SILVERMAN-1986", where="Chapter 3", relation="background")
    def grid(self, size: int = 128, *, extend: float = 3.0) -> tuple[float, ...]:
        """Return ``size`` equally spaced points covering the sample +/- ``extend h``.

        Raises:
            ValueError: If ``size < 2`` or ``extend`` is negative.

        References:
            [REF-SILVERMAN-1986, Chapter 3]. No equation is evaluated.

        """
        if size < 2 or not extend >= 0.0:
            raise ValueError("size must be at least 2 and extend non-negative")
        low = self.sample[0] - extend * self.bandwidth
        high = self.sample[-1] + extend * self.bandwidth
        step = (high - low) / (size - 1)
        return tuple(low + i * step for i in range(size))


@_equation("EQ-STAT-KDE-001")
@_source("REF-SILVERMAN-1986", where="Chapter 3", relation="background")
@_scientific_method("uncertis.gaussian_kde", operation="stats.kde.density_estimate")
def gaussian_kde(
    values: Iterable[float],
    *,
    bandwidth: float | str = "silverman",
) -> KernelDensity:
    """Return a Gaussian kernel density estimate of a univariate sample.

    Args:
        values: At least two finite observations, not all equal.
        bandwidth: Positive kernel standard deviation, or a rule name accepted
            by :func:`kde_bandwidth`.

    Returns:
        :class:`KernelDensity` with ``pdf``, ``cdf``, ``sf``, ``quantile``,
        ``mean``, ``variance`` (so it can serve as a model input marginal),
        ``draw``, and ``grid``.

    Raises:
        ValueError: For fewer than two observations, a constant sample with a
            rule bandwidth, or a non-positive bandwidth.

    Equation:
        [EQ-STAT-KDE-001].

    References:
        [REF-SILVERMAN-1986, Chapter 3].

    """
    sample = tuple(sorted(coerce_finite_sample(values, name="values")))
    if len(sample) < 2:
        raise ValueError("a density estimate needs at least two observations")
    if isinstance(bandwidth, str):
        h = kde_bandwidth(sample, rule=bandwidth)
        if h == 0.0:
            raise ValueError("a rule bandwidth is zero for a constant sample")
    else:
        h = float(bandwidth)
        if not (math.isfinite(h) and h > 0.0):
            raise ValueError("bandwidth must be positive and finite")
    return KernelDensity(sample, h)
