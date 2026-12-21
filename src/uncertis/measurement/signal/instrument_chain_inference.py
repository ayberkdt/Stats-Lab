"""Noise parameters of a chain as inference variables, and a stochastic aging rate.

Two additions to the instrument chain of
:mod:`uncertis.measurement.signal.chain_stages` and
:mod:`uncertis.measurement.signal.instrument_chain_influence`:

- the parameters of a variance function of the level, ``v(x) = a + b x^2``,
  estimated by maximum likelihood from repeated readings at several levels
  (:func:`level_statistics`, :func:`fit_variance_function`
  [EQ-MEAS-INST-020]), with a Wald interval and a profile-likelihood interval
  of the slope ``b`` and a seeded coverage study
  (:func:`wald_interval`, :func:`profile_slope_interval`,
  :func:`slope_interval_coverage` [EQ-MEAS-INST-021]);
- a stochastic aging rate: the sensitivity ``s`` and its rate ``r`` form a
  linear Gaussian state (:class:`AgingModel` [EQ-MEAS-INST-022]) that a
  Kalman filter conditions on the readings ``y_k = x_k s_k + e_k``,
  returning the current sensitivity with its uncertainty and the
  prediction to a later time (:func:`aging_filter`, :func:`predict_aging`
  [EQ-MEAS-INST-023]). With zero process variance the filter is the
  deterministic linear aging model.

Common pitfalls:
    - The readings are treated as real numbers: the quantization of codes is
      not part of the likelihood here (the exact law of a quantized reading
      is in :mod:`uncertis.measurement.signal.instrument_chain_influence`).
    - With a free mean per level the maximum-likelihood variances are biased
      downward by the factor ``(n_i - 1) / n_i``; the Wald and profile
      intervals do not correct for it and are only as good as the counts are
      large.
    - A boundary estimate (``a = 0`` or ``b = 0``) has no Wald interval; the
      profile interval is clipped at the parameter space.
    - The aging filter assumes the readings, inputs and noise standard
      deviation are those of the model; with a process variance that is too
      small the filter overstates its confidence in the current sensitivity.

References:
    [EQ-MEAS-INST-020], [EQ-MEAS-INST-021], [EQ-MEAS-INST-022],
    [EQ-MEAS-INST-023].

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real

__all__ = [
    "AgingFilterResult",
    "AgingModel",
    "AgingPrediction",
    "HeteroscedasticFit",
    "LevelStatistics",
    "SlopeCoverage",
    "SlopeInterval",
    "StateProcess",
    "aging_filter",
    "fit_variance_function",
    "level_statistics",
    "predict_aging",
    "profile_slope_interval",
    "simulate_aging_record",
    "simulate_level_readings",
    "slope_interval_coverage",
    "variance_log_likelihood",
    "wald_interval",
]

_LOG_2PI = math.log(2.0 * math.pi)


@_equation("EQ-MEAS-INST-020")
def _positive(value: float, name: str) -> float:
    """Return ``value`` as a finite positive float.

    Args:
        value: Number to check.
        name: Argument name for the message.

    Returns:
        The value.

    Raises:
        ValueError: If the value is not finite and positive.

    References:
        [EQ-MEAS-INST-020]. No mathematical equation is evaluated.

    """
    v = require_finite_real(value, name=name)
    if v <= 0.0:
        raise ValueError(f"{name} must be positive")
    return v


@_equation("EQ-MEAS-INST-022")
def _nonnegative(value: float, name: str) -> float:
    """Return ``value`` as a finite non-negative float.

    Args:
        value: Number to check.
        name: Argument name for the message.

    Returns:
        The value.

    Raises:
        ValueError: If the value is negative or not finite.

    References:
        [EQ-MEAS-INST-022]. No mathematical equation is evaluated.

    """
    v = require_finite_real(value, name=name)
    if v < 0.0:
        raise ValueError(f"{name} must not be negative")
    return v


@_equation("EQ-MEAS-INST-021")
def _level(level: float) -> float:
    """Return a confidence level in ``(0, 1)``.

    Args:
        level: Candidate level.

    Returns:
        The level.

    Raises:
        ValueError: If the level is not strictly between 0 and 1.

    References:
        [EQ-MEAS-INST-021]. No mathematical equation is evaluated.

    """
    lv = require_finite_real(level, name="level")
    if not 0.0 < lv < 1.0:
        raise ValueError("level must be in (0, 1)")
    return lv


# ------------------------------------------------ variance function: fit


@dataclass(frozen=True)
class LevelStatistics:
    """Sufficient statistics of repeated readings at several levels.

    Attributes:
        levels: Noise-free levels ``x_i`` (at least two distinct squares).
        counts: Number of readings ``n_i`` at each level.
        mean_squares: ``S_i = SS_i / n_i`` with ``SS_i`` the sum of squares
            about the level mean (free means) or about the known mean.
        free_means: Whether the means were estimated per level.

    References:
        [EQ-MEAS-INST-020].

    """

    levels: tuple[float, ...]
    counts: tuple[int, ...]
    mean_squares: tuple[float, ...]
    free_means: bool

    @property
    @_equation("EQ-MEAS-INST-020")
    def total(self) -> int:
        """Return the total number of readings.

        Returns:
            ``sum n_i``.

        References:
            [EQ-MEAS-INST-020]. No mathematical equation is evaluated.

        """
        return sum(self.counts)

    @property
    @_equation("EQ-MEAS-INST-020")
    def squares(self) -> tuple[float, ...]:
        """Return the squared levels ``z_i = x_i^2``.

        Returns:
            One value per level.

        References:
            [EQ-MEAS-INST-020].

        """
        return tuple(x * x for x in self.levels)


@_equation("EQ-MEAS-INST-020")
@_scientific_method(
    "uncertis.level_statistics",
    operation="measurement.signal.level_variance_statistics",
)
def level_statistics(
    levels: Sequence[float],
    readings: Sequence[Sequence[float]],
    *,
    means: Sequence[float] | None = None,
) -> LevelStatistics:
    """Reduce repeated readings at several levels to their sufficient statistics.

    Args:
        levels: Noise-free level ``x_i`` of each group.
        readings: One sequence of readings per level.
        means: Optional known mean of each group. Without it the group mean
            is estimated (``free_means=True``).

    Returns:
        :class:`LevelStatistics` with ``S_i = (1/n_i) sum_j (y_ij - m_i)^2``.

    Raises:
        ValueError: If the shapes differ, a group has fewer than two
            readings (free means) or one reading (known means), fewer than
            two groups are given, or a value is not finite.

    References:
        [EQ-MEAS-INST-020].

    """
    if len(levels) != len(readings) or len(levels) < 2:
        raise ValueError("levels and readings need the same length, at least 2")
    if means is not None and len(means) != len(levels):
        raise ValueError("means must have one value per level")
    xs = tuple(require_finite_real(x, name="level") for x in levels)
    counts: list[int] = []
    msq: list[float] = []
    for i, group in enumerate(readings):
        ys = [require_finite_real(y, name="reading") for y in group]
        n = len(ys)
        if n < (1 if means is not None else 2):
            raise ValueError("each level needs enough readings")
        m = (
            require_finite_real(means[i], name="mean")
            if means is not None
            else math.fsum(ys) / n
        )
        counts.append(n)
        msq.append(math.fsum((y - m) ** 2 for y in ys) / n)
    return LevelStatistics(xs, tuple(counts), tuple(msq), means is None)


@_equation("EQ-MEAS-INST-020")
@_scientific_method(
    "uncertis.variance_log_likelihood",
    operation="measurement.signal.variance_function_likelihood",
)
def variance_log_likelihood(
    stats: LevelStatistics, offset: float, slope: float
) -> float:
    """Return the log-likelihood of the variance function ``a + b x^2``.

    Args:
        stats: Level statistics.
        offset: ``a``.
        slope: ``b``.

    Returns:
        ``-1/2 sum n_i [log v_i + S_i / v_i + log 2 pi]`` with
        ``v_i = a + b x_i^2``, or ``-inf`` where some ``v_i <= 0``.

    References:
        [EQ-MEAS-INST-020].

    """
    total = 0.0
    for z, n, s in zip(stats.squares, stats.counts, stats.mean_squares, strict=True):
        v = offset + slope * z
        if v <= 0.0 or not math.isfinite(v):
            return -math.inf
        total += n * (math.log(v) + s / v + _LOG_2PI)
    return -0.5 * total


@_equation("EQ-MEAS-INST-020")
def _information(
    stats: LevelStatistics, offset: float, slope: float
) -> tuple[float, float, float]:
    """Return the Fisher information ``(I_aa, I_ab, I_bb)`` of ``(a, b)``.

    Args:
        stats: Level statistics.
        offset: ``a``.
        slope: ``b``.

    Returns:
        ``1/2 sum n_i v_i^-2 (1, z_i, z_i^2)``.

    References:
        [EQ-MEAS-INST-020].

    """
    iaa = iab = ibb = 0.0
    for z, n in zip(stats.squares, stats.counts, strict=True):
        w = 0.5 * n / (offset + slope * z) ** 2
        iaa += w
        iab += w * z
        ibb += w * z * z
    return iaa, iab, ibb


@_equation("EQ-MEAS-INST-020")
def _score(stats: LevelStatistics, offset: float, slope: float) -> tuple[float, float]:
    """Return the score ``(d l / d a, d l / d b)``.

    Args:
        stats: Level statistics.
        offset: ``a``.
        slope: ``b``.

    Returns:
        ``1/2 sum n_i (S_i - v_i) v_i^-2 (1, z_i)``.

    References:
        [EQ-MEAS-INST-020].

    """
    ga = gb = 0.0
    for z, n, s in zip(stats.squares, stats.counts, stats.mean_squares, strict=True):
        v = offset + slope * z
        w = 0.5 * n * (s - v) / (v * v)
        ga += w
        gb += w * z
    return ga, gb


@dataclass(frozen=True)
class HeteroscedasticFit:
    """Maximum-likelihood fit of the variance function ``v(x) = a + b x^2``.

    Attributes:
        offset: ``a_hat >= 0``.
        slope: ``b_hat >= 0``.
        log_likelihood: Maximized log-likelihood (with the ``log 2 pi`` term).
        boundary: ``"none"``, ``"offset"`` (``a_hat = 0``) or ``"slope"``
            (``b_hat = 0``).
        information: Fisher information ``(I_aa, I_ab, I_bb)`` at the
            estimate.
        stats: The level statistics fitted.

    References:
        [EQ-MEAS-INST-020].

    """

    offset: float
    slope: float
    log_likelihood: float
    boundary: str
    information: tuple[float, float, float]
    stats: LevelStatistics

    @_equation("EQ-MEAS-INST-020")
    def variance(self, x: float) -> float:
        """Return the fitted variance at the level ``x``.

        Args:
            x: Level.

        Returns:
            ``a_hat + b_hat x^2``.

        References:
            [EQ-MEAS-INST-020].

        """
        return self.offset + self.slope * x * x

    @_equation("EQ-MEAS-INST-021")
    def covariance(self) -> tuple[float, float, float]:
        """Return the inverse Fisher information ``(C_aa, C_ab, C_bb)``.

        Returns:
            The entries of ``I^-1``.

        Raises:
            ValueError: If the information matrix is singular.

        References:
            [EQ-MEAS-INST-021].

        """
        iaa, iab, ibb = self.information
        det = iaa * ibb - iab * iab
        if not det > 0.0:
            raise ValueError("the information matrix is singular")
        return ibb / det, -iab / det, iaa / det


@_equation("EQ-MEAS-INST-020")
def _interior_fit(stats: LevelStatistics) -> tuple[float, float] | None:
    """Return a stationary point of the log-likelihood with ``a, b > 0``.

    Args:
        stats: Level statistics.

    Returns:
        ``(a, b)`` from Fisher scoring with step halving, or ``None`` if the
        iteration leaves the open quadrant.

    References:
        [EQ-MEAS-INST-020].

    """
    zs = stats.squares
    total = stats.total
    sbar = sum(n * s for n, s in zip(stats.counts, stats.mean_squares, strict=True))
    sbar /= total
    zbar = sum(n * z for n, z in zip(stats.counts, zs, strict=True)) / total
    if zbar <= 0.0:
        return None
    a, b = 0.5 * sbar, 0.5 * sbar / zbar
    ll = variance_log_likelihood(stats, a, b)
    for _ in range(500):
        ga, gb = _score(stats, a, b)
        iaa, iab, ibb = _information(stats, a, b)
        det = iaa * ibb - iab * iab
        if not det > 0.0:
            return None
        da = (ibb * ga - iab * gb) / det
        db = (-iab * ga + iaa * gb) / det
        step = 1.0
        moved = False
        while step > 1e-12:
            na, nb = a + step * da, b + step * db
            if na > 0.0 and nb > 0.0:
                nl = variance_log_likelihood(stats, na, nb)
                if nl >= ll:
                    moved = True
                    break
            step *= 0.5
        if not moved:
            break
        change = max(abs(na - a) / max(a, 1e-300), abs(nb - b) / max(b, 1e-300))
        a, b, ll = na, nb, nl
        if change < 1e-15:
            break
    ga, gb = _score(stats, a, b)
    iaa, iab, ibb = _information(stats, a, b)
    if math.hypot(ga / math.sqrt(iaa), gb / math.sqrt(ibb)) > 1e-6:
        return None
    return a, b


@_equation("EQ-MEAS-INST-020")
@_scientific_method(
    "uncertis.fit_variance_function",
    operation="measurement.instrument_chain.heteroscedastic_variance_estimation",
)
def fit_variance_function(stats: LevelStatistics) -> HeteroscedasticFit:
    """Fit ``v(x) = a + b x^2`` by maximum likelihood with ``a, b >= 0``.

    The maximum is the best of three candidates: the stationary point inside
    the open quadrant (Fisher scoring), the boundary ``b = 0`` where
    ``a = sum n_i S_i / N`` and the boundary ``a = 0`` where
    ``b = sum n_i S_i / z_i / N`` (every level needs ``x_i != 0``).

    Args:
        stats: Level statistics from :func:`level_statistics`.

    Returns:
        :class:`HeteroscedasticFit`.

    Raises:
        ValueError: If fewer than two distinct squared levels are present or
            every mean square vanishes.

    References:
        [EQ-MEAS-INST-020].

    """
    zs = stats.squares
    if len({round(z, 300) for z in zs}) < 2:
        raise ValueError("at least two distinct levels (in absolute value) needed")
    total = stats.total
    weighted = sum(n * s for n, s in zip(stats.counts, stats.mean_squares, strict=True))
    if not weighted > 0.0:
        raise ValueError("every mean square is zero")
    candidates: list[tuple[float, float, str]] = []
    interior = _interior_fit(stats)
    if interior is not None:
        candidates.append((interior[0], interior[1], "none"))
    candidates.append((weighted / total, 0.0, "slope"))
    if all(z > 0.0 for z in zs):
        b0 = (
            sum(
                n * s / z
                for n, s, z in zip(stats.counts, stats.mean_squares, zs, strict=True)
            )
            / total
        )
        candidates.append((0.0, b0, "offset"))
    scored = [(variance_log_likelihood(stats, c[0], c[1]), c) for c in candidates]
    top = max(v for v, _ in scored)
    tol = 1e-10 * (1.0 + abs(top))
    # a boundary candidate that is as good as the interior one is reported
    pick = [c for v, c in scored if v >= top - tol and c[2] != "none"]
    a, b, label = pick[0] if pick else max(scored, key=lambda t: t[0])[1]
    ll = variance_log_likelihood(stats, a, b)
    return HeteroscedasticFit(a, b, ll, label, _information(stats, a, b), stats)


# --------------------------------------------- slope intervals and coverage


@dataclass(frozen=True)
class SlopeInterval:
    """An interval for the slope ``b`` of the variance function.

    Attributes:
        lower: Lower limit (``0`` when the profile never falls below the
            cut-off inside the parameter space).
        upper: Upper limit (``inf`` if no limit was found).
        level: Confidence level.
        method: ``"wald"`` or ``"profile"``.

    References:
        [EQ-MEAS-INST-021].

    """

    lower: float
    upper: float
    level: float
    method: str

    @_equation("EQ-MEAS-INST-021")
    def contains(self, value: float) -> bool:
        """Return whether ``value`` lies in the closed interval.

        Args:
            value: Number to test.

        Returns:
            ``lower <= value <= upper``.

        References:
            [EQ-MEAS-INST-021]. No mathematical equation is evaluated.

        """
        return self.lower <= value <= self.upper


@_equation("EQ-MEAS-INST-021")
@_scientific_method(
    "uncertis.instrument_chain_inference.wald_interval",
    operation="measurement.signal.variance_slope_interval",
)
def wald_interval(
    fit: HeteroscedasticFit, parameter: str = "slope", level: float = 0.95
) -> SlopeInterval:
    """Return the Wald interval of ``a`` or ``b`` from the Fisher information.

    Args:
        fit: Maximum-likelihood fit.
        parameter: ``"slope"`` or ``"offset"``.
        level: Confidence level.

    Returns:
        ``theta_hat +- z sd`` with ``sd = sqrt(C_ii)``.

    Raises:
        ValueError: If the parameter is unknown, the estimate is on the
            boundary for that parameter, or the information is singular.

    References:
        [EQ-MEAS-INST-021].

    """
    lv = _level(level)
    if parameter not in ("slope", "offset"):
        raise ValueError("parameter must be 'slope' or 'offset'")
    if fit.boundary == parameter:
        raise ValueError("the estimate is on the boundary: no Wald interval")
    caa, _, cbb = fit.covariance()
    theta, var = (fit.slope, cbb) if parameter == "slope" else (fit.offset, caa)
    half = NormalDist().inv_cdf(0.5 + 0.5 * lv) * math.sqrt(var)
    return SlopeInterval(theta - half, theta + half, lv, "wald")


@_equation("EQ-MEAS-INST-021")
def _profile_offset_log_likelihood(stats: LevelStatistics, slope: float) -> float:
    """Return ``max_{a >= 0} l(a, b)`` for a fixed slope.

    The score in ``a`` is scanned on a grid over ``[0, max S_i]`` (beyond it
    every term is negative), every sign change is refined by bisection and
    the boundary ``a = 0`` is a candidate.

    Args:
        stats: Level statistics.
        slope: Fixed ``b >= 0``.

    Returns:
        The profile log-likelihood.

    References:
        [EQ-MEAS-INST-021].

    """
    top = max(stats.mean_squares)
    zs = stats.squares

    def score_a(a: float) -> float:
        """Return ``d l / d a`` at ``a`` for the fixed slope.

        Args:
            a: Offset.

        Returns:
            ``1/2 sum n_i (S_i - v_i) / v_i^2``.

        References:
            [EQ-MEAS-INST-021].

        """
        acc = 0.0
        for z, n, s in zip(zs, stats.counts, stats.mean_squares, strict=True):
            v = a + slope * z
            acc += n * (s - v) / (v * v)
        return 0.5 * acc

    grid = 40
    best = variance_log_likelihood(stats, 0.0, slope)
    xs = [top * k / grid for k in range(grid + 1)]
    if min(zs) * slope <= 0.0:
        xs[0] = top * 1e-12
    prev_x, prev_f = xs[0], score_a(xs[0])
    for x in xs[1:]:
        f = score_a(x)
        if prev_f > 0.0 >= f or prev_f < 0.0 <= f:
            lo, hi, flo = prev_x, x, prev_f
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                fm = score_a(mid)
                if (fm > 0.0) == (flo > 0.0):
                    lo, flo = mid, fm
                else:
                    hi = mid
            best = max(best, variance_log_likelihood(stats, 0.5 * (lo + hi), slope))
        prev_x, prev_f = x, f
    return best


@_equation("EQ-MEAS-INST-021")
@_scientific_method(
    "uncertis.profile_slope_interval",
    operation="measurement.signal.variance_slope_interval",
)
def profile_slope_interval(
    fit: HeteroscedasticFit, level: float = 0.95
) -> SlopeInterval:
    """Return the profile-likelihood interval of the slope ``b``.

    The set of ``b >= 0`` with ``2 (l_hat - l_p(b)) <= z^2`` where ``l_p`` is
    the log-likelihood maximized over ``a >= 0`` and ``z`` the normal
    quantile of the level (the 1-df chi-square cut-off is ``z^2``).

    Args:
        fit: Maximum-likelihood fit.
        level: Confidence level.

    Returns:
        :class:`SlopeInterval` with ``method="profile"``.

    References:
        [EQ-MEAS-INST-021].

    """
    lv = _level(level)
    stats = fit.stats
    cut = NormalDist().inv_cdf(0.5 + 0.5 * lv) ** 2

    def deficit(b: float) -> float:
        """Return ``2 (l_hat - l_p(b)) - cut``.

        Args:
            b: Slope.

        Returns:
            Positive outside the interval.

        References:
            [EQ-MEAS-INST-021].

        """
        return (
            2.0 * (fit.log_likelihood - _profile_offset_log_likelihood(stats, b)) - cut
        )

    bhat = fit.slope
    if deficit(0.0) <= 0.0:
        lower = 0.0
    else:
        lo, hi = 0.0, bhat
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if deficit(mid) > 0.0:
                lo = mid
            else:
                hi = mid
        lower = 0.5 * (lo + hi)
    step = max(bhat, 1e-2 * max(stats.mean_squares) / max(stats.squares))
    lo, hi = bhat, bhat + step
    upper = math.inf
    for _ in range(80):
        if deficit(hi) > 0.0:
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if deficit(mid) > 0.0:
                    hi = mid
                else:
                    lo = mid
            upper = 0.5 * (lo + hi)
            break
        lo, hi = hi, hi + 2.0 * (hi - bhat)
    return SlopeInterval(lower, upper, lv, "profile")


@_equation("EQ-MEAS-INST-020")
def simulate_level_readings(
    levels: Sequence[float],
    counts: Sequence[int],
    offset: float,
    slope: float,
    rng: random.Random,
    *,
    means: Sequence[float] | None = None,
) -> tuple[tuple[float, ...], ...]:
    """Draw repeated readings with the variance function ``a + b x^2``.

    Args:
        levels: Noise-free levels ``x_i``.
        counts: Number of readings at each level.
        offset: ``a >= 0``.
        slope: ``b >= 0``.
        rng: Random generator.
        means: Mean of the readings at each level (default: the level).

    Returns:
        One tuple of readings per level, ``N(m_i, a + b x_i^2)``.

    Raises:
        ValueError: If the shapes differ or a variance is not positive.

    References:
        [EQ-MEAS-INST-020].

    """
    if len(levels) != len(counts) or (means is not None and len(means) != len(levels)):
        raise ValueError("levels, counts and means need the same length")
    out: list[tuple[float, ...]] = []
    for i, (x, n) in enumerate(zip(levels, counts, strict=True)):
        v = offset + slope * x * x
        if not v > 0.0:
            raise ValueError("every variance must be positive")
        m = x if means is None else means[i]
        sd = math.sqrt(v)
        out.append(tuple(rng.gauss(m, sd) for _ in range(n)))
    return tuple(out)


@dataclass(frozen=True)
class SlopeCoverage:
    """Coverage of the slope intervals over seeded replications.

    Attributes:
        replications: Number of simulated records.
        level: Nominal level.
        wald: Share of valid Wald intervals that cover the true slope.
        profile: Share of profile intervals that cover the true slope.
        wald_mcse: Binomial Monte Carlo standard error of ``wald``.
        profile_mcse: Binomial Monte Carlo standard error of ``profile``.
        wald_refused: Records whose Wald interval was refused (boundary).
        boundary: Records whose estimate was on a boundary.

    References:
        [EQ-MEAS-INST-021].

    """

    replications: int
    level: float
    wald: float
    profile: float
    wald_mcse: float
    profile_mcse: float
    wald_refused: int
    boundary: int


@_equation("EQ-MEAS-INST-021")
@_scientific_method(
    "uncertis.slope_interval_coverage", operation="stats.inference.coverage_assessment"
)
def slope_interval_coverage(
    levels: Sequence[float],
    counts: Sequence[int],
    offset: float,
    slope: float,
    *,
    level: float = 0.9,
    replications: int = 200,
    seed: int = 0,
) -> SlopeCoverage:
    """Simulate records at a fixed truth and measure the slope coverage.

    A seeded Monte Carlo diagnostic, never an expected value.

    Args:
        levels: Noise-free levels.
        counts: Readings per level.
        offset: True ``a``.
        slope: True ``b``.
        level: Nominal level.
        replications: Number of records, at least 2.
        seed: Seed of the generator.

    Returns:
        :class:`SlopeCoverage`; the share is over the records for which the
        interval exists, and ``mcse = sqrt(c (1 - c) / R)``.

    Raises:
        ValueError: If ``replications < 2``.

    References:
        [EQ-MEAS-INST-021].

    """
    lv = _level(level)
    if replications < 2:
        raise ValueError("replications must be at least 2")
    rng = random.Random(seed)
    w_hit = w_n = p_hit = bnd = 0
    for _ in range(replications):
        data = simulate_level_readings(levels, counts, offset, slope, rng)
        fit = fit_variance_function(level_statistics(levels, data))
        if fit.boundary != "none":
            bnd += 1
        p_hit += profile_slope_interval(fit, lv).contains(slope)
        if fit.boundary != "slope":
            w_n += 1
            w_hit += wald_interval(fit, "slope", lv).contains(slope)
    cw = w_hit / w_n if w_n else math.nan
    cp = p_hit / replications
    return SlopeCoverage(
        replications,
        lv,
        cw,
        cp,
        math.sqrt(cw * (1.0 - cw) / w_n) if w_n else math.nan,
        math.sqrt(cp * (1.0 - cp) / replications),
        replications - w_n,
        bnd,
    )


# ------------------------------------------------------ stochastic aging


@dataclass(frozen=True)
class StateProcess:
    """A scalar Gaussian process for one state component.

    Without ``tau`` the component is a random walk with variance
    ``variance * dt`` per step. With ``tau`` it is a mean-reverting
    Ornstein-Uhlenbeck component with stationary variance ``variance``,
    reverting to ``mean`` with correlation time ``tau``.

    Attributes:
        variance: ``q >= 0`` (random walk, per unit time) or the stationary
            variance ``sigma^2 >= 0`` (Ornstein-Uhlenbeck).
        tau: Correlation time, or ``None`` for a random walk.
        mean: Long-run mean of the Ornstein-Uhlenbeck component.

    References:
        [EQ-MEAS-INST-022].

    """

    variance: float = 0.0
    tau: float | None = None
    mean: float = 0.0

    @_equation("EQ-MEAS-INST-022")
    def __post_init__(self) -> None:
        """Validate the parameters.

        Raises:
            ValueError: If ``variance < 0`` or ``tau <= 0`` or non-finite.

        References:
            [EQ-MEAS-INST-022]. No mathematical equation is evaluated.

        """
        _nonnegative(self.variance, "variance")
        require_finite_real(self.mean, name="mean")
        if self.tau is not None:
            _positive(self.tau, "tau")

    @_equation("EQ-MEAS-INST-022")
    def step(self, dt: float) -> tuple[float, float, float]:
        """Return ``(phi, offset, q)`` of one step of length ``dt``.

        Args:
            dt: Elapsed time, positive.

        Returns:
            Random walk: ``(1, 0, variance dt)``. Ornstein-Uhlenbeck:
            ``phi = exp(-dt / tau)``, ``offset = (1 - phi) mean`` and
            ``q = variance (1 - phi^2)``.

        References:
            [EQ-MEAS-INST-022].

        """
        if self.tau is None:
            return 1.0, 0.0, self.variance * dt
        omp = -math.expm1(-dt / self.tau)
        phi = 1.0 - omp
        return phi, omp * self.mean, self.variance * omp * (1.0 + phi)


@dataclass(frozen=True)
class AgingModel:
    """Linear Gaussian state ``(s, r)``: sensitivity and aging rate.

    ``s_k = psi s_(k-1) + dt r_(k-1) + (1 - psi) s_bar + w_s`` and
    ``r_k = phi r_(k-1) + (1 - phi) r_bar + w_r`` with the two components
    described by :class:`StateProcess` (``psi = 1`` for a random-walk
    sensitivity). Readings are ``y_k = x_k s_k + e_k``,
    ``e_k ~ N(0, noise_sd^2)``.

    Attributes:
        sensitivity: Process of the sensitivity innovation.
        rate: Process of the aging rate.
        noise_sd: Standard deviation of a reading, positive.

    References:
        [EQ-MEAS-INST-022].

    """

    sensitivity: StateProcess
    rate: StateProcess
    noise_sd: float

    @_equation("EQ-MEAS-INST-022")
    def __post_init__(self) -> None:
        """Validate the noise standard deviation.

        Raises:
            ValueError: If it is not finite and positive.

        References:
            [EQ-MEAS-INST-022]. No mathematical equation is evaluated.

        """
        _positive(self.noise_sd, "noise_sd")


Cov2 = tuple[float, float, float]
"""Symmetric ``2 x 2`` covariance ``(P_ss, P_sr, P_rr)``."""


@_equation("EQ-MEAS-INST-022")
def _time_update(
    model: AgingModel, mean: tuple[float, float], cov: Cov2, dt: float
) -> tuple[tuple[float, float], Cov2]:
    """Propagate the state mean and covariance over ``dt``.

    Args:
        model: Aging model.
        mean: ``(s, r)``.
        cov: ``(P_ss, P_sr, P_rr)``.
        dt: Positive step.

    Returns:
        ``F m + c`` and ``F P F' + Q`` with ``F = [[psi, dt], [0, phi]]``.

    References:
        [EQ-MEAS-INST-022].

    """
    psi, cs, qs = model.sensitivity.step(dt)
    phi, cr, qr = model.rate.step(dt)
    s, r = mean
    pss, psr, prr = cov
    ns = psi * s + dt * r + cs
    nr = phi * r + cr
    a = psi * pss + dt * psr
    b = psi * psr + dt * prr
    return (ns, nr), (a * psi + b * dt + qs, b * phi, phi * phi * prr + qr)


@dataclass(frozen=True)
class AgingFilterResult:
    """Kalman-filter output for an aging record.

    Attributes:
        times: Reading times.
        means: Filtered mean ``(s, r)`` after each reading.
        covariances: Filtered covariance ``(P_ss, P_sr, P_rr)``.
        innovations: ``y_k - x_k s_(k|k-1)``.
        innovation_variances: ``x_k^2 P_ss(k|k-1) + noise_sd^2``.
        log_likelihood: Sum of the log densities of the innovations.
        model: The model filtered with.

    References:
        [EQ-MEAS-INST-023].

    """

    times: tuple[float, ...]
    means: tuple[tuple[float, float], ...]
    covariances: tuple[Cov2, ...]
    innovations: tuple[float, ...]
    innovation_variances: tuple[float, ...]
    log_likelihood: float
    model: AgingModel

    @property
    @_equation("EQ-MEAS-INST-023")
    def sensitivity(self) -> float:
        """Return the filtered sensitivity at the last reading.

        Returns:
            ``s_(N|N)``.

        References:
            [EQ-MEAS-INST-023]. No mathematical equation is evaluated.

        """
        return self.means[-1][0]

    @property
    @_equation("EQ-MEAS-INST-023")
    def sensitivity_sd(self) -> float:
        """Return the standard deviation of the last filtered sensitivity.

        Returns:
            ``sqrt(P_ss(N|N))``.

        References:
            [EQ-MEAS-INST-023].

        """
        return math.sqrt(self.covariances[-1][0])


@_equation("EQ-MEAS-INST-023")
@_scientific_method(
    "uncertis.aging_filter", operation="measurement.signal.aging_state_filtering"
)
def aging_filter(
    times: Sequence[float],
    inputs: Sequence[float],
    readings: Sequence[float],
    model: AgingModel,
    initial_mean: tuple[float, float],
    initial_cov: Cov2,
) -> AgingFilterResult:
    """Condition the aging state on the readings with a Kalman filter.

    The prior ``N(initial_mean, initial_cov)`` holds at ``times[0]``, before
    the first reading, which is used. The covariance update is in Joseph form.

    Args:
        times: Strictly increasing reading times.
        inputs: Reference values ``x_k`` (a zero input carries no
            information on the sensitivity).
        readings: Indications ``y_k``.
        model: :class:`AgingModel`.
        initial_mean: Prior mean ``(s_0, r_0)``.
        initial_cov: Prior covariance ``(P_ss, P_sr, P_rr)``.

    Returns:
        :class:`AgingFilterResult`.

    Raises:
        ValueError: If the sequences differ in length, are empty, the times
            do not increase, or the prior covariance is not positive
            semidefinite.

    References:
        [EQ-MEAS-INST-023].

    """
    n = len(times)
    if n == 0 or len(inputs) != n or len(readings) != n:
        raise ValueError("times, inputs and readings need the same length >= 1")
    ts = [require_finite_real(t, name="time") for t in times]
    if any(b <= a for a, b in zip(ts, ts[1:], strict=False)):
        raise ValueError("times must be strictly increasing")
    pss, psr, prr = initial_cov
    if pss < 0.0 or prr < 0.0 or pss * prr - psr * psr < -1e-12 * (pss * prr + 1e-300):
        raise ValueError("initial covariance must be positive semidefinite")
    sigma2 = model.noise_sd**2
    mean = (
        require_finite_real(initial_mean[0], name="initial_mean"),
        require_finite_real(initial_mean[1], name="initial_mean"),
    )
    cov: Cov2 = (pss, psr, prr)
    means: list[tuple[float, float]] = []
    covs: list[Cov2] = []
    innov: list[float] = []
    ivar: list[float] = []
    loglik = 0.0
    for k in range(n):
        if k > 0:
            mean, cov = _time_update(model, mean, cov, ts[k] - ts[k - 1])
        x = require_finite_real(inputs[k], name="input")
        y = require_finite_real(readings[k], name="reading")
        pss, psr, prr = cov
        s_var = x * x * pss + sigma2
        v = y - x * mean[0]
        k1, k2 = pss * x / s_var, psr * x / s_var
        mean = (mean[0] + k1 * v, mean[1] + k2 * v)
        a11, a21 = 1.0 - k1 * x, -k2 * x
        cov = (
            a11 * a11 * pss + sigma2 * k1 * k1,
            a11 * a21 * pss + a11 * psr + sigma2 * k1 * k2,
            a21 * a21 * pss + 2.0 * a21 * psr + prr + sigma2 * k2 * k2,
        )
        means.append(mean)
        covs.append(cov)
        innov.append(v)
        ivar.append(s_var)
        loglik += -0.5 * (_LOG_2PI + math.log(s_var) + v * v / s_var)
    return AgingFilterResult(
        tuple(ts),
        tuple(means),
        tuple(covs),
        tuple(innov),
        tuple(ivar),
        loglik,
        model,
    )


@dataclass(frozen=True)
class AgingPrediction:
    """Predicted sensitivity at a later time.

    Attributes:
        time: Prediction time.
        sensitivity: Predicted mean sensitivity.
        sensitivity_sd: Its standard deviation (without reading noise).
        rate: Predicted mean rate.
        covariance: Predicted state covariance ``(P_ss, P_sr, P_rr)``.

    References:
        [EQ-MEAS-INST-023].

    """

    time: float
    sensitivity: float
    sensitivity_sd: float
    rate: float
    covariance: Cov2


@_equation("EQ-MEAS-INST-023")
@_scientific_method(
    "uncertis.predict_aging", operation="measurement.signal.aging_state_prediction"
)
def predict_aging(result: AgingFilterResult, time: float) -> AgingPrediction:
    """Propagate the last filtered state to a later time.

    Args:
        result: Output of :func:`aging_filter`.
        time: Prediction time, later than the last reading.

    Returns:
        :class:`AgingPrediction` (the time update of the filter).

    Raises:
        ValueError: If ``time`` is not after the last reading.

    References:
        [EQ-MEAS-INST-023].

    """
    t = require_finite_real(time, name="time")
    if t <= result.times[-1]:
        raise ValueError("time must be after the last reading")
    mean, cov = _time_update(
        result.model, result.means[-1], result.covariances[-1], t - result.times[-1]
    )
    return AgingPrediction(t, mean[0], math.sqrt(cov[0]), mean[1], cov)


@_equation("EQ-MEAS-INST-022")
@_scientific_method(
    "uncertis.simulate_aging_record",
    operation="measurement.signal.aging_state_simulation",
)
def simulate_aging_record(
    times: Sequence[float],
    inputs: Sequence[float],
    model: AgingModel,
    initial_mean: tuple[float, float],
    initial_cov: Cov2,
    rng: random.Random,
) -> tuple[tuple[tuple[float, float], ...], tuple[float, ...]]:
    """Draw states and readings from the model.

    The initial state is drawn from ``N(initial_mean, initial_cov)`` at
    ``times[0]``; each later state from the transition of
    :class:`AgingModel`.

    Args:
        times: Strictly increasing times.
        inputs: Reference values ``x_k``.
        model: Aging model.
        initial_mean: Prior mean.
        initial_cov: Prior covariance, positive semidefinite.
        rng: Random generator.

    Returns:
        The states ``(s_k, r_k)`` and the readings ``y_k``.

    Raises:
        ValueError: If the lengths differ or the times do not increase.

    References:
        [EQ-MEAS-INST-022].

    """
    if len(times) != len(inputs) or not times:
        raise ValueError("times and inputs need the same length >= 1")
    pss, psr, prr = initial_cov
    sd_s = math.sqrt(pss)
    l21 = psr / sd_s if sd_s > 0.0 else 0.0
    l22 = math.sqrt(max(prr - l21 * l21, 0.0))
    g1, g2 = rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)
    state = (initial_mean[0] + sd_s * g1, initial_mean[1] + l21 * g1 + l22 * g2)
    states: list[tuple[float, float]] = []
    ys: list[float] = []
    for k, (t, x) in enumerate(zip(times, inputs, strict=True)):
        if k > 0:
            dt = t - times[k - 1]
            if dt <= 0.0:
                raise ValueError("times must be strictly increasing")
            psi, cs, qs = model.sensitivity.step(dt)
            phi, cr, qr = model.rate.step(dt)
            state = (
                psi * state[0] + dt * state[1] + cs + math.sqrt(qs) * rng.gauss(0, 1),
                phi * state[1] + cr + math.sqrt(qr) * rng.gauss(0, 1),
            )
        states.append(state)
        ys.append(x * state[0] + model.noise_sd * rng.gauss(0.0, 1.0))
    return tuple(states), tuple(ys)
