"""The other bets of Appendix B: LBOW, ONS-m, dKelly, gKelly and ConBo.

Appendix B of [REF-WAUDBY-SMITH-RAMDAS-2024] lists game-theoretic bets for the capital
process ``K_t(m) = prod (1 + lambda_i (X_i - m))`` of a mean ``m`` of observations in
``[0, 1]``. :mod:`uncertis.measurement.design.sequential.betting_without_replacement`
has GRAPA and approximate GRAPA; this module adds the others, printed on pages 40 to 44
of the paper (read from page images):

- **LBOW**, the lower bound on the wealth (Appendix B.4, Lemma 3,
  equations (45) to (47)): the bet that maximises a quadratic lower bound of
  the log capital [EQ-MEAS-PLAN-060];
- **ONS-m**, the online Newton step (Appendix B.5, Algorithm 1)
  [EQ-MEAS-PLAN-061];
- **dKelly**, **gKelly** and **hgKelly** (Appendix B.6, Proposition 5): the
  equal mixture of several bet sequences, constant bets on a grid, and the
  hedged grid whose confidence set is an interval [EQ-MEAS-PLAN-062];
- **ConBo**, the confidence-boundary bets (Appendix B.7, Algorithm 2,
  Corollaries 1 and 2) [EQ-MEAS-PLAN-063].

Every capital process is also formed for sampling without replacement by
putting the conditional mean ``m_t`` of equation (33) in place of ``m`` as
Remark 4 and Corollary 2 prescribe (``population_size`` argument), and every
confidence sequence is found on a grid of candidate means [EQ-MEAS-PLAN-064].

Choices where the paper is silent or loose (each also stated at its place):

- the grid ``lambda^g`` of gKelly includes both end points of
  ``[-1/(1 - m), 1/m]``; the grid of hgKelly is ``m lambda^{g+} = g/G`` and
  ``(1 - m) lambda^{g-} = -g/G`` for ``g = 1, ..., G`` (the proof in A.7
  allows ``g = 0, ..., G``; the zero bet is a constant factor one);
- ONS-m starts from the printed ``lambda_1 = 1`` and is clipped only from
  ``t = 2`` on; the printed update has the sign of a descent step on
  ``-log(1 - y lambda)``, which moves the bet against the data, so
  ``convention="ascent"`` (derived here) is offered next to
  ``convention="printed"``, the default;
- the estimates in LBOW are those of equation (26) as in aGRAPA, or the
  empirical mean and variance with ``regularised=False``;
- ConBo bets against the boundary of the grid hull of the set, widened by one
  cell and clamped to ``[1e-6, 1 - 1e-6]``; any predictable choice keeps the
  capital a martingale (derived here), so the choice affects power, not
  validity; the without-replacement boundary bet uses the conditional means
  of the boundary null.

Not implemented: the Kaplan martingale and a growing number of grid points over
time. The sequentially rebalanced portfolio (Appendix B.8) is in
:mod:`uncertis.measurement.design.sequential.betting_rebalanced`.

References:
    [REF-WAUDBY-SMITH-RAMDAS-2024], [EQ-MEAS-PLAN-060], [EQ-MEAS-PLAN-061],
    [EQ-MEAS-PLAN-062], [EQ-MEAS-PLAN-063], [EQ-MEAS-PLAN-064].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import count_at_least as _count
from uncertis.measurement.design.sequential._shared import raw_moments as _raw_moments
from uncertis.measurement.design.sequential.betting import (
    BettingSequence,
    _regularised_moments,
    _truncation,
    _unit_sample,
)
from uncertis.measurement.design.sequential.betting_without_replacement import (
    _candidate_mean,
    _classify,
    _grapa,
    _invert_on_grid,
    _population_size,
    wor_conditional_mean,
)
from uncertis.measurement.design.sequential.confidence_sequences import _open_alpha

__all__ = [
    "BetSpec",
    "ConBoRun",
    "appendix_b_bets",
    "appendix_b_confidence_sequence",
    "appendix_b_log_capital",
    "conbo_confidence_sequence",
    "conbo_log_capital",
    "dkelly_log_capital",
    "gkelly_log_capital",
    "hgkelly_log_capital",
    "lbow_bet",
    "lbow_hindsight_bet",
    "lbow_log_lower_bound",
]

_STRATEGIES = ("agrapa", "grapa", "lbow", "ons")
_CONVENTIONS = ("printed", "ascent")
_METHODS = ("single", "dkelly", "gkelly", "hgkelly")
_ONS_RATE = 2.0 / (2.0 - math.log(3.0))
_BOUNDARY_EPS = 1e-6
_MAX_POINTS = 10_000
_LOG_ZERO = float("-inf")


# ------------------------------------------------------------ specification


@dataclass(frozen=True)
class BetSpec:
    """A bet sequence: the strategy and its settings.

    Args:
        strategy: ``"lbow"`` (equation (47)), ``"ons"`` (Algorithm 1),
            ``"agrapa"`` or ``"grapa"`` (Appendix B.3 and B.2, as in
            :mod:`uncertis.measurement.design.sequential.betting_without_replacement`).
        c: Truncation level in ``(0, 1)``; the bet is clipped to
            ``[-c/(1 - m), c/m]``.
        regularised: Use the estimates of equation (26) in LBOW and aGRAPA
            (otherwise the empirical mean and variance).
        convention: ONS-m only. ``"printed"`` is Algorithm 1 as printed;
            ``"ascent"`` replaces ``z = y/(1 - y lambda)`` and the step
            ``-`` by ``z = y/(1 + y lambda)`` and ``+`` (derived here), the
            gradient ascent of ``log(1 + y lambda)``.
        initial_bet: ONS-m only, the first bet ``lambda_1`` in ``[-1, 1]``
            (printed: 1).

    References:
        [EQ-MEAS-PLAN-060], [EQ-MEAS-PLAN-061],
        [REF-WAUDBY-SMITH-RAMDAS-2024].

    """

    strategy: str = "lbow"
    c: float = 0.75
    regularised: bool = True
    convention: str = "printed"
    initial_bet: float = 1.0

    @_equation("EQ-MEAS-PLAN-060")
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If a field is out of range.

        References:
            [EQ-MEAS-PLAN-060]. No mathematical equation is evaluated.

        """
        if self.strategy not in _STRATEGIES:
            raise ValueError(f"strategy must be one of {_STRATEGIES}")
        if self.convention not in _CONVENTIONS:
            raise ValueError(f"convention must be one of {_CONVENTIONS}")
        _truncation(self.c)
        start = require_finite_real(self.initial_bet, name="initial_bet")
        if not -1.0 <= start <= 1.0:
            raise ValueError("initial_bet must lie in [-1, 1]")


# ------------------------------------------------------------ LBOW


@_equation("EQ-MEAS-PLAN-060")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv:2010.09686, Appendix B.4, Eq. (47)",
    review="locator_checked",
    relation="background",
    note=(
        "Locator read in the archived arXiv copy. Earlier locator: Appendix B.4, "
        "Lemma 3."
    ),
)
def _lbow(mu_hat: float, var_hat: float, m: float, c: float) -> float:
    """Return the truncated LBOW bet of equation (47) from moment estimates.

    Args:
        mu_hat: Estimate of the mean from the previous draws.
        var_hat: Estimate of their variance.
        m: Mean in ``(0, 1)`` the bet is placed against.
        c: Truncation level in ``(0, 1)``.

    Returns:
        ``(mu_hat - m) / (omega |mu_hat - m| + var_hat + (mu_hat - m)^2)``
        clipped to ``[-c/(1 - m), c/m]``, with ``omega = m`` if
        ``mu_hat >= m`` and ``1 - m`` otherwise (zero when the denominator
        vanishes).

    References:
        [EQ-MEAS-PLAN-060], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    gap = mu_hat - m
    omega = m if gap >= 0.0 else 1.0 - m
    denom = omega * abs(gap) + var_hat + gap * gap
    raw = 0.0 if denom == 0.0 else gap / denom
    return max(-c / (1.0 - m), min(c / m, raw))


@_equation("EQ-MEAS-PLAN-060")
def _checked_m(m: float) -> float:
    """Return ``m`` checked to lie strictly between 0 and 1.

    Args:
        m: Candidate mean.

    Returns:
        ``m`` as a float.

    Raises:
        ValueError: If it is not in ``(0, 1)``.

    References:
        [EQ-MEAS-PLAN-060]. No mathematical equation is evaluated.

    """
    mean = require_finite_real(m, name="m")
    if not 0.0 < mean < 1.0:
        raise ValueError("m must lie strictly between 0 and 1")
    return mean


@_source("REF-WAUDBY-SMITH-RAMDAS-2024", where=None, relation="background")
def _checked_previous(previous: Sequence[float]) -> tuple[float, ...]:
    """Return the previous draws as floats in ``[0, 1]`` (possibly none).

    Args:
        previous: Earlier draws.

    Returns:
        The draws as a tuple.

    Raises:
        ValueError: If one lies outside ``[0, 1]``.

    References:
        [REF-WAUDBY-SMITH-RAMDAS-2024]. No mathematical equation is
        evaluated.

    """
    return _unit_sample(previous) if previous else ()


@_equation("EQ-MEAS-PLAN-060")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Appendix B.4, Eq. (47)",
    review="equation_read",
    relation="background",
    note="The displayed expression is the predictable LBOW bet.",
)
@_scientific_method("uncertis.lbow_bet", operation="stats.inference.betting_bet")
def lbow_bet(
    previous: Sequence[float],
    m: float,
    c: float = 0.75,
    *,
    regularised: bool = True,
) -> float:
    """Return the LBOW bet of equation (47) against the mean ``m``.

    ``lambda = clip((mu_hat - m) / (omega |mu_hat - m| + sigma2_hat + (mu_hat
    - m)^2), -c/(1 - m), c/m)`` with ``omega = m`` when ``mu_hat >= m`` and
    ``1 - m`` otherwise (page 41). The estimates are those of equation (26)
    or, with ``regularised=False``, the empirical mean and variance.

    Args:
        previous: ``X_1, ..., X_{t-1}`` in ``[0, 1]`` (possibly empty).
        m: Mean in ``(0, 1)``; for sampling without replacement the
            conditional mean ``m_t`` of equation (33).
        c: Truncation level in ``(0, 1)``.
        regularised: Use the shrunk estimates of equation (26).

    Returns:
        The bet (zero for an empty history when ``regularised`` is false).

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-060], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    cap = _truncation(c)
    mean = _checked_m(m)
    seen = _checked_previous(previous)
    if regularised:
        mus, variances = _regularised_moments((*seen, 0.0))
        return _lbow(mus[-1], variances[-1], mean, cap)
    if not seen:
        return 0.0
    mu_hat, var_hat = _raw_moments(seen)
    return _lbow(mu_hat, var_hat, mean, cap)


@_equation("EQ-MEAS-PLAN-060")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Appendix B.4, after Eq. (46)",
    review="equation_read",
    relation="background",
    note="The passage maximizes the lower bound over a single hindsight bet.",
)
@_scientific_method(
    "uncertis.lbow_hindsight_bet", operation="stats.inference.hindsight_optimal_bet"
)
def lbow_hindsight_bet(observations: Sequence[float], m: float) -> float:
    """Return the hindsight bet ``lambda^L`` printed after equation (46).

    With ``S = sum (X_i - m)`` and ``Q = sum (X_i - m)^2`` it is ``S / (m S
    + Q)`` when ``S >= 0`` and ``S / (-(1 - m) S + Q)`` when ``S <= 0``; it
    maximises the lower bound (45) or (46) and is not predictable.

    Args:
        observations: Draws ``X_1, ..., X_t`` in ``[0, 1]``.
        m: Mean in ``(0, 1)``.

    Returns:
        The hindsight bet (zero when ``S = 0``).

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-060], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    x = _unit_sample(observations)
    mean = _checked_m(m)
    s = math.fsum(v - mean for v in x)
    q = math.fsum((v - mean) ** 2 for v in x)
    denom = m * s + q if s >= 0.0 else -(1.0 - mean) * s + q
    return 0.0 if denom == 0.0 else s / denom


@_equation("EQ-MEAS-PLAN-060")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Appendix B.4, Eqs. (45)-(46)",
    review="equation_read",
    relation="background",
    note=(
        "Gives the two wealth lower bounds used according to the sign of the "
        "centered sum."
    ),
)
@_scientific_method(
    "uncertis.lbow_log_lower_bound",
    operation="stats.inference.bounded_mean_log_lower_bound",
)
def lbow_log_lower_bound(bet: float, observations: Sequence[float], m: float) -> float:
    """Return the lower bound (45) or (46) on ``log prod (1 + lambda (X - m))``.

    For ``lambda >= 0`` (equation (45), ``lambda < 1/m``) the bound is
    ``lambda S + (log(1 - m lambda) + m lambda) Q / m^2``; for ``lambda <= 0``
    (equation (46), ``lambda > -1/(1 - m)``) it is ``lambda S + (log(1 + (1 -
    m) lambda) - (1 - m) lambda) Q / (1 - m)^2``, with ``S = sum (X_i - m)``
    and ``Q = sum (X_i - m)^2``.

    Args:
        bet: Bet in ``(-1/(1 - m), 1/m)``.
        observations: Draws in ``[0, 1]``.
        m: Mean in ``(0, 1)``.

    Returns:
        The lower bound of Lemma 3 summed over the draws.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-060], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    x = _unit_sample(observations)
    mean = _checked_m(m)
    lam = require_finite_real(bet, name="bet")
    if not -1.0 / (1.0 - mean) < lam < 1.0 / mean:
        raise ValueError("bet outside (-1/(1 - m), 1/m)")
    s = math.fsum(v - mean for v in x)
    q = math.fsum((v - mean) ** 2 for v in x)
    if lam >= 0.0:
        return lam * s + (math.log(1.0 - mean * lam) + mean * lam) * q / mean**2
    w = 1.0 - mean
    return lam * s + (math.log(1.0 + w * lam) - w * lam) * q / w**2


# ------------------------------------------------------------ bet series


@_equation("EQ-MEAS-PLAN-061")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="Appendix B.5, Algorithm 1",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
def _ons_series(xs: Sequence[float], ms: Sequence[float], spec: BetSpec) -> list[float]:
    """Return the ONS-m bets ``lambda_1, ..., lambda_{k+1}`` of Algorithm 1.

    ``lambda_1`` is ``spec.initial_bet`` and is not clipped. At step ``t``
    ``y = X_t - m_t``, ``z = y / (1 - y lambda_t)`` (``1 + y lambda_t`` and a
    plus sign in the ``"ascent"`` convention), ``A_t = 1 + sum z_i^2`` and
    ``lambda_{t+1} = clip(lambda_t - 2/(2 - log 3) z / A_t, -c/(1 - m_{t+1}),
    c/m_{t+1})``. A step whose ``m_t`` is not in ``(0, 1)`` leaves the bet
    and ``A`` unchanged.

    Args:
        xs: The draws ``X_1, ..., X_k``.
        ms: The means ``m_1, ..., m_{k+1}`` the bets are placed against.
        spec: The bet specification (``c``, ``convention``, ``initial_bet``).

    Returns:
        The ``k + 1`` bets.

    References:
        [EQ-MEAS-PLAN-061], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    printed = spec.convention == "printed"
    lam = float(spec.initial_bet)
    acc = 1.0
    out = [lam]
    for i, v in enumerate(xs):
        m = ms[i]
        if 0.0 < m < 1.0:
            y = v - m
            z = y / (1.0 - y * lam) if printed else y / (1.0 + y * lam)
            acc += z * z
            step = _ONS_RATE * z / acc
            lam = lam - step if printed else lam + step
        nxt = ms[i + 1]
        if 0.0 < nxt < 1.0:
            lam = max(-spec.c / (1.0 - nxt), min(spec.c / nxt, lam))
        out.append(lam)
    return out


@_equation("EQ-MEAS-PLAN-060")
@_equation("EQ-MEAS-PLAN-061")
@_source("REF-WAUDBY-SMITH-RAMDAS-2024", where=None, relation="background")
def _series_bets(
    xs: Sequence[float], ms: Sequence[float], spec: BetSpec
) -> list[float]:
    """Return the bets ``lambda_1, ..., lambda_{k+1}`` of one strategy.

    The bet at step ``t`` uses only ``X_1, ..., X_{t-1}`` and ``m_t``; it is
    zero when ``m_t`` is not in ``(0, 1)``.

    Args:
        xs: The draws ``X_1, ..., X_k``.
        ms: The means ``m_1, ..., m_{k+1}``.
        spec: The bet specification.

    Returns:
        The ``k + 1`` bets.

    References:
        [EQ-MEAS-PLAN-060], [EQ-MEAS-PLAN-061],
        [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    if spec.strategy == "ons":
        return _ons_series(xs, ms, spec)
    k = len(xs)
    out: list[float] = []
    mus: list[float] = []
    variances: list[float] = []
    if spec.regularised:
        mus, variances = _regularised_moments((*xs, 0.0))
    total = 0.0
    sq = 0.0
    for t in range(1, k + 2):
        m = ms[t - 1]
        lam = 0.0
        if 0.0 < m < 1.0:
            if spec.strategy == "grapa":
                lam = _grapa(tuple(xs[: t - 1]), m, spec.c)
            else:
                lam = _moment_bet(spec, mus, variances, total, sq, t, m)
        out.append(lam)
        if t <= k:
            total += xs[t - 1]
            sq += xs[t - 1] ** 2
    return out


@_equation("EQ-MEAS-PLAN-051")
@_equation("EQ-MEAS-PLAN-060")
def _moment_bet(
    spec: BetSpec,
    mus: Sequence[float],
    variances: Sequence[float],
    total: float,
    sq: float,
    t: int,
    m: float,
) -> float:
    """Return the aGRAPA or LBOW bet at step ``t`` against ``m``.

    Args:
        spec: The bet specification (``"agrapa"`` or ``"lbow"``).
        mus: Predictable means of equation (26), used when regularised.
        variances: Predictable variances of equation (26).
        total: ``X_1 + ... + X_{t-1}``.
        sq: ``X_1^2 + ... + X_{t-1}^2``.
        t: One-based step.
        m: Mean in ``(0, 1)``.

    Returns:
        The truncated bet.

    References:
        [EQ-MEAS-PLAN-060], [EQ-MEAS-PLAN-051].

    """
    if spec.regularised:
        mu_hat, var_hat = mus[t - 1], variances[t - 1]
    elif t > 1:
        mu_hat = total / (t - 1)
        var_hat = max(0.0, sq / (t - 1) - mu_hat * mu_hat)
    else:
        return 0.0
    if spec.strategy == "lbow":
        return _lbow(mu_hat, var_hat, m, spec.c)
    gap = mu_hat - m
    denom = var_hat + gap * gap
    raw = 0.0 if denom == 0.0 else gap / denom
    return max(-spec.c / (1.0 - m), min(spec.c / m, raw))


# ------------------------------------------------------------ trajectories


@_equation("EQ-MEAS-PLAN-050")
@_equation("EQ-MEAS-PLAN-064")
def _trajectory(
    x: tuple[float, ...], m: float, n_pop: int | None
) -> tuple[list[float], list[int]]:
    """Return the null means ``m_t`` and the kind of each step.

    Args:
        x: Draws in ``[0, 1]``.
        m: Candidate mean in ``[0, 1]``.
        n_pop: Population size, or ``None`` for independent draws (``m_t =
            m``).

    Returns:
        ``(ms, kinds)``: ``kinds`` is 0 for a live step, 1 for a pinned
        consistent step (factor one) and 2 once the candidate is impossible
        (the capital is then infinite, derived here as in
        :mod:`uncertis.measurement.design.sequential.betting_without_replacement`).

    References:
        [EQ-MEAS-PLAN-064], [EQ-MEAS-PLAN-050].

    """
    ms: list[float] = []
    kinds: list[int] = []
    total = 0.0
    dead = False
    for t, v in enumerate(x, start=1):
        if dead:
            ms.append(0.0)
            kinds.append(2)
            continue
        raw = m if n_pop is None else wor_conditional_mean(m, total, t, n_pop)
        m_t, impossible, pinned = _classify(raw, v)
        dead = impossible
        kinds.append(2 if impossible else 1 if pinned else 0)
        ms.append(m_t)
        total += v
    return ms, kinds


@_equation("EQ-MEAS-PLAN-064")
def _log_factor(lam: float, v: float, m: float) -> float:
    """Return ``log(1 + lam (v - m))``, minus infinity at a zero factor.

    Args:
        lam: Bet.
        v: Draw.
        m: Null mean.

    Returns:
        The log of the factor, with a factor at or below rounding noise of
        zero mapped to minus infinity.

    References:
        [EQ-MEAS-PLAN-064]. The factor of the capital process.

    """
    factor = 1.0 + lam * (v - m)
    return math.log(factor) if factor > 0.0 else _LOG_ZERO


@_equation("EQ-MEAS-PLAN-050")
@_equation("EQ-MEAS-PLAN-064")
def _paths(
    x: tuple[float, ...],
    ms: Sequence[float],
    kinds: Sequence[int],
    series: Sequence[Sequence[float]],
) -> list[list[float]]:
    """Return the log capital path of each bet series.

    Args:
        x: Draws.
        ms: Null means per step.
        kinds: Step kinds from :func:`_trajectory`.
        series: One bet sequence per path, each of length ``n``.

    Returns:
        One list per series; infinite once the candidate is impossible.

    References:
        [EQ-MEAS-PLAN-064], [EQ-MEAS-PLAN-050].

    """
    out: list[list[float]] = []
    for bets in series:
        path: list[float] = []
        log_k = 0.0
        for v, m, kind, lam in zip(x, ms, kinds, bets, strict=True):
            if kind == 2:
                path.append(math.inf)
                continue
            if kind == 0:
                log_k += _log_factor(lam, v, m)
            path.append(log_k)
        out.append(path)
    return out


@_equation("EQ-MEAS-PLAN-062")
def _log_mix(
    paths: Sequence[Sequence[float]], log_weights: Sequence[float]
) -> list[float]:
    """Return the log of the weighted average of capital paths.

    Args:
        paths: Log capital paths of equal length.
        log_weights: The log weights (summing to one after exponentiation).

    Returns:
        ``log sum_d w_d exp(path_d[t])`` at each ``t``; infinite if any path
        is infinite.

    References:
        [EQ-MEAS-PLAN-062]. The mixture of test martingales.

    """
    out: list[float] = []
    for t in range(len(paths[0])):
        terms = [p[t] + w for p, w in zip(paths, log_weights, strict=True)]
        top = max(terms)
        if top == math.inf:
            out.append(math.inf)
        elif top == _LOG_ZERO:
            out.append(_LOG_ZERO)
        else:
            out.append(top + math.log(math.fsum(math.exp(v - top) for v in terms)))
    return out


# ------------------------------------------------------------ single bets


@_equation("EQ-MEAS-PLAN-064")
def _setup(
    observations: Sequence[float], population_size: int | None
) -> tuple[tuple[float, ...], int | None]:
    """Return the draws and the checked population size.

    Args:
        observations: Draws in ``[0, 1]``.
        population_size: Population size ``N`` or ``None``.

    Returns:
        The draws and ``N`` (or ``None``).

    Raises:
        ValueError: If a draw is out of range or ``N`` is too small.

    References:
        [EQ-MEAS-PLAN-064]. No mathematical equation is evaluated.

    """
    x = _unit_sample(observations)
    if population_size is None:
        return x, None
    return x, _population_size(population_size, len(x))


@_equation("EQ-MEAS-PLAN-060")
@_equation("EQ-MEAS-PLAN-061")
@_equation("EQ-MEAS-PLAN-064")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Appendices B.1-B.4",
    review="locator_checked",
    relation="background",
    note=(
        "The supported bet rules use the plug-in, GRAPA, aGRAPA and LBOW "
        "strategies in those passages."
    ),
)
@_scientific_method(
    "uncertis.appendix_b_bets", operation="stats.inference.betting_bet_sequence"
)
def appendix_b_bets(
    observations: Sequence[float],
    m: float,
    spec: BetSpec | None = None,
    *,
    population_size: int | None = None,
) -> tuple[float, ...]:
    """Return the predictable bets ``lambda_t(m)`` of one strategy.

    Args:
        observations: Draws ``X_1, ..., X_n`` in ``[0, 1]``, in time order.
        m: Candidate mean in ``[0, 1]``.
        spec: The bet specification (default LBOW with ``c = 3/4``).
        population_size: Population size ``N`` for sampling without
            replacement (``m`` is then replaced by ``m_t`` of equation (33)),
            or ``None``.

    Returns:
        The bet at each draw; zero when ``m_t`` is pinned at 0 or 1 or the
        candidate is already impossible.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-060], [EQ-MEAS-PLAN-061], [EQ-MEAS-PLAN-064],
        [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    rule = BetSpec() if spec is None else spec
    x, n_pop = _setup(observations, population_size)
    ms, kinds = _trajectory(x, _candidate_mean(m), n_pop)
    bets = _series_bets(x[:-1], ms, rule)
    return tuple(0.0 if k != 0 else lam for lam, k in zip(bets, kinds, strict=True))


@_equation("EQ-MEAS-PLAN-060")
@_equation("EQ-MEAS-PLAN-061")
@_equation("EQ-MEAS-PLAN-064")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Section 4.1 and Appendices B.1-B.4",
    review="locator_checked",
    relation="background",
    note=(
        "Combines published predictable bet rules with the product capital "
        "update."
    ),
)
@_scientific_method(
    "uncertis.appendix_b_log_capital",
    operation="stats.inference.log_test_supermartingale",
)
def appendix_b_log_capital(
    observations: Sequence[float],
    m: float,
    spec: BetSpec | None = None,
    *,
    population_size: int | None = None,
) -> tuple[float, ...]:
    """Return ``log K_t(m)`` for one strategy of Appendix B.

    ``K_t(m) = prod_{i<=t} (1 + lambda_i (X_i - m_i))`` with ``m_i = m`` (or
    the conditional mean of equation (33) without replacement). When ``m`` is
    the mean it is a nonnegative martingale for every predictable bet in
    ``(-1/(1 - m_i), 1/m_i)``.

    Args:
        observations: Draws in ``[0, 1]``, in time order.
        m: Candidate mean in ``[0, 1]``.
        spec: The bet specification (default LBOW with ``c = 3/4``).
        population_size: Population size ``N`` or ``None``.

    Returns:
        The log capital after each draw (infinite once the candidate is
        impossible).

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-060], [EQ-MEAS-PLAN-061], [EQ-MEAS-PLAN-064],
        [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    rule = BetSpec() if spec is None else spec
    x, n_pop = _setup(observations, population_size)
    return tuple(_single_path(x, _candidate_mean(m), n_pop, rule))


@_equation("EQ-MEAS-PLAN-064")
def _single_path(
    x: tuple[float, ...], m: float, n_pop: int | None, spec: BetSpec
) -> list[float]:
    """Return the log capital path of one strategy at one candidate.

    Args:
        x: Draws.
        m: Candidate mean in ``[0, 1]``.
        n_pop: Population size or ``None``.
        spec: The bet specification.

    Returns:
        The log capital after each draw.

    References:
        [EQ-MEAS-PLAN-064].

    """
    ms, kinds = _trajectory(x, m, n_pop)
    bets = _series_bets(x[:-1], ms, spec)
    return _paths(x, ms, kinds, [bets])[0]


# ------------------------------------------------------------ Kelly mixtures


@_equation("EQ-MEAS-PLAN-062")
def _mixture_specs(specs: Sequence[BetSpec]) -> tuple[BetSpec, ...]:
    """Return the bet specifications of a mixture, at least one.

    Args:
        specs: Candidate specifications.

    Returns:
        The specifications as a tuple.

    Raises:
        ValueError: If there is none or one is not a ``BetSpec``.

    References:
        [EQ-MEAS-PLAN-062]. No mathematical equation is evaluated.

    """
    out = tuple(specs)
    if not out or any(not isinstance(s, BetSpec) for s in out):
        raise ValueError("specs must be a non-empty sequence of BetSpec")
    return out


@_equation("EQ-MEAS-PLAN-062")
def _dkelly_path(
    x: tuple[float, ...],
    m: float,
    n_pop: int | None,
    specs: tuple[BetSpec, ...],
) -> list[float]:
    """Return the log dKelly capital path at one candidate.

    Args:
        x: Draws.
        m: Candidate mean in ``[0, 1]``.
        n_pop: Population size or ``None``.
        specs: The strategies averaged.

    Returns:
        The log of the equal average of the capital processes.

    References:
        [EQ-MEAS-PLAN-062].

    """
    ms, kinds = _trajectory(x, m, n_pop)
    series = [_series_bets(x[:-1], ms, s) for s in specs]
    paths = _paths(x, ms, kinds, series)
    return _log_mix(paths, [-math.log(len(paths))] * len(paths))


@_equation("EQ-MEAS-PLAN-062")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Appendix B.6, Diversified Kelly betting",
    review="equation_read",
    relation="background",
    note=(
        "Diversifies by arithmetic averaging of separately funded strategy "
        "capitals."
    ),
)
@_scientific_method(
    "uncertis.dkelly_log_capital", operation="stats.inference.betting_capital_process"
)
def dkelly_log_capital(
    observations: Sequence[float],
    m: float,
    specs: Sequence[BetSpec],
    *,
    population_size: int | None = None,
) -> tuple[float, ...]:
    """Return ``log K_t^dKelly(m)``, the equal average of ``D`` capitals.

    ``K_t^dKelly(m) = (1/D) sum_d prod_i (1 + lambda_i^d (X_i - m))`` (page
    42); an average of test martingales is a test martingale, and by Jensen's
    inequality its logarithm exceeds the average of the logarithms.

    Args:
        observations: Draws in ``[0, 1]``.
        m: Candidate mean in ``[0, 1]``.
        specs: The ``D >= 1`` bet strategies averaged.
        population_size: Population size ``N`` or ``None``.

    Returns:
        The log capital after each draw.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-062], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    rules = _mixture_specs(specs)
    x, n_pop = _setup(observations, population_size)
    return tuple(_dkelly_path(x, _candidate_mean(m), n_pop, rules))


@_equation("EQ-MEAS-PLAN-062")
def _points(value: int, minimum: int) -> int:
    """Return the number of Kelly grid points checked against its bounds.

    Args:
        value: Candidate count.
        minimum: Smallest allowed count.

    Returns:
        The count.

    Raises:
        ValueError: If it is below ``minimum`` or above 10000.

    References:
        [EQ-MEAS-PLAN-062]. No mathematical equation is evaluated.

    """
    g = _count(value, "kelly_points", minimum)
    if g > _MAX_POINTS:
        raise ValueError("kelly_points must not exceed 10000")
    return g


@_equation("EQ-MEAS-PLAN-062")
def _gkelly_series(
    ms: Sequence[float], kinds: Sequence[int], g: int
) -> list[list[float]]:
    """Return the ``G`` constant-fraction bet sequences of gKelly.

    Args:
        ms: Null means per step.
        kinds: Step kinds.
        g: Number of grid points, at least 2.

    Returns:
        ``G`` sequences with ``lambda^g_t = lo_t + (hi_t - lo_t)(g - 1)/(G -
        1)``, ``lo_t = -1/(1 - m_t)`` and ``hi_t = 1/m_t``; zero on steps that
        are not live.

    References:
        [EQ-MEAS-PLAN-062].

    """
    out: list[list[float]] = []
    for j in range(g):
        frac = j / (g - 1)
        row = []
        for m, kind in zip(ms, kinds, strict=True):
            if kind == 0:
                lo = -1.0 / (1.0 - m)
                row.append(lo + (1.0 / m - lo) * frac)
            else:
                row.append(0.0)
        out.append(row)
    return out


@_equation("EQ-MEAS-PLAN-062")
def _gkelly_path(
    x: tuple[float, ...], m: float, n_pop: int | None, g: int
) -> list[float]:
    """Return the log gKelly capital path at one candidate.

    Args:
        x: Draws.
        m: Candidate mean in ``[0, 1]``.
        n_pop: Population size or ``None``.
        g: Number of grid points.

    Returns:
        The log of the equal average over the grid of constant bets.

    References:
        [EQ-MEAS-PLAN-062].

    """
    ms, kinds = _trajectory(x, m, n_pop)
    paths = _paths(x, ms, kinds, _gkelly_series(ms, kinds, g))
    return _log_mix(paths, [-math.log(g)] * g)


@_equation("EQ-MEAS-PLAN-062")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Appendix B.6, Grid Kelly betting",
    review="equation_read",
    relation="background",
    note="The fixed grid of bets supplies the wealth paths averaged by gKelly.",
)
@_scientific_method(
    "uncertis.gkelly_log_capital", operation="stats.inference.betting_capital_process"
)
def gkelly_log_capital(
    observations: Sequence[float],
    m: float,
    kelly_points: int = 20,
    *,
    population_size: int | None = None,
) -> tuple[float, ...]:
    """Return ``log K_t^gKelly(m)``, the mean capital over a grid of bets.

    ``K_t^gKelly(m) = (1/G) sum_g prod_i (1 + lambda^g (X_i - m))`` with the
    ``G`` evenly spaced points ``lambda^g`` of ``[-1/(1 - m), 1/m]`` (page
    43; both end points are included here, the paper does not say). Without
    replacement the grid is laid over ``[-1/(1 - m_t), 1/m_t]`` at each step
    (derived here from Remark 4).

    Args:
        observations: Draws in ``[0, 1]``.
        m: Candidate mean in ``[0, 1]``.
        kelly_points: Number ``G >= 2`` of grid points.
        population_size: Population size ``N`` or ``None``.

    Returns:
        The log capital after each draw.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-062], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    g = _points(kelly_points, 2)
    x, n_pop = _setup(observations, population_size)
    return tuple(_gkelly_path(x, _candidate_mean(m), n_pop, g))


@_equation("EQ-MEAS-PLAN-062")
def _hgkelly_path(
    x: tuple[float, ...], m: float, n_pop: int | None, g: int, theta: float
) -> list[float]:
    """Return the log hedged grid Kelly capital path at one candidate.

    Args:
        x: Draws.
        m: Candidate mean in ``[0, 1]``.
        n_pop: Population size or ``None``.
        g: Number of grid points per side.
        theta: Capital split in ``[0, 1]``.

    Returns:
        ``log( theta/G sum_g prod (1 + lambda^{g+}(X - m)) + (1 - theta)/G
        sum_g prod (1 + lambda^{g-}(X - m)) )`` with ``m lambda^{g+} = g/G``
        and ``(1 - m) lambda^{g-} = -g/G``.

    References:
        [EQ-MEAS-PLAN-062].

    """
    ms, kinds = _trajectory(x, m, n_pop)
    series: list[list[float]] = []
    log_w: list[float] = []
    sides = ((1.0, theta), (-1.0, 1.0 - theta))
    for sign, weight in sides:
        if weight <= 0.0:
            continue
        for j in range(1, g + 1):
            frac = j / g
            row = []
            for mt, kind in zip(ms, kinds, strict=True):
                if kind != 0:
                    row.append(0.0)
                elif sign > 0.0:
                    row.append(frac / mt)
                else:
                    row.append(-frac / (1.0 - mt))
            series.append(row)
            log_w.append(math.log(weight / g))
    return _log_mix(_paths(x, ms, kinds, series), log_w)


@_equation("EQ-MEAS-PLAN-062")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Appendix B.6, Hedged gKelly",
    review="equation_read",
    relation="background",
    note="Separate positive and negative grids are combined through the hedge.",
)
@_scientific_method(
    "uncertis.hgkelly_log_capital", operation="stats.inference.betting_capital_process"
)
def hgkelly_log_capital(
    observations: Sequence[float],
    m: float,
    kelly_points: int = 20,
    theta: float = 0.5,
    *,
    population_size: int | None = None,
) -> tuple[float, ...]:
    """Return ``log K_t^hgKelly(m)``, the hedged grid Kelly capital.

    ``K_t^hgKelly(m) = (theta/G) sum_g prod (1 + lambda^{g+} (X_i - m)) +
    ((1 - theta)/G) sum_g prod (1 + lambda^{g-} (X_i - m))`` with ``lambda^{g+}``
    on ``[0, 1/m]`` and ``lambda^{g-}`` on ``[-1/(1 - m), 0]`` (page 43). The
    grid used is ``m lambda^{g+} = g/G`` and ``(1 - m) lambda^{g-} = -g/G``
    for ``g = 1, ..., G`` (the proof in A.7 allows ``g = 0, ..., G``). For
    independent draws it is convex in ``m`` (Proposition 5), so its
    sublevel sets are intervals.

    Args:
        observations: Draws in ``[0, 1]``.
        m: Candidate mean in ``[0, 1]``.
        kelly_points: Number ``G >= 1`` of grid points per side.
        theta: Capital split in ``[0, 1]`` (the paper suggests 1/2).
        population_size: Population size ``N`` or ``None``.

    Returns:
        The log capital after each draw.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-062], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    g = _points(kelly_points, 1)
    split = _theta(theta, closed=True)
    x, n_pop = _setup(observations, population_size)
    return tuple(_hgkelly_path(x, _candidate_mean(m), n_pop, g, split))


@_equation("EQ-MEAS-PLAN-062")
def _theta(value: float, *, closed: bool) -> float:
    """Return the capital split checked against its range.

    Args:
        value: Candidate split.
        closed: Allow ``[0, 1]`` (hgKelly) instead of ``(0, 1)`` (ConBo).

    Returns:
        The split.

    Raises:
        ValueError: If it is out of range.

    References:
        [EQ-MEAS-PLAN-062]. No mathematical equation is evaluated.

    """
    theta = require_finite_real(value, name="theta")
    low_ok = theta >= 0.0 if closed else theta > 0.0
    high_ok = theta <= 1.0 if closed else theta < 1.0
    if not (low_ok and high_ok):
        raise ValueError("theta must lie in [0, 1]" if closed else "theta in (0, 1)")
    return theta


# ------------------------------------------------------------ ConBo


@dataclass(frozen=True)
class ConBoRun:
    """The paths of the ConBo capital process (Algorithm 2).

    Args:
        lower: ``l_t``, the lower end of the widened grid hull of the set
            ``B_t``, after each draw (not intersected over time).
        upper: ``u_t``, the upper end.
        lower_bets: ``lambda_t^G(l_{t-1})`` before the truncation at the
            candidate, one per draw.
        upper_bets: ``lambda_t^G(u_{t-1})``.
        candidates: The candidate means whose capital is stored.
        log_plus: ``log K_t^{CB+}`` of each candidate after each draw.
        log_minus: ``log K_t^{CB-}``.
        log_capital: ``log max(theta K^{CB+}, (1 - theta) K^{CB-})``.

    References:
        [EQ-MEAS-PLAN-063].

    """

    lower: tuple[float, ...]
    upper: tuple[float, ...]
    lower_bets: tuple[float, ...]
    upper_bets: tuple[float, ...]
    candidates: tuple[float, ...]
    log_plus: tuple[tuple[float, ...], ...]
    log_minus: tuple[tuple[float, ...], ...]
    log_capital: tuple[tuple[float, ...], ...]


@_equation("EQ-MEAS-PLAN-063")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="Appendix B.7, Algorithm 2, Corollaries 1 and 2",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
def _boundary_bet(
    prefix: tuple[float, ...],
    sums: Sequence[float],
    boundary: float,
    n_pop: int | None,
    spec: BetSpec,
) -> float:
    """Return the bet ``lambda_t^G`` against a confidence boundary.

    Args:
        prefix: ``X_1, ..., X_{t-1}``.
        sums: Prefix sums ``S_0, ..., S_{t-1}``.
        boundary: ``l_{t-1}`` or ``u_{t-1}``, clamped to ``[1e-6, 1 - 1e-6]``.
        n_pop: Population size or ``None``.
        spec: The strategy ``G``.

    Returns:
        The bet at step ``t`` against the boundary null; with a population
        the null means are the conditional means of the boundary, clamped
        to ``[1e-6, 1 - 1e-6]`` so that a boundary the draws already
        contradict still gets a bet (derived here from Corollary 2).

    References:
        [EQ-MEAS-PLAN-063], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    b = min(max(boundary, _BOUNDARY_EPS), 1.0 - _BOUNDARY_EPS)
    k = len(prefix)
    if n_pop is None:
        ms = [b] * (k + 1)
    else:
        ms = [
            min(
                max(wor_conditional_mean(b, sums[i], i + 1, n_pop), _BOUNDARY_EPS),
                1.0 - _BOUNDARY_EPS,
            )
            for i in range(k + 1)
        ]
    return _series_bets(prefix, ms, spec)[-1]


@_equation("EQ-MEAS-PLAN-063")
def _hull(values: Sequence[float], grid: int, threshold: float) -> tuple[float, float]:
    """Return the widened grid hull of the candidates below a threshold.

    Args:
        values: Log capital at the grid points ``j / grid``.
        grid: Number of cells.
        threshold: ``log(1/alpha)``.

    Returns:
        ``(lower, upper)``: the passing points widened by one cell, or the
        cell around the smallest value when none passes.

    References:
        [EQ-MEAS-PLAN-063].

    """
    passing = [j for j, v in enumerate(values) if v < threshold]
    if passing:
        a, b = passing[0], passing[-1]
    else:
        a = b = min(range(len(values)), key=lambda j: values[j])
    return max(0.0, (a - 1) / grid), min(1.0, (b + 1) / grid)


@_equation("EQ-MEAS-PLAN-063")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Appendix B.7, Algorithm 2",
    review="equation_read",
    relation="background",
    note=(
        "The algorithm updates positive and negative boundary-based wealth "
        "paths."
    ),
)
@_scientific_method(
    "uncertis.conbo_log_capital",
    operation="stats.inference.bounded_mean_betting_process",
)
def conbo_log_capital(
    observations: Sequence[float],
    alpha: float = 0.05,
    spec: BetSpec | None = None,
    *,
    candidates: Sequence[float] = (),
    theta: float = 0.5,
    population_size: int | None = None,
    grid_size: int = 200,
) -> ConBoRun:
    """Run the ConBo scheme of Algorithm 2 and return its paths.

    At step ``t`` the bets ``lambda^{CB+} = max(lambda_t^G(l_{t-1}), 0) ^
    c/m`` and ``lambda^{CB-} = |min(lambda_t^G(u_{t-1}), 0)| ^ c/(1 - m)`` (``^``
    the minimum) update ``K^{CB+} <- (1 + lambda^{CB+}(X_t - m)) K^{CB+}`` and
    ``K^{CB-} <- (1 - lambda^{CB-}(X_t - m)) K^{CB-}``; the capital is ``K =
    max(theta K^{CB+}, (1 - theta) K^{CB-})``, the set ``B_t = {m : K_t(m) <
    1/alpha}`` is found on the grid ``j / grid_size`` (widened by one cell),
    and ``l_t, u_t`` are its ends. Both products are nonnegative martingales
    at the mean (the bets are predictable and in range), so ``B_t`` is a
    confidence sequence (Corollary 1). Without replacement ``m`` is replaced
    by ``m_t`` of equation (33) (Corollary 2).

    Args:
        observations: Draws in ``[0, 1]``, in time order.
        alpha: Level in ``(0, 1)``.
        spec: The strategy ``G`` (default LBOW); ``c`` also truncates the
            ConBo bets.
        candidates: Extra candidate means whose capital paths are returned.
        theta: Capital split in ``(0, 1)``.
        population_size: Population size ``N`` or ``None``.
        grid_size: Number of grid cells, between 2 and 100000.

    Returns:
        The boundaries, the boundary bets and the capital paths.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-063], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    rule = BetSpec() if spec is None else spec
    x, n_pop = _setup(observations, population_size)
    level = _open_alpha(alpha)
    split = _theta(theta, closed=False)
    g = _count(grid_size, "grid_size", 2)
    if g > 100_000:
        raise ValueError("grid_size must not exceed 100000")
    extra = tuple(_candidate_mean(m) for m in candidates)
    points = [j / g for j in range(g + 1)]
    everyone = points + list(extra)
    trajectories = [_trajectory(x, m, n_pop) for m in everyone]
    n = len(x)
    plus = [[0.0] * n for _ in everyone]
    minus = [[0.0] * n for _ in everyone]
    sums = [0.0]
    for v in x:
        sums.append(sums[-1] + v)
    threshold = math.log(1.0 / level)
    log_theta = math.log(split)
    log_rest = math.log1p(-split)
    lows: list[float] = []
    ups: list[float] = []
    low_bets: list[float] = []
    up_bets: list[float] = []
    acc_plus = [0.0] * len(everyone)
    acc_minus = [0.0] * len(everyone)
    dead = [False] * len(everyone)
    l_prev, u_prev = 0.0, 1.0
    for t in range(1, n + 1):
        prefix = x[: t - 1]
        bl = _boundary_bet(prefix, sums, l_prev, n_pop, rule)
        bu = _boundary_bet(prefix, sums, u_prev, n_pop, rule)
        low_bets.append(bl)
        up_bets.append(bu)
        for i, (ms, kinds) in enumerate(trajectories):
            kind = kinds[t - 1]
            if kind == 2:
                dead[i] = True
            elif kind == 0:
                m_t = ms[t - 1]
                lam_p = min(max(bl, 0.0), rule.c / m_t)
                lam_m = min(abs(min(bu, 0.0)), rule.c / (1.0 - m_t))
                acc_plus[i] += _log_factor(lam_p, x[t - 1], m_t)
                acc_minus[i] += _log_factor(-lam_m, x[t - 1], m_t)
            plus[i][t - 1] = math.inf if dead[i] else acc_plus[i]
            minus[i][t - 1] = math.inf if dead[i] else acc_minus[i]
        grid_values = [
            max(log_theta + plus[i][t - 1], log_rest + minus[i][t - 1])
            for i in range(g + 1)
        ]
        l_prev, u_prev = _hull(grid_values, g, threshold)
        lows.append(l_prev)
        ups.append(u_prev)
    capital = tuple(
        tuple(
            max(log_theta + p, log_rest + q)
            for p, q in zip(plus[i], minus[i], strict=True)
        )
        for i in range(len(everyone))
    )
    keep = slice(g + 1, None)
    return ConBoRun(
        tuple(lows),
        tuple(ups),
        tuple(low_bets),
        tuple(up_bets),
        extra,
        tuple(tuple(p) for p in plus[keep]),
        tuple(tuple(q) for q in minus[keep]),
        capital[keep],
    )


@_equation("EQ-MEAS-PLAN-063")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Appendix B.7, Corollaries 1-2",
    review="equation_read",
    relation="background",
    note="Covers ConBo confidence sequences with and without replacement.",
)
@_scientific_method(
    "uncertis.conbo_confidence_sequence",
    operation="stats.inference.confidence_sequence",
)
def conbo_confidence_sequence(
    observations: Sequence[float],
    alpha: float = 0.05,
    spec: BetSpec | None = None,
    *,
    theta: float = 0.5,
    population_size: int | None = None,
    grid_size: int = 200,
    running_intersection: bool = True,
) -> BettingSequence:
    """Return the ConBo confidence sequence of Corollaries 1 and 2.

    Args:
        observations: Draws in ``[0, 1]``, in time order.
        alpha: Level in ``(0, 1)``.
        spec: The strategy ``G`` (default LBOW).
        theta: Capital split in ``(0, 1)``.
        population_size: Population size ``N`` or ``None``.
        grid_size: Number of grid cells.
        running_intersection: Intersect the sets over time (also a
            confidence sequence, Corollary 1).

    Returns:
        The confidence sequence; ``bets`` holds ``lambda_t^G(l_{t-1})``.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-063], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    run = conbo_log_capital(
        observations,
        alpha,
        spec,
        theta=theta,
        population_size=population_size,
        grid_size=grid_size,
    )
    lows: list[float] = []
    ups: list[float] = []
    lo_run, up_run = 0.0, 1.0
    for lo, up in zip(run.lower, run.upper, strict=True):
        if running_intersection:
            lo_run, up_run = max(lo_run, lo), min(up_run, up)
            lo, up = lo_run, up_run
        lows.append(lo)
        ups.append(up)
    name = "conbo" if population_size is None else "conbo-wor"
    return BettingSequence(
        name,
        _open_alpha(alpha),
        tuple(lows),
        tuple(ups),
        run.lower_bets,
        grid_size,
        running_intersection,
    )


# ------------------------------------------------------------ inversion


@_equation("EQ-MEAS-PLAN-062")
@_equation("EQ-MEAS-PLAN-064")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Section 2.2 and Appendices B.1-B.4",
    review="locator_checked",
    relation="background",
    note=(
        "Bet strategies are used with inversion of the capital threshold to "
        "generate a sequence."
    ),
)
@_scientific_method(
    "uncertis.appendix_b_confidence_sequence",
    operation="stats.inference.confidence_sequence",
)
def appendix_b_confidence_sequence(
    observations: Sequence[float],
    alpha: float = 0.05,
    method: str = "single",
    *,
    spec: BetSpec | None = None,
    specs: Sequence[BetSpec] | None = None,
    kelly_points: int = 20,
    theta: float = 0.5,
    population_size: int | None = None,
    grid_size: int = 400,
    running_intersection: bool = True,
) -> BettingSequence:
    """Return the confidence sequence ``{m : K_t(m) < 1/alpha}`` of a bet.

    The capital is that of a single strategy (``"single"``), of dKelly over
    ``specs`` (``"dkelly"``, default LBOW, ONS-m and aGRAPA), of gKelly
    (``"gkelly"``) or of hedged gKelly (``"hgkelly"``). By Ville's inequality
    the set covers the mean at all times with probability at least ``1 -
    alpha``. It is found on the grid ``m_j = j / grid_size`` and the hull of
    the passing points, widened by one cell on each side, is reported, as in
    :func:`uncertis.measurement.design.wor_confidence_sequence`; only hgKelly is
    guaranteed to be an interval (Proposition 5).

    Args:
        observations: Draws in ``[0, 1]``, in time order.
        alpha: Level in ``(0, 1)``.
        method: ``"single"``, ``"dkelly"``, ``"gkelly"`` or ``"hgkelly"``.
        spec: The strategy for ``"single"`` (default LBOW).
        specs: The strategies for ``"dkelly"``.
        kelly_points: ``G`` of gKelly and hgKelly.
        theta: Capital split of hgKelly.
        population_size: Population size ``N`` or ``None``.
        grid_size: Number of grid cells, between 2 and 100000.
        running_intersection: Intersect the sets over time.

    Returns:
        The confidence sequence; ``bets`` is empty.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-062], [EQ-MEAS-PLAN-064],
        [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}")
    x, n_pop = _setup(observations, population_size)
    level = _open_alpha(alpha)
    g = _count(grid_size, "grid_size", 2)
    if g > 100_000:
        raise ValueError("grid_size must not exceed 100000")
    rule = BetSpec() if spec is None else spec
    mix = _mixture_specs(
        specs
        if specs is not None
        else (BetSpec("lbow"), BetSpec("ons"), BetSpec("agrapa"))
    )
    count = _points(kelly_points, 2 if method == "gkelly" else 1)
    split = _theta(theta, closed=True)

    def log_path(point: float) -> list[float]:
        """Return the log capital path of one grid point.

        Args:
            point: Candidate mean.

        Returns:
            The log capital after each draw.

        References:
            [EQ-MEAS-PLAN-062], [EQ-MEAS-PLAN-064].

        """
        if method == "single":
            return _single_path(x, point, n_pop, rule)
        if method == "dkelly":
            return _dkelly_path(x, point, n_pop, mix)
        if method == "gkelly":
            return _gkelly_path(x, point, n_pop, count)
        return _hgkelly_path(x, point, n_pop, count, split)

    lows, ups = _invert_on_grid(
        [j / g for j in range(g + 1)], g, len(x), level, running_intersection, log_path
    )
    return BettingSequence(method, level, lows, ups, (), g, running_intersection)
