"""Betting confidence sequences when sampling without replacement.

Section 5 of [REF-WAUDBY-SMITH-RAMDAS-2024] tests the mean ``m`` of a fixed
finite population ``x_1, ..., x_N`` in ``[0, 1]`` that is revealed one
element at a time in uniformly random order:

- **the without-replacement capital process** (equations (32) to (34),
  Proposition 4): with ``m_t = (N m - sum_{i<t} X_i) / (N - t + 1)`` the
  conditional mean of the unseen elements under the null, ``K_t(m) =
  prod (1 + lambda_i (X_i - m_i))`` is a nonnegative martingale for every
  predictable bet with ``lambda_i`` in ``(-1/(1 - m_i), 1/m_i)``
  [EQ-MEAS-PLAN-050];
- **the GRAPA and approximate GRAPA bets** of Appendix B.2 and B.3
  (equations (42) and the printed ``lambda^aGRAPA``), with the remark that
  any bet of Appendix B is adapted to sampling without replacement by
  putting ``m_t`` in place of ``m`` [EQ-MEAS-PLAN-051];
- **the hedged capital confidence sequence** of Theorem 4,
  ``{m : K_t^{+-}(m) < 1/alpha}``, with the recommended plug-in bets
  [EQ-MEAS-PLAN-052].

The paper does not print the without-replacement versions of GRAPA and
aGRAPA; they are formed here as Remark 4 describes (``m`` replaced by
``m_t`` in the bet and in its truncation). A candidate mean for which some
``m_t`` leaves ``[0, 1]``, or for which an observation contradicts a pinned
``m_t`` (0 or 1), cannot be the mean of any list in ``[0, 1]`` that produced
the data, so its capital is taken as infinite (derived here); such a
candidate is rejected at once, which is consistent with the null being
impossible.

Not implemented: the Kaplan martingale (equation (31)), the Hoeffding and
empirical-Bernstein supermartingales of equations (29) and (30), and the fixed-time
interval's exact minimiser. The LBOW, ONS-m, dKelly and ConBo bets are in
:mod:`uncertis.measurement.design.sequential.betting_variants`. GRAPA is solved by
bisection (``O(t log)`` per bet), so a grid confidence sequence with GRAPA costs
``O(n^2 g)``.

References:
    [REF-WAUDBY-SMITH-RAMDAS-2024], [EQ-MEAS-PLAN-050], [EQ-MEAS-PLAN-051],
    [EQ-MEAS-PLAN-052].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import count_at_least as _count
from uncertis.measurement.design.sequential._shared import raw_moments as _raw_moments
from uncertis.measurement.design.sequential.betting import (
    BettingSequence,
    _plugin_bets,
    _regularised_moments,
    _truncation,
    _unit_sample,
)
from uncertis.measurement.design.sequential.confidence_sequences import _open_alpha

__all__ = [
    "agrapa_bet",
    "grapa_bet",
    "wor_bets",
    "wor_conditional_mean",
    "wor_confidence_sequence",
    "wor_hedged_confidence_sequence",
    "wor_hedged_log_capital",
    "wor_log_capital",
    "wor_log_capital_from_bets",
]

_MAX_GRID = 100_000
_EDGE = 1e-12
_STRATEGIES = ("agrapa", "grapa")
_BISECTION_STEPS = 200


# ------------------------------------------------------------ validation


@_equation("EQ-MEAS-PLAN-050")
def _population_size(value: int, observed: int) -> int:
    """Return the population size ``N`` checked against the sample size.

    Args:
        value: Candidate population size.
        observed: Number of observations drawn.

    Returns:
        ``N``.

    Raises:
        ValueError: If ``N < 2`` or ``N`` is smaller than the sample.

    References:
        [EQ-MEAS-PLAN-050]. No mathematical equation is evaluated.

    """
    size = _count(value, "population_size", 2)
    if observed > size:
        raise ValueError("more observations than the population holds")
    return size


@_equation("EQ-MEAS-PLAN-050")
def _candidate_mean(m: float) -> float:
    """Return the candidate mean checked to lie in ``[0, 1]``.

    Args:
        m: Candidate population mean.

    Returns:
        ``m`` as a float.

    Raises:
        ValueError: If it is not in ``[0, 1]``.

    References:
        [EQ-MEAS-PLAN-050]. No mathematical equation is evaluated.

    """
    mean = require_finite_real(m, name="m")
    if not 0.0 <= mean <= 1.0:
        raise ValueError("m must lie in [0, 1]")
    return mean


@_equation("EQ-MEAS-PLAN-051")
def _strategy(name: str) -> str:
    """Return the bet strategy name checked against the known ones.

    Args:
        name: ``"agrapa"`` or ``"grapa"``.

    Returns:
        The name.

    Raises:
        ValueError: If the name is unknown.

    References:
        [EQ-MEAS-PLAN-051]. No mathematical equation is evaluated.

    """
    if name not in _STRATEGIES:
        raise ValueError(f"strategy must be one of {_STRATEGIES}")
    return name


# ------------------------------------------------------------ the mean m_t


@_equation("EQ-MEAS-PLAN-050")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Section 5.2, Eq. (33)",
    review="equation_read",
    relation="background",
    note=(
        "Conditional mean equals the implied residual population total divided "
        "by remaining size."
    ),
)
@_scientific_method(
    "uncertis.wor_conditional_mean",
    operation="stats.inference.without_replacement_conditional_mean",
)
def wor_conditional_mean(
    m: float, partial_sum: float, t: int, population_size: int
) -> float:
    """Return ``m_t = (N m - sum_{i<t} X_i) / (N - t + 1)`` of equation (33).

    Under the null that the population mean is ``m`` this is the mean of the
    elements not yet seen when the ``t``-th is drawn; with ``m`` equal to the
    true mean it equals ``mu_t`` of equation (32).

    Args:
        m: Candidate population mean.
        partial_sum: ``X_1 + ... + X_{t-1}``.
        t: One-based draw index, ``1 <= t <= N``.
        population_size: Population size ``N``.

    Returns:
        The conditional mean; it can leave ``[0, 1]`` for a candidate that
        the data already contradict.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-050], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    n_pop = _count(population_size, "population_size", 2)
    step = _count(t, "t", 1)
    if step > n_pop:
        raise ValueError("t must not exceed the population size")
    mean = require_finite_real(m, name="m")
    total = require_finite_real(partial_sum, name="partial_sum")
    return (n_pop * mean - total) / (n_pop - step + 1)


@_equation("EQ-MEAS-PLAN-050")
def _classify(m_t: float, x_t: float) -> tuple[float, bool, bool]:
    """Classify ``m_t`` against ``[0, 1]`` and the observation.

    Args:
        m_t: Conditional mean of the unseen elements under the candidate.
        x_t: The observation drawn.

    Returns:
        ``(clamped m_t, impossible, pinned)``: ``impossible`` when ``m_t``
        lies outside ``[0, 1]`` or the observation contradicts a pinned
        ``m_t``, and ``pinned`` when ``m_t`` is 0 or 1 and consistent (the
        factor is then exactly one).

    References:
        [EQ-MEAS-PLAN-050]. No mathematical equation is evaluated.

    """
    if m_t < -_EDGE or m_t > 1.0 + _EDGE:
        return m_t, True, False
    clamped = min(1.0, max(0.0, m_t))
    if clamped <= _EDGE:
        return 0.0, x_t > _EDGE, x_t <= _EDGE
    if clamped >= 1.0 - _EDGE:
        return 1.0, x_t < 1.0 - _EDGE, x_t >= 1.0 - _EDGE
    return clamped, False, False


# ------------------------------------------------------------ GRAPA bets


@_equation("EQ-MEAS-PLAN-051")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv:2010.09686, Appendix B.2, Eq. (42)",
    review="locator_checked",
    relation="background",
    note=(
        "Locator read in the archived arXiv copy. Earlier locator: Appendix B.2 and "
        "B.3."
    ),
)
def _score(previous: Sequence[float], m_t: float, lam: float) -> float:
    """Return the left side of equation (42) at ``lam``.

    Args:
        previous: ``X_1, ..., X_{t-1}``, at least one.
        m_t: Mean the bet is placed against.
        lam: Trial bet.

    Returns:
        ``(1/(t-1)) sum (X_i - m_t) / (1 + lam (X_i - m_t))``.

    References:
        [EQ-MEAS-PLAN-051], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    return math.fsum((v - m_t) / (1.0 + lam * (v - m_t)) for v in previous) / len(
        previous
    )


@_equation("EQ-MEAS-PLAN-051")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv:2010.09686, Appendix B.2, Eq. (42)",
    review="locator_checked",
    relation="background",
    note=(
        "Locator read in the archived arXiv copy. Earlier locator: Appendix B.2 and "
        "B.3."
    ),
)
def _grapa(previous: Sequence[float], m_t: float, c: float) -> float:
    """Return the truncated root of equation (42) for the previous draws.

    The score is strictly decreasing in the bet on the allowed interval, so
    the root is unique; the bet is the root clipped to ``[-c/(1-m_t),
    c/m_t]`` and is zero before the first observation.

    Args:
        previous: ``X_1, ..., X_{t-1}``.
        m_t: Mean in ``(0, 1)`` the bet is placed against.
        c: Truncation level in ``(0, 1)``.

    Returns:
        The GRAPA bet.

    References:
        [EQ-MEAS-PLAN-051], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    if not previous:
        return 0.0
    lo = -c / (1.0 - m_t)
    hi = c / m_t
    at_zero = _score(previous, m_t, 0.0)
    if at_zero == 0.0:
        return 0.0
    if at_zero > 0.0:
        if _score(previous, m_t, hi) >= 0.0:
            return hi
        a, b = 0.0, hi
    else:
        if _score(previous, m_t, lo) <= 0.0:
            return lo
        a, b = lo, 0.0
    for _ in range(_BISECTION_STEPS):
        mid = 0.5 * (a + b)
        if mid == a or mid == b:
            break
        if _score(previous, m_t, mid) > 0.0:
            a = mid
        else:
            b = mid
    return 0.5 * (a + b)


@_equation("EQ-MEAS-PLAN-051")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv:2010.09686, Appendix B.3",
    review="locator_checked",
    relation="background",
    note=(
        "Locator read in the archived arXiv copy. Earlier locator: Appendix B.2 and "
        "B.3."
    ),
)
def _agrapa(mu_hat: float, var_hat: float, m_t: float, c: float) -> float:
    """Return the truncated aGRAPA bet from a mean and variance estimate.

    Args:
        mu_hat: Estimate of the mean of the draws.
        var_hat: Estimate of their variance.
        m_t: Mean in ``(0, 1)`` the bet is placed against.
        c: Truncation level in ``(0, 1)``.

    Returns:
        ``(mu_hat - m_t) / (var_hat + (mu_hat - m_t)^2)`` clipped to
        ``[-c/(1-m_t), c/m_t]`` (zero when both terms of the denominator
        vanish).

    References:
        [EQ-MEAS-PLAN-051], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    gap = mu_hat - m_t
    denom = var_hat + gap * gap
    raw = 0.0 if denom == 0.0 else gap / denom
    return max(-c / (1.0 - m_t), min(c / m_t, raw))


@_equation("EQ-MEAS-PLAN-051")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Appendix B.2, Eq. (42); Section 5.2, Eq. (33)",
    review="equation_read",
    relation="background",
    note=(
        "The original GRAPA root condition is evaluated against the updated "
        "null mean."
    ),
)
@_scientific_method("uncertis.grapa_bet", operation="stats.inference.betting_bet")
def grapa_bet(previous: Sequence[float], m_t: float, c: float = 0.75) -> float:
    """Return the GRAPA bet of equation (42) against the mean ``m_t``.

    The bet ``lambda`` solves ``(1/(t-1)) sum_{i<t} (X_i - m_t) / (1 +
    lambda (X_i - m_t)) = 0`` (the sequential optimisation strategy) and is
    truncated to ``[-c/(1 - m_t), c/m_t]``; it uses only the previous
    draws, so it is predictable. For sampling without replacement ``m_t`` is
    the conditional mean of equation (33), as Remark 4 prescribes.

    Args:
        previous: ``X_1, ..., X_{t-1}`` in ``[0, 1]`` (possibly empty,
            giving a zero bet).
        m_t: Mean in ``(0, 1)``.
        c: Truncation level in ``(0, 1)``; the paper requires ``c <= 1`` and
            the open interval is used here so that the capital stays
            positive.

    Returns:
        The bet.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-051], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    cap = _truncation(c)
    mean = require_finite_real(m_t, name="m_t")
    if not 0.0 < mean < 1.0:
        raise ValueError("m_t must lie strictly between 0 and 1")
    seen = _checked_previous(previous)
    return _grapa(seen, mean, cap)


@_equation("EQ-MEAS-PLAN-051")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Appendices B.3 and Section 5.2, Eq. (33)",
    review="locator_checked",
    relation="background",
    note=(
        "The approximate GRAPA bet is applied at the current "
        "without-replacement null mean."
    ),
)
@_scientific_method("uncertis.agrapa_bet", operation="stats.inference.betting_bet")
def agrapa_bet(
    previous: Sequence[float],
    m_t: float,
    c: float = 0.75,
    *,
    regularised: bool = True,
) -> float:
    """Return the approximate GRAPA bet of Appendix B.3 against ``m_t``.

    ``lambda = clip((mu_hat - m_t) / (sigma2_hat + (mu_hat - m_t)^2),
    -c/(1 - m_t), c/m_t)``. With ``regularised=True`` the estimates are
    those of equation (26), ``mu_hat = (1/2 + sum X_i) / (t' + 1)`` and
    ``sigma2_hat = (1/4 + sum (X_i - mu_hat_i)^2) / (t' + 1)`` over the
    ``t' = t - 1`` previous draws (the paper writes "as before"; Figure 10
    does not state which estimates it plots). With ``regularised=False`` they
    are the empirical mean and variance, and the bet is exactly one Newton
    step of equation (42) from zero (the Taylor derivation printed in B.3).

    Args:
        previous: ``X_1, ..., X_{t-1}`` in ``[0, 1]``.
        m_t: Mean in ``(0, 1)``.
        c: Truncation level in ``(0, 1)``.
        regularised: Use the shrunk estimates of equation (26).

    Returns:
        The bet (zero for an empty history when ``regularised`` is false).

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-051], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    cap = _truncation(c)
    mean = require_finite_real(m_t, name="m_t")
    if not 0.0 < mean < 1.0:
        raise ValueError("m_t must lie strictly between 0 and 1")
    seen = _checked_previous(previous)
    if regularised:
        mus, variances = _regularised_moments((*seen, 0.0))
        return _agrapa(mus[-1], variances[-1], mean, cap)
    if not seen:
        return 0.0
    mu_hat, var_hat = _raw_moments(seen)
    return _agrapa(mu_hat, var_hat, mean, cap)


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
    if not previous:
        return ()
    return _unit_sample(previous)


# ------------------------------------------------------------ capital path


@_equation("EQ-MEAS-PLAN-050")
@_equation("EQ-MEAS-PLAN-051")
def _plain_path(
    x: tuple[float, ...],
    n_pop: int,
    m: float,
    rule: str,
    c: float,
    regularised: bool,
) -> tuple[list[float], list[float]]:
    """Return the log capital and the bets of equation (34) for one ``m``.

    Args:
        x: Draws in ``[0, 1]``.
        n_pop: Population size.
        m: Candidate mean in ``[0, 1]``.
        rule: ``"agrapa"`` or ``"grapa"``.
        c: Truncation level.
        regularised: Use equation (26) estimates for aGRAPA.

    Returns:
        The log capital after each draw (``inf`` once the candidate is
        impossible) and the bet used at each draw (zero when pinned or
        impossible).

    References:
        [EQ-MEAS-PLAN-050], [EQ-MEAS-PLAN-051].

    """
    mus, variances = _regularised_moments(x)
    logs: list[float] = []
    bets: list[float] = []
    total = 0.0
    sq = 0.0
    log_k = 0.0
    dead = False
    for t, v in enumerate(x, start=1):
        lam = 0.0
        if not dead:
            m_t, impossible, pinned = _classify(
                wor_conditional_mean(m, total, t, n_pop), v
            )
            if impossible:
                dead = True
            elif not pinned:
                if rule == "grapa":
                    lam = _grapa(x[: t - 1], m_t, c)
                elif regularised:
                    lam = _agrapa(mus[t - 1], variances[t - 1], m_t, c)
                elif t > 1:
                    mu_hat = total / (t - 1)
                    var_hat = max(0.0, sq / (t - 1) - mu_hat * mu_hat)
                    lam = _agrapa(mu_hat, var_hat, m_t, c)
                log_k += math.log1p(lam * (v - m_t))
        logs.append(math.inf if dead else log_k)
        bets.append(0.0 if dead else lam)
        total += v
        sq += v * v
    return logs, bets


@_equation("EQ-MEAS-PLAN-051")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Section 5.2 and Appendices B.1-B.4",
    review="locator_checked",
    relation="background",
    note="The manuscript combines a changing null mean with predictable stakes.",
)
@_scientific_method("uncertis.wor_bets", operation="stats.inference.betting_bet")
def wor_bets(
    observations: Sequence[float],
    population_size: int,
    m: float,
    *,
    strategy: str = "agrapa",
    c: float = 0.75,
    regularised: bool = True,
) -> tuple[float, ...]:
    """Return the predictable bets ``lambda_t(m)`` of a strategy.

    Args:
        observations: Draws ``X_1, ..., X_n`` in ``[0, 1]``, in time order.
        population_size: Population size ``N``.
        m: Candidate mean in ``[0, 1]``.
        strategy: ``"agrapa"`` or ``"grapa"``.
        c: Truncation level in ``(0, 1)``.
        regularised: Use the equation (26) estimates in aGRAPA.

    Returns:
        The bet used at each draw; zero when ``m_t`` is pinned at 0 or 1 or
        the candidate is already impossible.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-051], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    x = _unit_sample(observations)
    n_pop = _population_size(population_size, len(x))
    rule = _strategy(strategy)
    _, bets = _plain_path(
        x, n_pop, _candidate_mean(m), rule, _truncation(c), bool(regularised)
    )
    return tuple(bets)


@_equation("EQ-MEAS-PLAN-050")
@_equation("EQ-MEAS-PLAN-051")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Section 5.2, Eqs. (33)-(34)",
    review="equation_read",
    relation="background",
    note="Uses predictable bet rules in the finite-population capital product.",
)
@_scientific_method(
    "uncertis.wor_log_capital", operation="stats.inference.betting_capital_process"
)
def wor_log_capital(
    observations: Sequence[float],
    population_size: int,
    m: float,
    *,
    strategy: str = "agrapa",
    c: float = 0.75,
    regularised: bool = True,
) -> tuple[float, ...]:
    """Return ``log K_t^WoR(m)`` of equation (34) with a named bet strategy.

    ``K_t(m) = prod_{i<=t} (1 + lambda_i (X_i - m_i))`` with ``m_i`` from
    equation (33) and ``lambda_i`` the GRAPA or aGRAPA bet against ``m_i``.
    When ``m`` is the population mean it is a nonnegative martingale
    (Proposition 4). For a candidate that is impossible given the draws (some
    ``m_i`` outside ``[0, 1]`` or an observation that contradicts a pinned
    ``m_i``) the capital is infinite (derived here).

    Args:
        observations: Draws in ``[0, 1]``, in time order.
        population_size: Population size ``N``.
        m: Candidate mean in ``[0, 1]``.
        strategy: ``"agrapa"`` or ``"grapa"``.
        c: Truncation level in ``(0, 1)``.
        regularised: Use the equation (26) estimates in aGRAPA.

    Returns:
        The log capital after each draw.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-050], [EQ-MEAS-PLAN-051],
        [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    x = _unit_sample(observations)
    n_pop = _population_size(population_size, len(x))
    rule = _strategy(strategy)
    logs, _ = _plain_path(
        x, n_pop, _candidate_mean(m), rule, _truncation(c), bool(regularised)
    )
    return tuple(logs)


@_equation("EQ-MEAS-PLAN-050")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Section 5.2, Eq. (34)",
    review="equation_read",
    relation="background",
    note="Accepts a supplied sequence of bets in the published capital product.",
)
@_scientific_method(
    "uncertis.wor_log_capital_from_bets",
    operation="stats.inference.betting_capital_process",
)
def wor_log_capital_from_bets(
    observations: Sequence[float],
    population_size: int,
    m: float,
    bets: Sequence[float],
) -> tuple[float, ...]:
    """Return ``log K_t^WoR(m)`` of equation (34) for explicit bets.

    The bets must be chosen without seeing the draw they multiply for
    Proposition 4 to apply (predictable); this function only checks that
    each lies strictly inside ``(-1/(1 - m_t), 1/m_t)``.

    Args:
        observations: Draws in ``[0, 1]``.
        population_size: Population size ``N``.
        m: Candidate mean in ``[0, 1]``.
        bets: One bet per draw.

    Returns:
        The log capital after each draw (``inf`` once the candidate is
        impossible).

    Raises:
        ValueError: If the lengths differ or a bet leaves its allowed
            interval.

    References:
        [EQ-MEAS-PLAN-050], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    x = _unit_sample(observations)
    n_pop = _population_size(population_size, len(x))
    mean = _candidate_mean(m)
    lams = tuple(require_finite_real(b, name="bet") for b in bets)
    if len(lams) != len(x):
        raise ValueError("one bet per observation is required")
    out: list[float] = []
    total = 0.0
    log_k = 0.0
    dead = False
    for t, (v, lam) in enumerate(zip(x, lams, strict=True), start=1):
        if not dead:
            m_t, impossible, pinned = _classify(
                wor_conditional_mean(mean, total, t, n_pop), v
            )
            if impossible:
                dead = True
            elif not pinned:
                if not -1.0 / (1.0 - m_t) < lam < 1.0 / m_t:
                    raise ValueError("bet outside (-1/(1 - m_t), 1/m_t)")
                log_k += math.log1p(lam * (v - m_t))
        out.append(math.inf if dead else log_k)
        total += v
    return tuple(out)


# ------------------------------------------------------------ grid inversion


@_equation("EQ-MEAS-PLAN-052")
def _grid_size(value: int) -> int:
    """Return the grid size checked against its bounds.

    Args:
        value: Number of grid cells.

    Returns:
        The size.

    Raises:
        ValueError: If it is below 2 or above 100000.

    References:
        [EQ-MEAS-PLAN-052]. No mathematical equation is evaluated.

    """
    g = _count(value, "grid_size", 2)
    if g > _MAX_GRID:
        raise ValueError("grid_size must not exceed 100000")
    return g


@_equation("EQ-MEAS-PLAN-052")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="Theorem 4 and Remark 4",
    relation="background",
)
def _invert_on_grid(
    points: Sequence[float],
    g: int,
    n: int,
    level: float,
    running_intersection: bool,
    log_path: Callable[[float], list[float]],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Invert log capital paths on the grid ``m_j = j / g``.

    Args:
        points: The grid points ``m_j``.
        g: Number of cells.
        n: Number of draws.
        level: Miscoverage level.
        running_intersection: Intersect the sets over time.
        log_path: Callable mapping a grid point to its log capital path.

    Returns:
        The lower and upper ends after each draw.

    References:
        [EQ-MEAS-PLAN-052], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    threshold = math.log(1.0 / level)
    first = [-1] * n
    last = [-1] * n
    best = [0] * n
    best_val = [math.inf] * n
    for j, point in enumerate(points):
        path = log_path(point)
        for t in range(n):
            val = path[t]
            if val < best_val[t]:
                best_val[t] = val
                best[t] = j
            if val < threshold:
                if first[t] < 0:
                    first[t] = j
                last[t] = j
    lows: list[float] = []
    ups: list[float] = []
    lo_run = 0.0
    up_run = 1.0
    for t in range(n):
        a, b = first[t], last[t]
        if a < 0:
            a = b = best[t]
        lo = max(0.0, (a - 1) / g)
        up = min(1.0, (b + 1) / g)
        if running_intersection:
            lo_run = max(lo_run, lo)
            up_run = min(up_run, up)
            lo, up = lo_run, up_run
        lows.append(lo)
        ups.append(up)
    return tuple(lows), tuple(ups)


@_equation("EQ-MEAS-PLAN-050")
@_equation("EQ-MEAS-PLAN-051")
@_equation("EQ-MEAS-PLAN-052")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Section 5.2, Eqs. (33)-(34)",
    review="equation_read",
    relation="background",
    note=(
        "Inverts the without-replacement capital process at the reciprocal "
        "alpha threshold."
    ),
)
@_scientific_method(
    "uncertis.wor_confidence_sequence", operation="stats.inference.confidence_sequence"
)
def wor_confidence_sequence(
    observations: Sequence[float],
    population_size: int,
    alpha: float = 0.05,
    *,
    strategy: str = "agrapa",
    c: float = 0.75,
    regularised: bool = True,
    grid_size: int = 400,
    running_intersection: bool = True,
) -> BettingSequence:
    """Return the confidence sequence ``{m : K_t^WoR(m) < 1/alpha}``.

    For a population mean ``mu`` the capital ``K_t^WoR(mu)`` is a test
    martingale (Proposition 4), so by Ville's inequality the set
    ``{m : K_t(m) < 1/alpha}`` covers ``mu`` at all times with probability
    at least ``1 - alpha`` over the random order. The set of GRAPA or aGRAPA
    need not be an interval (Appendix E.4); it is found on the grid ``m_j = j
    / g`` and the hull of the passing grid points, widened by one cell on
    each side, is reported, which contains the set and keeps the guarantee.
    If no grid point passes, the cell around the grid point with the
    smallest capital is reported.

    Args:
        observations: Draws in ``[0, 1]``, in time order.
        population_size: Population size ``N``.
        alpha: Level in ``(0, 1)``.
        strategy: ``"agrapa"`` or ``"grapa"``.
        c: Truncation level in ``(0, 1)``.
        regularised: Use the equation (26) estimates in aGRAPA.
        grid_size: Number of grid cells, between 2 and 100000.
        running_intersection: Intersect the sets over time.

    Returns:
        The confidence sequence; ``bets`` is empty because the bets depend
        on the candidate mean.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-050], [EQ-MEAS-PLAN-051], [EQ-MEAS-PLAN-052],
        [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    x = _unit_sample(observations)
    n_pop = _population_size(population_size, len(x))
    level = _open_alpha(alpha)
    rule = _strategy(strategy)
    cap = _truncation(c)
    g = _grid_size(grid_size)
    reg = bool(regularised)

    def log_path(point: float) -> list[float]:
        """Return the log capital path of one grid point.

        Args:
            point: Candidate mean.

        Returns:
            The log capital after each draw.

        References:
            [EQ-MEAS-PLAN-050], [EQ-MEAS-PLAN-051].

        """
        return _plain_path(x, n_pop, point, rule, cap, reg)[0]

    lows, ups = _invert_on_grid(
        [j / g for j in range(g + 1)], g, len(x), level, running_intersection, log_path
    )
    return BettingSequence(f"wor-{rule}", level, lows, ups, (), g, running_intersection)


# ------------------------------------------------------------ hedged capital


@_equation("EQ-MEAS-PLAN-052")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="Theorem 4 and Remark 4",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
def _hedged_path(
    x: tuple[float, ...],
    n_pop: int,
    m: float,
    tilde: Sequence[float],
    theta: float,
    c: float,
) -> list[float]:
    """Return ``log K_t^{WoR,+-}(m)`` of Theorem 4 for one candidate.

    Args:
        x: Draws in ``[0, 1]``.
        n_pop: Population size.
        m: Candidate mean in ``[0, 1]``.
        tilde: The predictable bets ``lambda_dot_t``.
        theta: Capital split in ``(0, 1)``.
        c: Truncation level in ``[0, 1)``.

    Returns:
        The log of ``max(theta prod (1 + lambda^+ (X - m_t)), (1 - theta)
        prod (1 - lambda^- (X - m_t)))`` after each draw, infinite once the
        candidate is impossible.

    References:
        [EQ-MEAS-PLAN-052], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    out: list[float] = []
    total = 0.0
    log_p = math.log(theta)
    log_n = math.log1p(-theta)
    dead = False
    for t, (v, lam) in enumerate(zip(x, tilde, strict=True), start=1):
        if not dead:
            m_t, impossible, pinned = _classify(
                wor_conditional_mean(m, total, t, n_pop), v
            )
            if impossible:
                dead = True
            elif not pinned:
                up = min(abs(lam), c / m_t)
                dn = min(abs(lam), c / (1.0 - m_t))
                log_p += math.log1p(up * (v - m_t))
                log_n += math.log1p(-dn * (v - m_t))
        out.append(math.inf if dead else max(log_p, log_n))
        total += v
    return out


@_equation("EQ-MEAS-PLAN-052")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="Theorem 4 and Remark 4",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
def _hedged_setup(
    observations: Sequence[float],
    population_size: int,
    alpha: float,
    theta: float,
    c: float,
    horizon: int | None,
) -> tuple[tuple[float, ...], int, float, float, float, list[float]]:
    """Validate the hedged arguments and draw the plug-in bets.

    The bets are ``sqrt(2 log(2/alpha) / (sigma2_hat_{t-1} t log(t+1)))``
    (page 21), or with a horizon ``n`` ``sqrt(2 log(2/alpha) / (n
    sigma2_hat_{t-1}))`` (Remark 4); they equal those of
    :func:`uncertis.measurement.design.hedged_capital_confidence_sequence`.

    Args:
        observations: Draws in ``[0, 1]``.
        population_size: Population size.
        alpha: Level.
        theta: Capital split.
        c: Truncation level.
        horizon: Planned sample size or ``None``.

    Returns:
        The draws, ``N``, the level, ``theta``, ``c`` and the bets.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-052], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    x = _unit_sample(observations)
    n_pop = _population_size(population_size, len(x))
    level = _open_alpha(alpha)
    split = require_finite_real(theta, name="theta")
    if not 0.0 < split < 1.0:
        raise ValueError("theta must lie strictly between 0 and 1")
    cap = _truncation(c)
    if horizon is not None:
        planned = _count(horizon, "horizon", 1)
        if planned < len(x) or planned > n_pop:
            raise ValueError("horizon must lie between the sample and N")
    return x, n_pop, level, split, cap, _plugin_bets(x, level, horizon)


@_equation("EQ-MEAS-PLAN-052")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Section 5.2, Theorem 4",
    review="equation_read",
    relation="background",
    note=(
        "Uses the two capital paths with the changing without-replacement null "
        "mean."
    ),
)
@_scientific_method(
    "uncertis.wor_hedged_log_capital",
    operation="stats.inference.betting_capital_process",
)
def wor_hedged_log_capital(
    observations: Sequence[float],
    population_size: int,
    m: float,
    alpha: float = 0.05,
    *,
    theta: float = 0.5,
    c: float = 0.5,
    horizon: int | None = None,
) -> tuple[float, ...]:
    """Return ``log K_t^{WoR,+-}(m)`` of the hedged capital (Theorem 4).

    ``K_t^{+-}(m) = max(theta prod (1 + lambda_i^+ (X_i - m_i)), (1 -
    theta) prod (1 - lambda_i^- (X_i - m_i)))`` with ``lambda_i^+ =
    |lambda_dot_i| ^ c/m_i`` and ``lambda_i^- = |lambda_dot_i| ^ c/(1 -
    m_i)`` (``^`` the minimum) and ``m_i`` from equation (33); the recommended
    ``lambda_dot`` is the plug-in of page 21. Each product is a nonnegative
    martingale when ``m`` is the population mean, so the maximum is bounded
    by their sum.

    Args:
        observations: Draws in ``[0, 1]``, in time order.
        population_size: Population size ``N``.
        m: Candidate mean in ``[0, 1]``.
        alpha: Level used only to set the bets.
        theta: Capital split in ``(0, 1)``.
        c: Truncation level in ``(0, 1)``.
        horizon: Planned sample size for the fixed-time bets of Remark 4.

    Returns:
        The log hedged capital after each draw.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-052], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    x, n_pop, _, split, cap, tilde = _hedged_setup(
        observations, population_size, alpha, theta, c, horizon
    )
    return tuple(_hedged_path(x, n_pop, _candidate_mean(m), tilde, split, cap))


@_equation("EQ-MEAS-PLAN-052")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Section 5.2, Theorem 4",
    review="equation_read",
    relation="background",
    note="States the hedged confidence sequence for a bounded finite population.",
)
@_scientific_method(
    "uncertis.wor_hedged_confidence_sequence",
    operation="stats.inference.confidence_sequence",
)
def wor_hedged_confidence_sequence(
    observations: Sequence[float],
    population_size: int,
    alpha: float = 0.05,
    *,
    theta: float = 0.5,
    c: float = 0.5,
    grid_size: int = 400,
    horizon: int | None = None,
    running_intersection: bool = True,
) -> BettingSequence:
    """Return the hedged confidence sequence of Theorem 4.

    The set ``{m in [0, 1] : K_t^{WoR,+-}(m) < 1/alpha}`` is an interval for
    each ``t`` and a ``(1 - alpha)`` confidence sequence for the population
    mean; it is found on the grid ``m_j = j / g`` and widened by one cell on
    each side as in
    :func:`uncertis.measurement.design.hedged_capital_confidence_sequence`. With a
    ``horizon`` the last interval is the fixed-time interval of Remark 4.

    Args:
        observations: Draws in ``[0, 1]``, in time order.
        population_size: Population size ``N``.
        alpha: Level in ``(0, 1)``.
        theta: Capital split in ``(0, 1)``.
        c: Truncation level in ``(0, 1)``.
        grid_size: Number of grid cells, between 2 and 100000.
        horizon: Planned sample size for the fixed-time interval, or
            ``None``.
        running_intersection: Intersect the sets over time.

    Returns:
        The confidence sequence; ``bets`` holds ``lambda_dot_t``.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-052], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    x, n_pop, level, split, cap, tilde = _hedged_setup(
        observations, population_size, alpha, theta, c, horizon
    )
    g = _grid_size(grid_size)

    def log_path(point: float) -> list[float]:
        """Return the hedged log capital path of one grid point.

        Args:
            point: Candidate mean.

        Returns:
            The log capital after each draw.

        References:
            [EQ-MEAS-PLAN-052].

        """
        return _hedged_path(x, n_pop, point, tilde, split, cap)

    lows, ups = _invert_on_grid(
        [j / g for j in range(g + 1)], g, len(x), level, running_intersection, log_path
    )
    name = "wor-hedged" if horizon is None else "wor-hedged-ci"
    return BettingSequence(
        name, level, lows, ups, tuple(tilde), g, running_intersection
    )
