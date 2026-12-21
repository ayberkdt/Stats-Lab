"""The sequentially rebalanced portfolio of Appendix B.8.

Appendix B.8 of [REF-WAUDBY-SMITH-RAMDAS-2024] (pages 44 and 45, read from
the page images) lets the gambler split the capital ``K_{t-1}`` at every step
among ``D_t`` portions with predictable convex weights ``theta_t^d``, bet
``lambda_t^d`` on each portion and add the results up [EQ-MEAS-PLAN-070]::

    K_t(m) = sum_d (1 + lambda_t^d (X_t - m)) theta_t^d K_{t-1}(m),
    K_0(m) = 1                                                  (48)

At the mean this is a nonnegative martingale because the weights sum to one
and ``E(X_t | past) = m``; Ville's inequality then makes ``{m : K_t(m) <
1/alpha}`` a confidence sequence. The closed form printed just before (48),
``K_t(m) = sum_d theta_d prod_i (1 + lambda_i^d (X_i - m))``, is the special
case of never rebalancing: it is (48) with the weights
``theta_t^d proportional to theta_d K_{t-1}^d``, where ``K^d`` is the capital of
portion ``d`` alone (derived here, by induction on ``t``). The paper also
says that SRP includes every strategy of the paper as a special case, which
the tests of this module check for a single portion, for dKelly and for
gKelly.

What this module adds:

- :func:`srp_log_capital`: portions given by bet strategies
  (:class:`uncertis.measurement.design.BetSpec`), fixed target weights ``theta_d`` and a
  ``tilt`` ``eta`` between full rebalancing and no rebalancing, ``theta_t^d
  proportional to theta_d (K_{t-1}^d)^eta`` (derived here: ``eta = 0``
  rebalances to ``theta`` at every step, ``eta = 1`` never rebalances);
- :func:`srp_grid_log_capital`: portions given by the grid of constant bets of
  gKelly [EQ-MEAS-PLAN-062];
- :func:`srp_log_capital_from_rule`: the general form, a rule that returns
  the weights and bets of every step from the past, with ``D_t`` free to
  vary;
- :func:`srp_weights` (the predictable weights) and
  :func:`srp_confidence_sequence` (the grid inversion of
  [EQ-MEAS-PLAN-064]) [EQ-MEAS-PLAN-071].

Choices where the paper is silent or loose:

- page 45 prints the range of the bets in (48) as ``[1/(1 - m), 1/m]`` while
  page 44 prints ``[-1/(1 - m), 1/m]``; the second is used because the first
  is empty for ``m`` above one half and the proof needs the factor
  ``1 + lambda (X - m)`` to be nonnegative;
- the last line of the martingale argument on page 45 prints
  ``theta_t^{D_t}`` where ``theta_t^d`` is meant; the weights are summed
  over ``d``;
- ``D_t`` and the weights may depend on the past, as the paper states, but
  not on the candidate in a way that breaks predictability; the code checks
  that every bet lies in ``[-1/(1 - m_t), 1/m_t]`` and that the weights are
  convex (tolerance ``1e-9``);
- like the other Appendix B capitals, sampling without replacement puts the
  conditional mean ``m_t`` of equation (33) in place of ``m`` (Remark 4,
  derived here for SRP) and the grid hull of the passing points, widened by
  one cell, is reported as the confidence set (it need not be an interval).

References:
    [REF-WAUDBY-SMITH-RAMDAS-2024], [EQ-MEAS-PLAN-062], [EQ-MEAS-PLAN-064],
    [EQ-MEAS-PLAN-070], [EQ-MEAS-PLAN-071].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import count_at_least as _count
from uncertis.measurement.design.sequential.betting import BettingSequence
from uncertis.measurement.design.sequential.betting_variants import (
    BetSpec,
    _gkelly_series,
    _mixture_specs,
    _paths,
    _points,
    _series_bets,
    _setup,
    _trajectory,
)
from uncertis.measurement.design.sequential.betting_without_replacement import (
    _candidate_mean,
    _invert_on_grid,
)
from uncertis.measurement.design.sequential.confidence_sequences import _open_alpha

__all__ = [
    "srp_confidence_sequence",
    "srp_grid_log_capital",
    "srp_log_capital",
    "srp_log_capital_from_rule",
    "srp_weights",
]

SrpRule = Callable[[tuple[float, ...], float], Sequence[tuple[float, float]]]

_LOG_ZERO = float("-inf")
_CONVEX_TOLERANCE = 1e-9


# ------------------------------------------------------------ validation


@_equation("EQ-MEAS-PLAN-070")
def _target_weights(weights: Sequence[float] | None, d: int) -> tuple[float, ...]:
    """Return the target convex weights ``theta_d`` of ``d`` portions.

    Args:
        weights: The weights, or ``None`` for equal weights.
        d: Number of portions.

    Returns:
        The weights as a tuple.

    Raises:
        ValueError: If the length is wrong, a weight is negative or not
            finite, or the weights do not sum to one within ``1e-9``.

    References:
        [EQ-MEAS-PLAN-070]. No mathematical equation is evaluated.

    """
    if weights is None:
        return tuple(1.0 / d for _ in range(d))
    out = tuple(require_finite_real(w, name="weights") for w in weights)
    if len(out) != d:
        raise ValueError("weights must have one entry per portion")
    if any(w < 0.0 for w in out):
        raise ValueError("weights must be non-negative")
    if abs(math.fsum(out) - 1.0) > _CONVEX_TOLERANCE:
        raise ValueError("weights must sum to one")
    return out


@_equation("EQ-MEAS-PLAN-070")
def _tilt_value(tilt: float) -> float:
    """Return the tilt ``eta`` checked to be finite and non-negative.

    Args:
        tilt: Candidate exponent.

    Returns:
        ``eta`` as a float.

    Raises:
        ValueError: If it is negative or not finite.

    References:
        [EQ-MEAS-PLAN-070]. No mathematical equation is evaluated.

    """
    eta = require_finite_real(tilt, name="tilt")
    if eta < 0.0:
        raise ValueError("tilt must be non-negative")
    return eta


@_equation("EQ-MEAS-PLAN-070")
def _checked_portions(
    portions: Sequence[tuple[float, float]], m: float
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the weights and bets of one step of a rule, validated.

    Args:
        portions: ``(weight, bet)`` pairs from a rule.
        m: The null mean of the step, in ``(0, 1)``.

    Returns:
        The weights and the bets.

    Raises:
        ValueError: If there is no portion, a weight is negative or not
            finite, the weights do not sum to one within ``1e-9`` or a bet
            lies outside ``[-1/(1 - m), 1/m]``.

    References:
        [EQ-MEAS-PLAN-070]. No mathematical equation is evaluated.

    """
    pairs = tuple(portions)
    if not pairs:
        raise ValueError("the rule must return at least one portion")
    weights = tuple(require_finite_real(w, name="weight") for w, _ in pairs)
    bets = tuple(require_finite_real(b, name="bet") for _, b in pairs)
    if any(w < 0.0 for w in weights):
        raise ValueError("weights must be non-negative")
    if abs(math.fsum(weights) - 1.0) > _CONVEX_TOLERANCE:
        raise ValueError("weights must sum to one")
    low, high = -1.0 / (1.0 - m), 1.0 / m
    slack = _CONVEX_TOLERANCE * max(1.0, abs(low), abs(high))
    if any(not low - slack <= b <= high + slack for b in bets):
        raise ValueError("every bet must lie in [-1/(1 - m), 1/m]")
    return weights, bets


# ------------------------------------------------------------ recursion


@_equation("EQ-MEAS-PLAN-070")
def _step_log(
    weights: Sequence[float], bets: Sequence[float], v: float, m: float
) -> float:
    """Return ``log sum_d w_d (1 + lambda_d (v - m))``, minus infinity at zero.

    Args:
        weights: Convex weights of the step.
        bets: Bets of the step.
        v: The draw.
        m: The null mean.

    Returns:
        The log of the one-step growth factor of equation (48).

    References:
        [EQ-MEAS-PLAN-070]. The factor of the recursion (48).

    """
    total = math.fsum(
        w * (1.0 + lam * (v - m)) for w, lam in zip(weights, bets, strict=True)
    )
    return math.log(total) if total > 0.0 else _LOG_ZERO


@_equation("EQ-MEAS-PLAN-064")
@_equation("EQ-MEAS-PLAN-070")
def _rebalanced_path(
    x: tuple[float, ...],
    ms: Sequence[float],
    kinds: Sequence[int],
    portions: Callable[[int, float], tuple[Sequence[float], Sequence[float]]],
) -> list[float]:
    """Return the log capital path of the recursion (48).

    Args:
        x: Draws.
        ms: Null means per step.
        kinds: Step kinds from the trajectory (0 live, 1 pinned and
            consistent, 2 impossible).
        portions: Callable ``(t, m_t)`` returning the weights and bets of
            live step ``t`` (zero based).

    Returns:
        ``log K_t`` after each draw, infinite once the candidate is
        impossible.

    References:
        [EQ-MEAS-PLAN-070], [EQ-MEAS-PLAN-064].

    """
    path: list[float] = []
    log_k = 0.0
    for t, (v, m, kind) in enumerate(zip(x, ms, kinds, strict=True)):
        if kind == 2:
            path.append(math.inf)
            continue
        if kind == 0:
            weights, bets = portions(t, m)
            log_k += _step_log(weights, bets, v, m)
        path.append(log_k)
    return path


@_equation("EQ-MEAS-PLAN-070")
def _tilted(
    theta: Sequence[float],
    paths: Sequence[Sequence[float]],
    t: int,
    eta: float,
) -> tuple[float, ...]:
    """Return the weights ``theta_d (K_{t-1}^d)^eta`` normalised to sum one.

    Args:
        theta: Target weights.
        paths: Log capital path of every portion alone.
        t: Zero-based step.
        eta: Tilt exponent.

    Returns:
        The predictable weights of step ``t``; ``theta`` itself when ``eta``
        is zero or every portion has capital zero.

    References:
        [EQ-MEAS-PLAN-070]. Derived here (interpolation between full and no
        rebalancing).

    """
    if eta == 0.0:
        return tuple(theta)
    terms = [
        (math.log(w) if w > 0.0 else _LOG_ZERO) + eta * (p[t - 1] if t > 0 else 0.0)
        for w, p in zip(theta, paths, strict=True)
    ]
    top = max(terms)
    if top == _LOG_ZERO:
        return tuple(theta)
    scaled = [math.exp(v - top) for v in terms]
    norm = math.fsum(scaled)
    return tuple(s / norm for s in scaled)


@_equation("EQ-MEAS-PLAN-064")
@_equation("EQ-MEAS-PLAN-070")
def _portfolio_path(
    x: tuple[float, ...],
    m: float,
    n_pop: int | None,
    series_of: Callable[[Sequence[float], Sequence[int]], list[list[float]]],
    theta: tuple[float, ...],
    eta: float,
) -> tuple[list[float], list[tuple[float, ...]]]:
    """Return the log capital path and the weights of a portfolio of series.

    Args:
        x: Draws.
        m: Candidate mean in ``[0, 1]``.
        n_pop: Population size or ``None``.
        series_of: Callable ``(ms, kinds)`` returning one bet sequence per
            portion.
        theta: Target weights.
        eta: Tilt exponent.

    Returns:
        ``(path, weights)``: the log capital after each draw and the
        weights of every step (the target weights on steps that are not
        live).

    References:
        [EQ-MEAS-PLAN-070], [EQ-MEAS-PLAN-064].

    """
    ms, kinds = _trajectory(x, m, n_pop)
    series = series_of(ms, kinds)
    alone = _paths(x, ms, kinds, series) if eta > 0.0 else []
    used: list[tuple[float, ...]] = []

    def portions(t: int, _m: float) -> tuple[Sequence[float], Sequence[float]]:
        """Return the weights and bets of live step ``t``.

        Args:
            t: Zero-based step.
            _m: Null mean of the step (unused, the bets are precomputed).

        Returns:
            The weights and the bets.

        References:
            [EQ-MEAS-PLAN-070].

        """
        return _tilted(theta, alone, t, eta), [s[t] for s in series]

    path = _rebalanced_path(x, ms, kinds, portions)
    for t, kind in enumerate(kinds):
        used.append(_tilted(theta, alone, t, eta) if kind == 0 else tuple(theta))
    return path, used


@_equation("EQ-MEAS-PLAN-060")
@_equation("EQ-MEAS-PLAN-061")
@_equation("EQ-MEAS-PLAN-070")
def _spec_series(
    x: tuple[float, ...], specs: tuple[BetSpec, ...]
) -> Callable[[Sequence[float], Sequence[int]], list[list[float]]]:
    """Return the bet-series builder of a list of strategies.

    Args:
        x: Draws.
        specs: The strategies.

    Returns:
        A callable ``(ms, kinds)`` returning the bets of every strategy.

    References:
        [EQ-MEAS-PLAN-070], [EQ-MEAS-PLAN-060], [EQ-MEAS-PLAN-061].

    """

    def build(ms: Sequence[float], kinds: Sequence[int]) -> list[list[float]]:
        """Return one bet sequence per strategy.

        Args:
            ms: Null means per step.
            kinds: Step kinds (unused: the bets of non-live steps are not
                read).

        Returns:
            The bet sequences.

        References:
            [EQ-MEAS-PLAN-070].

        """
        del kinds
        return [_series_bets(x[:-1], ms, s) for s in specs]

    return build


@_equation("EQ-MEAS-PLAN-062")
@_equation("EQ-MEAS-PLAN-070")
def _grid_series(
    g: int,
) -> Callable[[Sequence[float], Sequence[int]], list[list[float]]]:
    """Return the bet-series builder of the constant-bet grid of gKelly.

    Args:
        g: Number of grid points, at least 2.

    Returns:
        A callable ``(ms, kinds)`` returning the ``g`` bet sequences.

    References:
        [EQ-MEAS-PLAN-070], [EQ-MEAS-PLAN-062].

    """

    def build(ms: Sequence[float], kinds: Sequence[int]) -> list[list[float]]:
        """Return the ``g`` constant-fraction bet sequences.

        Args:
            ms: Null means per step.
            kinds: Step kinds.

        Returns:
            The bet sequences.

        References:
            [EQ-MEAS-PLAN-062].

        """
        return _gkelly_series(ms, kinds, g)

    return build


# ------------------------------------------------------------ public


@_equation("EQ-MEAS-PLAN-064")
@_equation("EQ-MEAS-PLAN-070")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv:2010.09686, Section B.8, Eq. (48)",
    review="equation_read",
    relation="background",
    note=(
        "Appendix B.6 describes diversification; a matching per-step rebalanced "
        "strategy and wealth update were not located. Locator read in the archived "
        "arXiv copy."
    ),
)
@_scientific_method(
    "uncertis.srp_log_capital", operation="stats.inference.log_test_supermartingale"
)
def srp_log_capital(
    observations: Sequence[float],
    m: float,
    specs: Sequence[BetSpec],
    *,
    weights: Sequence[float] | None = None,
    tilt: float = 0.0,
    population_size: int | None = None,
) -> tuple[float, ...]:
    """Return ``log K_t^SRP(m)`` for portions given by bet strategies.

    Equation (48) of Appendix B.8 with ``D`` portions that each follow one
    strategy: at step ``t`` the capital is split with the predictable weights
    ``theta_t^d proportional to theta_d (K_{t-1}^d)^eta``, where ``K^d`` is the
    capital of strategy ``d`` alone. ``tilt = 0`` rebalances to ``theta`` at
    every step, ``tilt = 1`` never rebalances and returns the average
    ``sum_d theta_d K_t^d`` (dKelly for equal weights). At the mean it is a
    nonnegative martingale for every ``tilt >= 0``.

    Args:
        observations: Draws in ``[0, 1]``, in time order.
        m: Candidate mean in ``[0, 1]``.
        specs: The ``D >= 1`` bet strategies of the portions.
        weights: Target convex weights ``theta_d`` (default equal).
        tilt: Exponent ``eta >= 0`` of the portion capitals in the weights.
        population_size: Population size ``N`` for sampling without
            replacement, or ``None``.

    Returns:
        The log capital after each draw (infinite once the candidate is
        impossible).

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-070], [EQ-MEAS-PLAN-064],
        [REF-WAUDBY-SMITH-RAMDAS-2024, arXiv:2010.09686, Section B.8, Eq. (48)].

    """
    rules = _mixture_specs(specs)
    theta = _target_weights(weights, len(rules))
    eta = _tilt_value(tilt)
    x, n_pop = _setup(observations, population_size)
    path, _ = _portfolio_path(
        x, _candidate_mean(m), n_pop, _spec_series(x, rules), theta, eta
    )
    return tuple(path)


@_equation("EQ-MEAS-PLAN-062")
@_equation("EQ-MEAS-PLAN-070")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv:2010.09686, Section B.6",
    review="locator_checked",
    relation="background",
    note=(
        "Appendix B.6 averages funded grid capitals. The per-step self-financing "
        "rebalanced grid strategy was not located. Locator read in the archived arXiv "
        "copy."
    ),
)
@_scientific_method(
    "uncertis.srp_grid_log_capital",
    operation="stats.inference.log_test_supermartingale",
)
def srp_grid_log_capital(
    observations: Sequence[float],
    m: float,
    kelly_points: int = 20,
    *,
    weights: Sequence[float] | None = None,
    tilt: float = 0.0,
    population_size: int | None = None,
) -> tuple[float, ...]:
    """Return ``log K_t^SRP(m)`` for portions of constant bets on a grid.

    The portions are the ``G`` constant fractions of gKelly (evenly spaced
    bets on ``[-1/(1 - m_t), 1/m_t]``, both end points included), combined as
    in :func:`srp_log_capital`. With ``tilt = 1`` and equal weights this is
    gKelly (:func:`uncertis.measurement.design.gkelly_log_capital`).

    Args:
        observations: Draws in ``[0, 1]``.
        m: Candidate mean in ``[0, 1]``.
        kelly_points: Number ``G >= 2`` of portions.
        weights: Target convex weights (default equal).
        tilt: Exponent ``eta >= 0`` of the portion capitals in the weights.
        population_size: Population size ``N`` or ``None``.

    Returns:
        The log capital after each draw.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-070], [EQ-MEAS-PLAN-062],
        [REF-WAUDBY-SMITH-RAMDAS-2024, arXiv:2010.09686, Section B.6].

    """
    g = _points(kelly_points, 2)
    theta = _target_weights(weights, g)
    eta = _tilt_value(tilt)
    x, n_pop = _setup(observations, population_size)
    path, _ = _portfolio_path(x, _candidate_mean(m), n_pop, _grid_series(g), theta, eta)
    return tuple(path)


@_equation("EQ-MEAS-PLAN-070")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="Appendix B.8, equation (48)",
    review="locator_checked",
    relation="background",
    note=(
        "The manuscript provides equal-capital diversification, but an exact rule for "
        "these predictable power-tilted weights was not located. Locator read in the "
        "archived arXiv copy."
    ),
)
@_scientific_method(
    "uncertis.srp_weights", operation="stats.inference.predictable_portfolio_weights"
)
def srp_weights(
    observations: Sequence[float],
    m: float,
    specs: Sequence[BetSpec],
    *,
    weights: Sequence[float] | None = None,
    tilt: float = 0.0,
    population_size: int | None = None,
) -> tuple[tuple[float, ...], ...]:
    """Return the predictable weights ``theta_t^d`` of every step.

    Args:
        observations: Draws in ``[0, 1]``.
        m: Candidate mean in ``[0, 1]``.
        specs: The ``D >= 1`` bet strategies of the portions.
        weights: Target convex weights (default equal).
        tilt: Exponent ``eta >= 0`` of the portion capitals in the weights.
        population_size: Population size ``N`` or ``None``.

    Returns:
        One tuple of ``D`` weights per draw; step ``t`` uses only
        ``X_1, ..., X_{t-1}``. The target weights are returned for steps
        that are not live.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-070], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    rules = _mixture_specs(specs)
    theta = _target_weights(weights, len(rules))
    eta = _tilt_value(tilt)
    x, n_pop = _setup(observations, population_size)
    _, used = _portfolio_path(
        x, _candidate_mean(m), n_pop, _spec_series(x, rules), theta, eta
    )
    return tuple(used)


@_equation("EQ-MEAS-PLAN-070")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="Appendix B.8, equation (48)",
    review="locator_checked",
    relation="background",
    note=(
        "No matching arbitrary predictable rule for reallocating capital among bets "
        "was located in the manuscript. Locator read in the archived arXiv copy."
    ),
)
@_scientific_method(
    "uncertis.srp_log_capital_from_rule",
    operation="stats.inference.log_test_supermartingale",
)
def srp_log_capital_from_rule(
    observations: Sequence[float],
    m: float,
    rule: SrpRule,
    *,
    population_size: int | None = None,
) -> tuple[float, ...]:
    """Return ``log K_t^SRP(m)`` for a rule that chooses weights and bets.

    The general form of equation (48): at live step ``t`` the rule is called
    with the past ``(X_1, ..., X_{t-1})`` and the null mean ``m_t`` and
    returns ``D_t >= 1`` pairs ``(theta_t^d, lambda_t^d)``. Because the rule
    sees only the past, the process is a nonnegative martingale at the mean;
    the weights must be convex and every bet must lie in
    ``[-1/(1 - m_t), 1/m_t]`` (checked). On steps where ``m_t`` is pinned at
    0 or 1 the rule is not called and the factor is one.

    Args:
        observations: Draws in ``[0, 1]``.
        m: Candidate mean in ``[0, 1]``.
        rule: Callable ``(previous, m_t)`` returning the ``(weight, bet)``
            pairs of the step.
        population_size: Population size ``N`` or ``None``.

    Returns:
        The log capital after each draw.

    Raises:
        ValueError: If an argument is out of range or the rule returns
            weights that are not convex or a bet out of range.

    References:
        [EQ-MEAS-PLAN-070], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    x, n_pop = _setup(observations, population_size)
    ms, kinds = _trajectory(x, _candidate_mean(m), n_pop)

    def portions(t: int, m_t: float) -> tuple[Sequence[float], Sequence[float]]:
        """Return the validated weights and bets of live step ``t``.

        Args:
            t: Zero-based step.
            m_t: Null mean of the step.

        Returns:
            The weights and the bets.

        References:
            [EQ-MEAS-PLAN-070].

        """
        return _checked_portions(rule(x[:t], m_t), m_t)

    return tuple(_rebalanced_path(x, ms, kinds, portions))


@_equation("EQ-MEAS-PLAN-064")
@_equation("EQ-MEAS-PLAN-070")
@_equation("EQ-MEAS-PLAN-071")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv:2010.09686, Section B.8",
    review="locator_checked",
    relation="background",
    note=(
        "Theorem 3 supplies hedged capital inversion. A matching self-financing "
        "rebalanced strategy and its confidence sequence were not located. Locator "
        "read in the archived arXiv copy."
    ),
)
@_scientific_method(
    "uncertis.srp_confidence_sequence",
    operation="stats.inference.bounded_mean_confidence_sequence",
)
def srp_confidence_sequence(
    observations: Sequence[float],
    alpha: float = 0.05,
    *,
    specs: Sequence[BetSpec] | None = None,
    kelly_points: int | None = None,
    weights: Sequence[float] | None = None,
    tilt: float = 0.0,
    population_size: int | None = None,
    grid_size: int = 400,
    running_intersection: bool = True,
) -> BettingSequence:
    """Return the confidence sequence ``{m : K_t^SRP(m) < 1/alpha}``.

    The portions are the strategies ``specs`` (default LBOW, ONS-m and
    aGRAPA) or, when ``kelly_points`` is given, the constant-bet grid of
    gKelly. By Ville's inequality the set covers the mean at all times with
    probability at least ``1 - alpha``. It is found on the grid ``m_j = j /
    grid_size`` and the hull of the passing points, widened by one cell on
    each side, is reported, as in
    :func:`uncertis.measurement.design.appendix_b_confidence_sequence`; the set of a
    rebalanced portfolio need not be an interval.

    Args:
        observations: Draws in ``[0, 1]``, in time order.
        alpha: Level in ``(0, 1)``.
        specs: The strategies of the portions (not with ``kelly_points``).
        kelly_points: Number ``G >= 2`` of constant-bet portions, or
            ``None``.
        weights: Target convex weights (default equal).
        tilt: Exponent ``eta >= 0`` of the portion capitals in the weights.
        population_size: Population size ``N`` or ``None``.
        grid_size: Number of grid cells, between 2 and 100000.
        running_intersection: Intersect the sets over time.

    Returns:
        The confidence sequence; ``bets`` is empty.

    Raises:
        ValueError: If an argument is out of range or both ``specs`` and
            ``kelly_points`` are given.

    References:
        [EQ-MEAS-PLAN-070], [EQ-MEAS-PLAN-071], [EQ-MEAS-PLAN-064],
        [REF-WAUDBY-SMITH-RAMDAS-2024, arXiv:2010.09686, Section B.8].

    """
    if specs is not None and kelly_points is not None:
        raise ValueError("give either specs or kelly_points, not both")
    x, n_pop = _setup(observations, population_size)
    level = _open_alpha(alpha)
    g = _count(grid_size, "grid_size", 2)
    if g > 100_000:
        raise ValueError("grid_size must not exceed 100000")
    eta = _tilt_value(tilt)
    if kelly_points is not None:
        count = _points(kelly_points, 2)
        theta = _target_weights(weights, count)
        series_of = _grid_series(count)
        name = "srp-grid"
    else:
        rules = _mixture_specs(
            specs
            if specs is not None
            else (BetSpec("lbow"), BetSpec("ons"), BetSpec("agrapa"))
        )
        theta = _target_weights(weights, len(rules))
        series_of = _spec_series(x, rules)
        name = "srp"

    def log_path(point: float) -> list[float]:
        """Return the log capital path of one grid point.

        Args:
            point: Candidate mean.

        Returns:
            The log capital after each draw.

        References:
            [EQ-MEAS-PLAN-070], [EQ-MEAS-PLAN-064].

        """
        return _portfolio_path(x, point, n_pop, series_of, theta, eta)[0]

    lows, ups = _invert_on_grid(
        [j / g for j in range(g + 1)], g, len(x), level, running_intersection, log_path
    )
    return BettingSequence(name, level, lows, ups, (), g, running_intersection)
