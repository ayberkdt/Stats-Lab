"""The value of a retest for a scalar conformity decision.

A scalar measurand ``q`` has a specification interval ``[L, U]`` (either end
may be open). After a first reading the posterior of ``q`` is normal; the
item is accepted or rejected, accepting a nonconforming item costing
``c_A`` and rejecting a conforming one ``c_R``. Instead of deciding now, one
more independent reading with noise standard deviation ``s_2`` may be bought
for ``c`` and the decision taken on the posterior after both readings; with a
flat prior and equal noise standard deviations that posterior mean is the
mean of the two readings (derived here).

*Expected cost after the retest.* Let the first posterior be
``N(m_1, v_1)`` and the second ``N(m_2, v_2)`` with
``1 / v_2 = 1 / v_1 + 1 / s_2^2``. The second posterior mean is normal,
``m_2 ~ N(m_1, v_1 - v_2)``, under the predictive law of the second reading,
and the Bayes action at ``m_2`` is "accept" exactly when the conformance
probability ``p(m_2)`` is at least ``c_A / (c_A + c_R)``. The expected loss
after the retest is therefore a one-dimensional integral of the smaller of
the two posterior expected losses against the normal density of ``m_2``, cut
at the end points of the accepted set so that each piece is smooth
[EQ-MEAS-CONF-062].

*Region of first readings where a retest pays.* The gain of the retest at a
first posterior mean is ``loss_now - (loss_after + c)``. The first readings
where it is positive are found by a scan and refined by Brent's method, and
under a normal prior the expected cost of the optional retest policy
(decide now where the gain is not positive, buy the reading where it is) is
the cost of deciding now less the gain integrated over that region
[EQ-MEAS-CONF-063]. :mod:`uncertis.engineering.risk.conformity.two_sided` holds the same
quantities for a two-sided interval by the bivariate normal distribution
function; this module has a single integral for an interval open at either
end and a flat prior.

References:
    [EQ-MEAS-CONF-062], [EQ-MEAS-CONF-063], [REF-RAIFFA-SCHLAIFER-1961],
    [REF-JCGM-106-2012, Section 9.4].

"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.engineering.risk.conformity.scalar import _legendre_rule
from uncertis.numerics.optimize import brent_root

__all__ = [
    "RetestCosts",
    "RetestProblem",
    "RetestRegion",
    "RetestValue",
    "retest_costs",
    "retest_region",
    "retest_value",
]

_STANDARD = NormalDist()
_CDF = _STANDARD.cdf
_REACH = 12.0
_ORDER = 16
_MAX_PANELS = 4000


@dataclass(frozen=True)
class RetestProblem:
    """A scalar specification, losses, noise levels and an optional prior.

    Args:
        lower: Lower limit ``L``, or ``None`` for an interval open below.
        upper: Upper limit ``U`` above ``L``, or ``None`` for open above.
        false_accept_loss: Positive loss ``c_A`` of accepting a
            nonconforming item.
        false_reject_loss: Positive loss ``c_R`` of rejecting a conforming
            item.
        first_noise_sd: Positive noise standard deviation of reading one.
        second_noise_sd: Positive noise standard deviation of reading two.
        retest_cost: Non-negative cost ``c`` of the second reading.
        prior_mean: Prior mean of the measurand, or ``None`` for a flat prior.
        prior_sd: Positive prior standard deviation, or ``None`` for a flat
            prior (give both or neither).

    Raises:
        ValueError: If a value is out of range, both limits are open, or only
            one of the prior values is given.

    References:
        [EQ-MEAS-CONF-062].

    """

    lower: float | None
    upper: float | None
    false_accept_loss: float
    false_reject_loss: float
    first_noise_sd: float
    second_noise_sd: float
    retest_cost: float = 0.0
    prior_mean: float | None = None
    prior_sd: float | None = None

    @_equation("EQ-MEAS-CONF-062")
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If a value is out of range.

        References:
            [EQ-MEAS-CONF-062]. No mathematical equation is evaluated.

        """
        if self.lower is None and self.upper is None:
            raise ValueError("at least one limit must be given")
        for name in ("lower", "upper", "prior_mean", "prior_sd"):
            value = getattr(self, name)
            if value is not None:
                require_finite_real(value, name=name)
        for name in (
            "false_accept_loss",
            "false_reject_loss",
            "first_noise_sd",
            "second_noise_sd",
            "retest_cost",
        ):
            require_finite_real(getattr(self, name), name=name)
        if self.lower is not None and self.upper is not None:
            if not self.lower < self.upper:
                raise ValueError("lower must be below upper")
        if self.false_accept_loss <= 0.0 or self.false_reject_loss <= 0.0:
            raise ValueError("the losses must be positive")
        if self.first_noise_sd <= 0.0 or self.second_noise_sd <= 0.0:
            raise ValueError("the noise standard deviations must be positive")
        if self.retest_cost < 0.0:
            raise ValueError("retest_cost must be non-negative")
        if (self.prior_mean is None) != (self.prior_sd is None):
            raise ValueError("give both prior_mean and prior_sd or neither")
        if self.prior_sd is not None and self.prior_sd <= 0.0:
            raise ValueError("prior_sd must be positive")

    @property
    @_equation("EQ-MEAS-CONF-062")
    def threshold(self) -> float:
        """Return the conformance probability at which accepting breaks even.

        Returns:
            ``c_A / (c_A + c_R)``; accept when the conformance probability is
            at least this.

        References:
            [EQ-MEAS-CONF-062].

        """
        return self.false_accept_loss / (
            self.false_accept_loss + self.false_reject_loss
        )


@cache
@_source("REF-DAVIS-RABINOWITZ-1984", where="Section 2.7", relation="background")
def _rule() -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the cached Gauss-Legendre rule used by the integrals.

    Returns:
        Nodes and weights on ``[-1, 1]``.

    References:
        [REF-DAVIS-RABINOWITZ-1984, Section 2.7]. No mathematical equation of
        the registry is evaluated.

    """
    return _legendre_rule(_ORDER)


@_equation("EQ-MEAS-CONF-001")
def _conformance(mean: float, sd: float, problem: RetestProblem) -> float:
    """Return ``P(L <= q <= U)`` for ``q ~ N(mean, sd^2)``.

    Args:
        mean: Posterior mean.
        sd: Positive posterior standard deviation.
        problem: Limits.

    Returns:
        The conformance probability.

    References:
        [EQ-MEAS-CONF-001].

    """
    upper = 1.0 if problem.upper is None else _CDF((problem.upper - mean) / sd)
    lower = 0.0 if problem.lower is None else _CDF((problem.lower - mean) / sd)
    return max(upper - lower, 0.0)


@_equation("EQ-MEAS-CONF-062")
def _bayes_loss(mean: float, sd: float, problem: RetestProblem) -> float:
    """Return the smaller of the posterior expected losses of the two actions.

    Args:
        mean: Posterior mean.
        sd: Positive posterior standard deviation.
        problem: Limits and losses.

    Returns:
        ``min(c_A (1 - p), c_R p)`` with ``p`` the conformance probability.

    References:
        [EQ-MEAS-CONF-062].

    """
    p = _conformance(mean, sd, problem)
    return min(problem.false_accept_loss * (1.0 - p), problem.false_reject_loss * p)


@_equation("EQ-MEAS-CONF-062")
def _accept_set(sd: float, problem: RetestProblem) -> tuple[float, float] | None:
    """Return the posterior means that are accepted when the posterior sd is ``sd``.

    The conformance probability is monotone in the mean for an open interval
    and unimodal and symmetric about the centre for a closed one, so the
    accepted posterior means form an interval.

    Args:
        sd: Positive posterior standard deviation.
        problem: Limits and losses.

    Returns:
        The accepted interval (an end may be infinite), or ``None`` when no
        posterior mean is accepted.

    References:
        [EQ-MEAS-CONF-062].

    """
    theta = problem.threshold
    if problem.lower is None:
        assert problem.upper is not None
        return (-math.inf, problem.upper - sd * _STANDARD.inv_cdf(theta))
    if problem.upper is None:
        return (problem.lower + sd * _STANDARD.inv_cdf(theta), math.inf)
    centre = 0.5 * (problem.lower + problem.upper)
    if _conformance(centre, sd, problem) < theta:
        return None

    def gap(h: float) -> float:
        """Return the conformance probability at ``centre + h`` less the bar.

        References:
            [EQ-MEAS-CONF-062].

        """
        return _conformance(centre + h, sd, problem) - theta

    reach = 0.5 * (problem.upper - problem.lower) + _REACH * sd
    half = brent_root(gap, 0.0, reach, tolerance=1e-14).root
    return (centre - half, centre + half)


@_source("REF-DAVIS-RABINOWITZ-1984", where="Section 2.7", relation="background")
def _integral(f: Callable[[float], float], a: float, b: float, scale: float) -> float:
    """Integrate a smooth function over a finite interval by Gauss-Legendre panels.

    Args:
        f: Integrand (a callable of one float).
        a: Lower end.
        b: Upper end.
        scale: Length on which the integrand changes appreciably; panels are
            1.5 scales wide.

    Returns:
        The integral, zero when ``b <= a``.

    References:
        [REF-DAVIS-RABINOWITZ-1984, Section 2.7]. No mathematical equation of
        the registry is evaluated.

    """
    if b <= a:
        return 0.0
    nodes, weights = _rule()
    panels = min(_MAX_PANELS, max(1, math.ceil((b - a) / (1.5 * scale))))
    h = (b - a) / panels
    half = 0.5 * h
    terms: list[float] = []
    for k in range(panels):
        mid = a + (k + 0.5) * h
        terms.extend(w * f(mid + half * x) for x, w in zip(nodes, weights, strict=True))
    return half * math.fsum(terms)


@_equation("EQ-MEAS-CONF-062")
def _loss_after(
    mean: float, var_now: float, var_after: float, problem: RetestProblem
) -> float:
    """Return the expected Bayes loss after a reading that sharpens the posterior.

    The current posterior is ``N(mean, var_now)``. The posterior mean after
    the reading is ``N(mean, var_now - var_after)`` and the posterior variance
    is ``var_after``. The expected loss is the integral of
    ``min(c_A (1 - p), c_R p)`` against that normal density, cut where the
    action changes [EQ-MEAS-CONF-062].

    Args:
        mean: Current posterior mean.
        var_now: Current posterior variance.
        var_after: Posterior variance after the reading, at most ``var_now``.
        problem: Limits and losses.

    Returns:
        The expected loss; the terminal loss at ``mean`` when nothing is
        learned.

    References:
        [EQ-MEAS-CONF-062].

    """
    if var_after >= var_now:
        return _bayes_loss(mean, math.sqrt(var_now), problem)
    sd_after = math.sqrt(var_after)
    kappa = math.sqrt(var_now - var_after)
    lo, hi = mean - _REACH * kappa, mean + _REACH * kappa
    accept = _accept_set(sd_after, problem)
    cuts = [lo, hi]
    if accept is not None:
        cuts = [lo, *[c for c in accept if lo < c < hi], hi]
    scale = min(kappa, sd_after)

    def loss(m: float) -> float:
        """Return the Bayes loss at a second posterior mean times its density.

        References:
            [EQ-MEAS-CONF-062].

        """
        z = (m - mean) / kappa
        return (
            _bayes_loss(m, sd_after, problem)
            * math.exp(-0.5 * z * z)
            / (kappa * math.sqrt(2.0 * math.pi))
        )

    return math.fsum(
        _integral(loss, x, y, scale) for x, y in zip(cuts[:-1], cuts[1:], strict=True)
    )


@_equation("EQ-MEAS-CONF-062")
def _first_posterior(
    first_reading: float, problem: RetestProblem
) -> tuple[float, float]:
    """Return the mean and variance of the posterior after the first reading.

    Args:
        first_reading: The reading ``y_1``.
        problem: Noise and prior.

    Returns:
        ``(m_1, v_1)``; a flat prior gives ``(y_1, s_1^2)``.

    References:
        [EQ-MEAS-CONF-062].

    """
    s1 = problem.first_noise_sd**2
    if problem.prior_sd is None or problem.prior_mean is None:
        return first_reading, s1
    t = problem.prior_sd**2
    v1 = 1.0 / (1.0 / t + 1.0 / s1)
    return v1 * (problem.prior_mean / t + first_reading / s1), v1


@_equation("EQ-MEAS-CONF-062")
def _after_variance(var_now: float, problem: RetestProblem) -> float:
    """Return the posterior variance after the second reading.

    Args:
        var_now: Posterior variance after the first reading.
        problem: Noise of the second reading.

    Returns:
        ``1 / (1 / v_1 + 1 / s_2^2)``.

    References:
        [EQ-MEAS-CONF-062].

    """
    return 1.0 / (1.0 / var_now + 1.0 / problem.second_noise_sd**2)


@dataclass(frozen=True)
class RetestCosts:
    """Expected costs of deciding now and of buying the second reading.

    Args:
        posterior_mean: Posterior mean after the first reading.
        posterior_sd: Posterior standard deviation after the first reading.
        action_now: ``"accept"`` or ``"reject"``, the Bayes action now.
        cost_now: Posterior expected loss of that action.
        cost_after: Expected loss after the second reading, without its cost.
        cost_with_retest: ``cost_after + retest_cost``.
        gain: ``cost_now - cost_with_retest``.
        retest_pays: Whether the gain is positive.
        sd_after_retest: Posterior standard deviation after both readings.

    References:
        [EQ-MEAS-CONF-062].

    """

    posterior_mean: float
    posterior_sd: float
    action_now: str
    cost_now: float
    cost_after: float
    cost_with_retest: float
    gain: float
    retest_pays: bool
    sd_after_retest: float


@_equation("EQ-MEAS-CONF-062")
@_source("REF-RAIFFA-SCHLAIFER-1961", where=None, relation="background")
@_scientific_method(
    "uncertis.retest_costs", operation="engineering.risk.retest_decision"
)
def retest_costs(first_reading: float, problem: RetestProblem) -> RetestCosts:
    """Return the cost of deciding now against buying one more reading.

    The first posterior is ``N(m_1, v_1)``; deciding now costs
    ``min(c_A (1 - p), c_R p)``; buying the second reading costs the expected
    Bayes loss at the second posterior (one integral over the predictive law
    of the second reading) plus the retest cost [EQ-MEAS-CONF-062].

    Args:
        first_reading: The first reading ``y_1``.
        problem: Specification, losses, noise levels and prior.

    Returns:
        The two expected costs and their difference.

    Raises:
        ValueError: If the reading is not a finite number.

    References:
        [EQ-MEAS-CONF-062], [REF-RAIFFA-SCHLAIFER-1961].

    """
    y = float(require_finite_real(first_reading, name="first_reading"))
    m1, v1 = _first_posterior(y, problem)
    sd1 = math.sqrt(v1)
    p = _conformance(m1, sd1, problem)
    accept_loss = problem.false_accept_loss * (1.0 - p)
    reject_loss = problem.false_reject_loss * p
    now = min(accept_loss, reject_loss)
    v2 = _after_variance(v1, problem)
    after = _loss_after(m1, v1, v2, problem)
    total = after + problem.retest_cost
    return RetestCosts(
        m1,
        sd1,
        "accept" if accept_loss <= reject_loss else "reject",
        now,
        after,
        total,
        now - total,
        now - total > 0.0,
        math.sqrt(v2),
    )


@dataclass(frozen=True)
class RetestRegion:
    """The first readings for which a retest pays.

    Args:
        intervals: Disjoint intervals of the first reading (ends may be
            infinite) where the gain is positive.
        window: Interval of first readings that was scanned; an end of
            ``intervals`` equal to an end of the window means the gain was
            still positive there.

    References:
        [EQ-MEAS-CONF-063].

    """

    intervals: tuple[tuple[float, float], ...]
    window: tuple[float, float]


@_equation("EQ-MEAS-CONF-063")
def _scan_window_means(
    problem: RetestProblem, half_width: float
) -> tuple[float, float]:
    """Return the window of first posterior means that is scanned.

    Args:
        problem: Specification, noise and prior.
        half_width: Half-width of the window in standard deviations.

    Returns:
        ``(low, high)`` of the first posterior mean.

    References:
        [EQ-MEAS-CONF-063].

    """
    if problem.prior_sd is not None and problem.prior_mean is not None:
        v1 = 1.0 / (1.0 / problem.prior_sd**2 + 1.0 / problem.first_noise_sd**2)
        spread = math.sqrt(problem.prior_sd**2 - v1)
        return (
            problem.prior_mean - half_width * spread,
            problem.prior_mean + half_width * spread,
        )
    ends = [x for x in (problem.lower, problem.upper) if x is not None]
    reach = half_width * problem.first_noise_sd
    return (min(ends) - reach, max(ends) + reach)


@_equation("EQ-MEAS-CONF-062")
def _reading_of_mean(mean: float, problem: RetestProblem) -> float:
    """Return the first reading whose first posterior mean is ``mean``.

    Args:
        mean: First posterior mean.
        problem: Noise and prior.

    Returns:
        ``y_1``; the identity for a flat prior.

    References:
        [EQ-MEAS-CONF-062].

    """
    if problem.prior_sd is None or problem.prior_mean is None:
        return mean
    t, s1 = problem.prior_sd**2, problem.first_noise_sd**2
    v1 = 1.0 / (1.0 / t + 1.0 / s1)
    return (mean / v1 - problem.prior_mean / t) * s1


@_equation("EQ-MEAS-CONF-063")
def _mean_intervals(
    problem: RetestProblem, grid_points: int, half_width: float
) -> tuple[list[tuple[float, float]], tuple[float, float]]:
    """Return the intervals of the first posterior mean where the gain is positive.

    Args:
        problem: Specification, losses, noise and prior.
        grid_points: Points of the scan.
        half_width: Half-width of the window in standard deviations.

    Returns:
        The intervals and the window.

    References:
        [EQ-MEAS-CONF-063].

    """
    window = _scan_window_means(problem, half_width)
    if problem.retest_cost == 0.0:
        return [(-math.inf, math.inf)], window
    v1 = (
        problem.first_noise_sd**2
        if problem.prior_sd is None
        else 1.0 / (1.0 / problem.prior_sd**2 + 1.0 / problem.first_noise_sd**2)
    )
    v2 = _after_variance(v1, problem)

    def gain(m: float) -> float:
        """Return the retest gain at a first posterior mean.

        References:
            [EQ-MEAS-CONF-063].

        """
        return _bayes_loss(m, math.sqrt(v1), problem) - (
            _loss_after(m, v1, v2, problem) + problem.retest_cost
        )

    lo, hi = window
    xs = [lo + (hi - lo) * i / (grid_points - 1) for i in range(grid_points)]
    gs = [gain(x) for x in xs]
    out: list[tuple[float, float]] = []
    start: float | None = xs[0] if gs[0] > 0.0 else None
    for i in range(1, grid_points):
        if (gs[i - 1] > 0.0) == (gs[i] > 0.0):
            continue
        root = brent_root(gain, xs[i - 1], xs[i], tolerance=1e-13).root
        if gs[i] > 0.0:
            start = root
        elif start is not None:
            out.append((start, root))
            start = None
    if start is not None:
        out.append((start, hi))
    return out, window


@_equation("EQ-MEAS-CONF-063")
def _region_of_readings(
    mean_ivs: list[tuple[float, float]],
    window: tuple[float, float],
    problem: RetestProblem,
) -> RetestRegion:
    """Convert intervals of the first posterior mean into intervals of readings.

    Args:
        mean_ivs: Intervals of the first posterior mean.
        window: Scanned window of the first posterior mean.
        problem: Noise and prior.

    Returns:
        The region in first readings.

    References:
        [EQ-MEAS-CONF-063].

    """
    readings = tuple(
        (
            -math.inf if a == -math.inf else _reading_of_mean(a, problem),
            math.inf if b == math.inf else _reading_of_mean(b, problem),
        )
        for a, b in mean_ivs
    )
    return RetestRegion(
        readings,
        (_reading_of_mean(window[0], problem), _reading_of_mean(window[1], problem)),
    )


@_equation("EQ-MEAS-CONF-063")
@_scientific_method(
    "uncertis.retest_region", operation="engineering.risk.retest_decision"
)
def retest_region(
    problem: RetestProblem, *, grid_points: int = 401, half_width: float = 9.0
) -> RetestRegion:
    """Return the first readings where buying the second reading pays.

    The gain is scanned on ``grid_points`` first posterior means over a window
    (the prior spread of the first posterior mean, or the limits widened by
    ``half_width`` first-reading standard deviations for a flat prior) and the
    sign changes are refined by Brent's method; an interval narrower than the
    grid spacing can be missed, so raise ``grid_points`` for a narrow
    specification. With a zero retest cost the second reading never hurts and
    the region is the whole line [EQ-MEAS-CONF-063].

    Args:
        problem: Specification, losses, noise levels and prior.
        grid_points: Scan points, at least 21.
        half_width: Window half-width in standard deviations, positive.

    Returns:
        The intervals of first readings and the scanned window.

    Raises:
        ValueError: If ``grid_points`` is below 21 or ``half_width`` is not
            positive.

    References:
        [EQ-MEAS-CONF-063].

    """
    if grid_points < 21:
        raise ValueError("grid_points must be at least 21")
    if not half_width > 0.0:
        raise ValueError("half_width must be positive")
    mean_ivs, window = _mean_intervals(problem, grid_points, half_width)
    return _region_of_readings(mean_ivs, window, problem)


@dataclass(frozen=True)
class RetestValue:
    """Expected costs of one reading, of two readings and of the optional second.

    Args:
        expected_cost_one_reading: Expected loss of deciding after the first
            reading.
        expected_cost_always_retest: Expected loss after two readings plus the
            retest cost.
        expected_cost_optional_retest: Expected loss plus retest cost when the
            second reading is bought exactly where it pays.
        value_of_option: ``one - optional``, never negative.
        value_of_always: ``one - always``, negative when the retest is too
            dear to buy for every item.
        probability_retest: Probability that the first reading falls where
            the retest is bought.
        retest_intervals: Intervals of the first reading where it is bought.

    References:
        [EQ-MEAS-CONF-063].

    """

    expected_cost_one_reading: float
    expected_cost_always_retest: float
    expected_cost_optional_retest: float
    value_of_option: float
    value_of_always: float
    probability_retest: float
    retest_intervals: tuple[tuple[float, float], ...]


@_equation("EQ-MEAS-CONF-063")
@_source("REF-RAIFFA-SCHLAIFER-1961", where=None, relation="background")
@_scientific_method("uncertis.retest_value", operation="engineering.risk.retest_value")
def retest_value(
    problem: RetestProblem, *, grid_points: int = 401, half_width: float = 9.0
) -> RetestValue:
    """Value the second reading before the first is taken, under a normal prior.

    The first posterior mean is ``N(mu, tau^2 - v_1)``. The expected cost of
    one reading is the one-step integral of the Bayes loss against it, the
    expected cost after two readings the same with ``v_2``, and the optional
    policy's cost is the cost of one reading less the integral of the gain
    over the retest region, cut at the accept boundaries of the first stage
    [EQ-MEAS-CONF-063].

    Args:
        problem: Specification with a prior (``prior_mean`` and ``prior_sd``).
        grid_points: Scan points of the region, at least 21.
        half_width: Window half-width in standard deviations.

    Returns:
        The expected costs, the value of the option and the retest region.

    Raises:
        ValueError: If the problem has no prior or an option is invalid.

    References:
        [EQ-MEAS-CONF-063], [REF-RAIFFA-SCHLAIFER-1961].

    """
    if problem.prior_sd is None or problem.prior_mean is None:
        raise ValueError("the value of a retest before reading needs a prior")
    if grid_points < 21 or not half_width > 0.0:
        raise ValueError("grid_points must be at least 21 and half_width positive")
    mu, t = problem.prior_mean, problem.prior_sd**2
    s1 = problem.first_noise_sd**2
    v1 = 1.0 / (1.0 / t + 1.0 / s1)
    v2 = _after_variance(v1, problem)
    spread = math.sqrt(t - v1)
    one = _loss_after(mu, t, v1, problem)
    always = _loss_after(mu, t, v2, problem) + problem.retest_cost
    mean_ivs, window = _mean_intervals(problem, grid_points, half_width)
    accept = _accept_set(math.sqrt(v1), problem)
    sd1 = math.sqrt(v1)

    def weighted_gain(m: float) -> float:
        """Return the gain at a first posterior mean times its density.

        References:
            [EQ-MEAS-CONF-063].

        """
        z = (m - mu) / spread
        gain = _bayes_loss(m, sd1, problem) - (
            _loss_after(m, v1, v2, problem) + problem.retest_cost
        )
        return gain * math.exp(-0.5 * z * z) / (spread * math.sqrt(2.0 * math.pi))

    total = 0.0
    probability = 0.0
    scale = min(spread, math.sqrt(v2))
    for a, b in mean_ivs:
        probability += _CDF((b - mu) / spread) - _CDF((a - mu) / spread)
        lo, hi = max(a, mu - _REACH * spread), min(b, mu + _REACH * spread)
        cuts = [lo, hi]
        if accept is not None:
            cuts = [lo, *[c for c in accept if lo < c < hi], hi]
        total += math.fsum(
            _integral(weighted_gain, x, y, scale)
            for x, y in zip(cuts[:-1], cuts[1:], strict=True)
        )
    readings = _region_of_readings(mean_ivs, window, problem)
    return RetestValue(
        one,
        always,
        one - total,
        total,
        one - always,
        probability,
        readings.intervals,
    )
