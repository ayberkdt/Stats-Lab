"""Checks that find a failure by its age and a Brownian drift in pieces.

Two extensions of :mod:`uncertis.measurement.traceability.oot_frailty_imperfect` and
:mod:`uncertis.measurement.traceability.oot_interval_brownian` for the time to
out-of-tolerance of an instrument.

Detection that depends on the age of the failure. The instrument is checked at
``tau, 2 tau, ...``; a failure that happened at the time ``x`` is found at the
check ``j tau >= x`` independently with probability ``p(j tau - x)``, the
probability being a function of the time since the failure. The instrument is
replaced when a failure is found or at the age ``T``, and a replacement takes
a downtime:

- :class:`AgeDetection` is the stated increasing function
  ``p(a) = p_inf - (p_inf - p_0) exp(-a / s)`` of the age ``a`` of the failure
  [EQ-MEAS-TRC-090];
- :func:`aged_checked_cycle` gives the expected length of a cycle, the
  expected undetected time and the expected cost, with a sum over the checks
  after the failure inside the integral over the time of the failure
  [EQ-MEAS-TRC-090];
- :func:`aged_checked_cost_rate` is the long-run cost rate by the
  renewal-reward theorem and :func:`optimal_aged_checked_age` its minimizer
  over the age [EQ-MEAS-TRC-091]; with a constant function they are
  :func:`uncertis.measurement.traceability.oot_frailty_imperfect.imperfect_checked_cost_rate`;
- :func:`simulate_aged_checked_replacement` is a seeded renewal simulation
  used as a check, never as an expected value.

A Brownian drift in pieces. The error is ``e(t) = e(0) + int mu(s) ds +
int sigma(s) dW(s)`` with a drift rate ``mu_k`` and a diffusion ``sigma_k`` on
the piece ``k`` between the known times ``b_{k-1}`` and ``b_k``:

- :func:`piecewise_brownian_loglikelihood` is the log-likelihood of the
  increments of calibration histories, each Gaussian with the mean and
  variance added over the pieces it covers [EQ-MEAS-TRC-092];
- :func:`fit_piecewise_brownian` maximizes it by Fisher scoring, with
  standard errors [EQ-MEAS-TRC-093]; with one piece it is
  :func:`uncertis.measurement.traceability.oot_interval_brownian.fit_brownian_drift`;
- :func:`piecewise_brownian_stay_probability` is the probability that the
  error stays inside two limits up to a time, by a recursion of the killed
  density over the pieces [EQ-MEAS-TRC-094]; with one piece it is
  :func:`uncertis.measurement.traceability.oot_interval_brownian.brownian_stay_probability`.

Assumptions:
    For the policy a Weibull time to failure, checks that find a failure
    independently with a probability that depends only on its age, a failure
    that does not stop the use of the instrument until it is found and
    renewal to an as-good-as-new instrument. For the drift independent
    instruments, errors read without noise, the first reading of a history
    taken as given, pieces whose times are known and independent Gaussian
    increments.

Common pitfalls:
    - A detection probability that grows with the age of the failure makes
      the first check after a failure the weakest; the constant probability
      that matches the mean detection of the cycle is not the same policy,
      because a failure just before a check is found with ``p_0`` there.
    - The cost rate is not smooth in the age: it has a kink at every multiple
      of the check interval, and the minimum can sit at a check.
    - Pieces of the drift are identified only from increments that overlap
      them; a piece with fewer than two overlapping increments is refused. An
      increment that straddles a break carries information on both pieces at
      once, so the pieces are not estimated one by one.
    - The recursion over the pieces uses a grid in the band; pieces so short
      that their spread is much smaller than the band need many grid panels
      and are refused beyond eighty panels instead of evaluated coarsely.
    - The break times are taken as known here, and a fit with a wrong break is
      biased in both neighbouring pieces; one break time of two pieces is
      estimated in :mod:`uncertis.measurement.traceability.oot_stay_uncertainty_break`.

References:
    [EQ-MEAS-TRC-031], [EQ-MEAS-TRC-032], [EQ-MEAS-TRC-072],
    [EQ-MEAS-TRC-073], [EQ-MEAS-TRC-090], [EQ-MEAS-TRC-091],
    [EQ-MEAS-TRC-092], [EQ-MEAS-TRC-093], [EQ-MEAS-TRC-094].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.core._checks import positive_real as _positive
from uncertis.core._checks import seeded_generator
from uncertis.measurement.traceability.drift_nonlinear import DriftHistory
from uncertis.measurement.traceability.oot_cure_checked import (
    _golden,
    _mean_min,
    _survival,
)
from uncertis.measurement.traceability.oot_frailty_imperfect import (
    ImperfectCheckCosts,
    ImperfectCheckedCycle,
    OptimalImperfectCheckedAge,
    _probability,
)
from uncertis.measurement.traceability.oot_interval_brownian import (
    brownian_stay_probability,
)
from uncertis.measurement.traceability.oot_noisy_replacement import (
    ReplacementSimulation,
)

__all__ = [
    "AgeDetection",
    "PiecewiseBrownianFit",
    "aged_checked_cost_rate",
    "aged_checked_cycle",
    "fit_piecewise_brownian",
    "optimal_aged_checked_age",
    "piecewise_brownian_loglikelihood",
    "piecewise_brownian_stay_probability",
    "simulate_aged_checked_replacement",
]

_MAX_CHECKS = 300
_CELL_ORDER = 12
_PANEL_ORDER = 10
_TINY_Q = 1e-18
_MAX_PANELS = 80
_BAND_ORDER = 8


@cache
@_equation("EQ-MEAS-TRC-090")
def _legendre_rule(order: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the Gauss-Legendre nodes and weights on ``[-1, 1]``.

    Args:
        order: Number of nodes.

    Returns:
        ``(nodes, weights)``, found by Newton iteration on the Legendre
        polynomial.

    References:
        [EQ-MEAS-TRC-090]. Classical Gauss-Legendre rule (not read), checked
        by the integration of polynomials in the tests.

    """
    nodes: list[float] = []
    weights: list[float] = []
    for i in range(order):
        x = math.cos(math.pi * (i + 0.75) / (order + 0.5))
        dp = 1.0
        for _ in range(100):
            p0, p1 = 1.0, x
            for k in range(2, order + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = order * (x * p1 - p0) / (x * x - 1.0)
            step = p1 / dp
            x -= step
            if abs(step) < 1e-16:
                break
        p0, p1 = 1.0, x
        for k in range(2, order + 1):
            p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        dp = order * (x * p1 - p0) / (x * x - 1.0)
        nodes.append(x)
        weights.append(2.0 / ((1.0 - x * x) * dp * dp))
    return tuple(nodes), tuple(weights)


# ------------------------------------------------- age-dependent detection


@dataclass(frozen=True)
class AgeDetection:
    """Probability that a check finds a failure, as a function of its age.

    The probability that a check finds a failure that happened ``a`` time
    units earlier is ``p(a) = limit - (limit - initial) exp(-a / time_constant)``,
    increasing from ``initial`` at ``a = 0`` to ``limit`` [EQ-MEAS-TRC-090].
    With ``initial = limit`` it is the constant probability of
    :mod:`uncertis.measurement.traceability.oot_frailty_imperfect`.

    Args:
        initial: Probability ``p_0`` at age zero, in ``[0, 1]``.
        limit: Probability ``p_inf`` for a long-standing failure, in
            ``[initial, 1]``.
        time_constant: Time constant ``s`` of the rise, positive.

    Raises:
        ValueError: If a value is out of range or ``limit < initial``.

    References:
        [EQ-MEAS-TRC-090]. No mathematical equation is evaluated.

    """

    initial: float
    limit: float
    time_constant: float = 1.0

    @_equation("EQ-MEAS-TRC-090")
    def __post_init__(self) -> None:
        """Validate the parameters.

        Raises:
            ValueError: If a value is out of range or ``limit < initial``.

        References:
            [EQ-MEAS-TRC-090]. No mathematical equation is evaluated.

        """
        p0 = _probability(self.initial, "initial")
        p1 = _probability(self.limit, "limit")
        if p1 < p0:
            raise ValueError("limit must not be below initial")
        object.__setattr__(self, "initial", p0)
        object.__setattr__(self, "limit", p1)
        object.__setattr__(
            self, "time_constant", _positive(self.time_constant, "time_constant")
        )

    @_equation("EQ-MEAS-TRC-090")
    @_scientific_method(
        "uncertis.age_detection.probability",
        operation="measurement.traceability.detection_probability",
    )
    def probability(self, age: float) -> float:
        """Return the detection probability for a failure of a given age.

        Args:
            age: Non-negative time since the failure.

        Returns:
            ``limit - (limit - initial) exp(-age / time_constant)``.

        References:
            [EQ-MEAS-TRC-090].

        """
        return self.limit - (self.limit - self.initial) * math.exp(
            -age / self.time_constant
        )


@_equation("EQ-MEAS-TRC-090")
def _failure_nodes(
    t: float, tau: float, m: int, eta: float, beta: float
) -> list[tuple[float, float, int]]:
    """Return quadrature nodes ``(x, weight, check index)`` of the failure time.

    The weights integrate the Weibull law over ``(0, m tau]``. Cell ``i``
    (``(i-1) tau < x <= i tau``) is integrated by Gauss-Legendre on the
    density with the weights rescaled to the exact probability of the cell;
    the first cell is cut into panels whose lengths halve towards zero, where
    the density is not smooth, and the mass below ``eta (1e-12)^(1/beta)``
    sits at one node with its exact probability.

    Args:
        t: Replacement age.
        tau: Check interval.
        m: Number of checks before the age.
        eta: Weibull scale.
        beta: Weibull shape.

    Returns:
        The nodes, with the check index ``i`` of the cell of each.

    References:
        [EQ-MEAS-TRC-090] (derived here).

    """
    nodes: list[tuple[float, float, int]] = []

    def panel(a: float, b: float, order: int, cell: int) -> None:
        """Add the nodes of one panel with the exact panel probability.

        Args:
            a: Left end.
            b: Right end.
            order: Number of Gauss-Legendre nodes.
            cell: Index of the check cell that contains the panel.

        References:
            [EQ-MEAS-TRC-090].

        """
        xs, ws = _legendre_rule(order)
        pts: list[float] = []
        raw: list[float] = []
        for z, w in zip(xs, ws, strict=True):
            x = 0.5 * (a + b) + 0.5 * (b - a) * z
            h = (x / eta) ** beta
            f = beta / eta * (x / eta) ** (beta - 1.0) * math.exp(-h)
            pts.append(x)
            raw.append(0.5 * (b - a) * w * f)
        mass = _survival(a, eta, beta) - _survival(b, eta, beta)
        total = math.fsum(raw)
        if total <= 0.0:
            return
        for x, r in zip(pts, raw, strict=True):
            nodes.append((x, r * mass / total, cell))

    cut = eta * 1e-12 ** (1.0 / beta)
    edge = tau
    while edge > cut and edge > tau * 2.0**-60:
        panel(0.5 * edge, edge, _PANEL_ORDER, 1)
        edge *= 0.5
    head = _survival(0.0, eta, beta) - _survival(edge, eta, beta)
    if head > 0.0:
        nodes.append((0.5 * edge, head, 1))
    for i in range(2, m + 1):
        if _survival((i - 1) * tau, eta, beta) < 1e-30:
            break
        panel((i - 1) * tau, i * tau, _CELL_ORDER, i)
    return nodes


@_equation("EQ-MEAS-TRC-090")
@_scientific_method(
    "uncertis.aged_checked_cycle",
    operation="measurement.traceability.checked_replacement_cycle",
)
def aged_checked_cycle(
    age: float,
    interval: float,
    detection: AgeDetection,
    eta: float,
    beta: float,
    costs: ImperfectCheckCosts,
) -> ImperfectCheckedCycle:
    """Return the expected cycle when detection depends on the age of the failure.

    A failure at ``x`` in the cell ``((i-1) tau, i tau]`` is checked at
    ``i tau, (i+1) tau, ...`` up to ``m tau`` with ``m = floor(T / tau)``, at
    the ages ``u, u + tau, ...`` of the failure, ``u = i tau - x``. With
    ``p_n = p(u + n tau)`` and ``q_n = prod_{k<n} (1 - p_k)`` the failure is
    found at the check ``i + n`` with probability ``q_n p_n`` and not found by
    the age with probability ``q_{m-i+1}``, so given ``x`` the expected end of
    the cycle is ``tau sum_{n<=m-i} (i + n) q_n p_n + T q_{m-i+1}`` and the
    detection probability ``sum_{n<=m-i} q_n p_n``; prefix sums give each in
    one pass over the checks. The cycle is integrated over the Weibull density
    of ``x`` by Gauss-Legendre rules (first cell graded towards zero); a
    failure after the last check but before ``T``, or none, ends it at ``T``.
    The undetected time is ``E[U] = L - E[min(X, T)]`` and the cost is
    ``c_r + c_o F(T) + c_u E[U] + c_d (d_d P_d + d_p (1 - P_d))``
    [EQ-MEAS-TRC-090] (derived here).

    Args:
        age: Replacement age ``T``, positive and finite.
        interval: Time ``tau`` between checks, positive.
        detection: The detection probability as a function of the age of the
            failure.
        eta: Weibull scale of the time to failure.
        beta: Weibull shape.
        costs: The costs and downtimes.

    Returns:
        The expected cycle.

    Raises:
        ValueError: If an argument is invalid or there would be more than
            three hundred checks.

    References:
        [EQ-MEAS-TRC-090].

    """
    scale = _positive(eta, "eta")
    shape = _positive(beta, "beta")
    tau = _positive(interval, "interval")
    t = _positive(age, "age")
    if math.isinf(t):
        raise ValueError("age must be finite")
    m = int(t / tau)
    if m > _MAX_CHECKS:
        raise ValueError("too many checks; use a larger interval")
    length = t * _survival(m * tau, scale, shape)
    found = 0.0
    nodes = _failure_nodes(t, tau, m, scale, shape) if m > 0 else []
    for x, w, i in nodes:
        u = i * tau - x
        n_max = m - i
        q = 1.0
        c0 = c1 = 0.0
        for n in range(n_max + 1):
            p_n = detection.probability(u + n * tau)
            c = q * p_n
            c0 += c
            c1 += n * c
            q *= 1.0 - p_n
            if q < _TINY_Q:
                q = 0.0
                break
        length += w * (tau * (i * c0 + c1) + t * q)
        found += w * c0
    found = min(found, 1.0)
    fail = -math.expm1(-((t / scale) ** shape))
    undetected = max(length - _mean_min(t, scale, shape), 0.0)
    down = costs.downtime_detected * found
    down += costs.downtime_preventive * (1.0 - found)
    cost = (
        costs.replacement_cost
        + costs.failure_cost * fail
        + costs.undetected_cost_rate * undetected
        + costs.downtime_cost_rate * down
    )
    return ImperfectCheckedCycle(
        operating_length=length,
        length=length + down,
        undetected=undetected,
        failure_probability=fail,
        detected_probability=found,
        expected_cost=cost,
    )


@_equation("EQ-MEAS-TRC-091")
@_scientific_method(
    "uncertis.aged_checked_cost_rate",
    operation="measurement.traceability.age_policy_cost_rate",
)
def aged_checked_cost_rate(
    age: float,
    interval: float,
    detection: AgeDetection,
    eta: float,
    beta: float,
    costs: ImperfectCheckCosts,
) -> float:
    """Return the long-run cost per unit time of the age-dependent policy.

    The cost rate is the expected cost of a cycle over its expected length
    including the downtime (renewal-reward theorem, classical and not read
    here, checked by simulation) [EQ-MEAS-TRC-091].

    Args:
        age: Replacement age, positive and finite.
        interval: Time between checks, positive.
        detection: The detection probability as a function of the age of the
            failure.
        eta: Weibull scale.
        beta: Weibull shape.
        costs: The costs and downtimes.

    Returns:
        The cost rate.

    Raises:
        ValueError: If an argument is invalid.

    References:
        [EQ-MEAS-TRC-091].

    """
    cyc = aged_checked_cycle(age, interval, detection, eta, beta, costs)
    return cyc.expected_cost / cyc.length


@_equation("EQ-MEAS-TRC-091")
@_scientific_method(
    "uncertis.optimal_aged_checked_age",
    operation="measurement.traceability.optimal_checked_replacement_age",
)
def optimal_aged_checked_age(
    interval: float,
    detection: AgeDetection,
    eta: float,
    beta: float,
    costs: ImperfectCheckCosts,
    *,
    max_age: float | None = None,
) -> OptimalImperfectCheckedAge:
    """Find the replacement age that minimizes the cost rate.

    The cost rate is evaluated on 160 ages with ``(T / eta)^beta`` log-spaced
    between ``1e-6`` and ``20``, together with the multiples of the interval in
    that range, restricted to at most three hundred checks. The best point is
    refined between its neighbours by the multiples of the interval inside the
    bracket and a golden-section minimum on the cell around the best of them.
    The rate has a kink at every multiple of the interval, so the minimum can
    be at a check, and it can jump there when the two downtimes differ; the
    minimizer is then the limit from the left. Run to detection is not a
    candidate (the age is finite); an age at the end of the range is reported
    as ``finite_minimum = False`` [EQ-MEAS-TRC-091].

    Args:
        interval: Time between checks, positive.
        detection: The detection probability as a function of the age of the
            failure.
        eta: Weibull scale.
        beta: Weibull shape.
        costs: The costs and downtimes.
        max_age: Policy maximum age, positive, or ``None``.

    Returns:
        The recommendation for a person to review, with
        ``run_to_detection_rate`` set to ``inf`` (not evaluated).

    Raises:
        ValueError: If an argument is invalid.

    References:
        [EQ-MEAS-TRC-091].

    """
    scale = _positive(eta, "eta")
    shape = _positive(beta, "beta")
    tau = _positive(interval, "interval")
    cap = None if max_age is None else _positive(max_age, "max_age")
    top_age = min(scale * 20.0 ** (1.0 / shape), (_MAX_CHECKS + 0.999) * tau)
    if cap is not None:
        top_age = min(top_age, cap)

    def rate(t: float) -> float:
        """Return the cost rate at an age.

        Args:
            t: Replacement age.

        Returns:
            The cost rate of the policy.

        References:
            [EQ-MEAS-TRC-091].

        """
        return aged_checked_cost_rate(t, tau, detection, scale, shape, costs)

    n_grid = 160
    lo = scale * (1e-6) ** (1.0 / shape)
    lo = min(lo, 0.5 * top_age)
    ages = {lo * (top_age / lo) ** (i / (n_grid - 1)) for i in range(n_grid)}
    ages.update(j * tau for j in range(1, int(top_age / tau) + 1))
    grid = sorted(a for a in ages if a <= top_age)
    values = [rate(a) for a in grid]
    i_best = min(range(len(grid)), key=lambda i: values[i])
    finite = i_best < len(grid) - 1
    best_age, best_rate = grid[i_best], values[i_best]
    pts = {grid[max(i_best - 1, 0)], grid[min(i_best + 1, len(grid) - 1)], best_age}
    first = int(min(pts) / tau) + 1
    last = int(max(pts) / tau)
    if 0 < last - first + 1 <= 300:
        pts.update(j * tau for j in range(first, last + 1))
    sub = sorted(pts)
    sub_vals = [rate(a) for a in sub]
    j_best = min(range(len(sub)), key=lambda j: sub_vals[j])
    best_age, best_rate = sub[j_best], sub_vals[j_best]
    a_lo = sub[max(j_best - 1, 0)]
    b_hi = sub[min(j_best + 1, len(sub) - 1)]
    if b_hi > a_lo:
        arg, val = _golden(rate, a_lo, b_hi, 1e-14 * b_hi)
        if val < best_rate:
            best_age, best_rate = arg, val
    capped = cap is not None and best_age >= cap * (1.0 - 1e-12)
    ratio = best_age / tau
    return OptimalImperfectCheckedAge(
        age=best_age,
        cost_rate=best_rate,
        failure_probability=-math.expm1(-((best_age / scale) ** shape)),
        run_to_detection_rate=math.inf,
        finite_minimum=finite and not capped,
        at_check=abs(ratio - round(ratio)) < 1e-9 * max(1.0, ratio),
        capped=capped,
    )


@_equation("EQ-MEAS-TRC-091")
@_scientific_method(
    "uncertis.simulate_aged_checked_replacement",
    operation="measurement.traceability.age_policy_simulation",
)
def simulate_aged_checked_replacement(
    age: float,
    interval: float,
    detection: AgeDetection,
    eta: float,
    beta: float,
    costs: ImperfectCheckCosts,
    *,
    n_cycles: int,
    seed: int,
) -> ReplacementSimulation:
    """Simulate the renewal process with detection that depends on the age.

    Each cycle draws a Weibull time to failure ``X`` by inversion. If
    ``X > T`` the cycle ends at ``T`` with the preventive downtime. Otherwise
    each check ``j tau`` after the failure and not after ``T`` finds it with a
    Bernoulli draw of probability ``p(j tau - X)``; the cycle ends at the first
    check that finds it (detected downtime) or, if none does, at ``T``.

    Args:
        age: Replacement age, positive and finite.
        interval: Time between checks, positive.
        detection: The detection probability as a function of the age of the
            failure.
        eta: Weibull scale.
        beta: Weibull shape.
        costs: The costs and downtimes.
        n_cycles: Number of cycles, at least 2.
        seed: Seed of the random source.

    Returns:
        The simulated cost rate with a delta-method standard error.

    Raises:
        ValueError: If an argument is invalid.

    References:
        [EQ-MEAS-TRC-091] (a check, never an expected value).

    """
    t = _positive(age, "age")
    tau = _positive(interval, "interval")
    scale = _positive(eta, "eta")
    shape = _positive(beta, "beta")
    if n_cycles < 2:
        raise ValueError("n_cycles must be at least 2")
    rng = seeded_generator(seed)
    m = math.floor(t / tau)
    sum_c = sum_l = sum_cc = sum_ll = sum_cl = 0.0
    fails = 0
    for _ in range(n_cycles):
        x = scale * (-math.log(1.0 - rng.random())) ** (1.0 / shape)
        end = t
        found = False
        if x <= m * tau:
            for j in range(max(math.ceil(x / tau), 1), m + 1):
                if rng.random() < detection.probability(j * tau - x):
                    end = j * tau
                    found = True
                    break
        down = costs.downtime_detected if found else costs.downtime_preventive
        c = costs.replacement_cost + costs.downtime_cost_rate * down
        if x <= t:
            c += costs.failure_cost + costs.undetected_cost_rate * (end - x)
            fails += 1
        length = end + down
        sum_c += c
        sum_l += length
        sum_cc += c * c
        sum_ll += length * length
        sum_cl += c * length
    n = float(n_cycles)
    mc, ml = sum_c / n, sum_l / n
    rate = mc / ml
    var_c = (sum_cc / n - mc * mc) * n / (n - 1.0)
    var_l = (sum_ll / n - ml * ml) * n / (n - 1.0)
    cov = (sum_cl / n - mc * ml) * n / (n - 1.0)
    var_rate = (var_c - 2.0 * rate * cov + rate * rate * var_l) / (n * ml * ml)
    return ReplacementSimulation(
        cost_rate=rate,
        standard_error=math.sqrt(max(var_rate, 0.0)),
        failure_fraction=fails / n,
        n_cycles=n_cycles,
    )


# ------------------------------------------------- Brownian drift in pieces


@_equation("EQ-MEAS-TRC-092")
def _check_breaks(breaks: Sequence[float]) -> tuple[float, ...]:
    """Validate and return the break times between the pieces.

    Args:
        breaks: Strictly increasing positive times.

    Returns:
        The breaks as a tuple of floats.

    Raises:
        ValueError: If a break is not positive or finite, or they do not
            increase.

    References:
        [EQ-MEAS-TRC-092]. No mathematical equation is evaluated.

    """
    out = tuple(_positive(b, "break") for b in breaks)
    if any(math.isinf(b) for b in out):
        raise ValueError("breaks must be finite")
    if any(b2 <= b1 for b1, b2 in zip(out, out[1:], strict=False)):
        raise ValueError("breaks must be strictly increasing")
    return out


@_equation("EQ-MEAS-TRC-092")
def _overlaps(
    start: float, stop: float, breaks: tuple[float, ...]
) -> tuple[float, ...]:
    """Return the length of ``(start, stop]`` inside each piece.

    Args:
        start: Start of the interval.
        stop: End of the interval.
        breaks: The break times.

    Returns:
        One overlap per piece (``len(breaks) + 1`` of them).

    References:
        [EQ-MEAS-TRC-092].

    """
    edges = (0.0, *breaks, math.inf)
    return tuple(
        max(0.0, min(stop, hi) - max(start, lo))
        for lo, hi in zip(edges[:-1], edges[1:], strict=True)
    )


@_equation("EQ-MEAS-TRC-092")
def _piece_increments(
    histories: Sequence[DriftHistory], breaks: tuple[float, ...]
) -> list[tuple[tuple[float, ...], float]]:
    """Return ``(overlaps, increment)`` for every increment of the histories.

    Args:
        histories: Histories with at least two readings each.
        breaks: The break times.

    Returns:
        The overlap of every increment with every piece and its change.

    Raises:
        ValueError: If there are no histories, a history has fewer than two
            readings or its times are not strictly increasing.

    References:
        [EQ-MEAS-TRC-092].

    """
    if not histories:
        raise ValueError("at least one history is required")
    out: list[tuple[tuple[float, ...], float]] = []
    for h in histories:
        if len(h.times) < 2:
            raise ValueError("every history needs at least two readings")
        for k in range(1, len(h.times)):
            if h.times[k] <= h.times[k - 1]:
                raise ValueError("reading times must be strictly increasing")
            out.append(
                (
                    _overlaps(h.times[k - 1], h.times[k], breaks),
                    h.deviations[k] - h.deviations[k - 1],
                )
            )
    return out


@_equation("EQ-MEAS-TRC-092")
@_scientific_method(
    "uncertis.piecewise_brownian_loglikelihood",
    operation="measurement.traceability.oot_drift_loglikelihood",
)
def piecewise_brownian_loglikelihood(
    histories: Sequence[DriftHistory],
    breaks: Sequence[float],
    drifts: Sequence[float],
    sigmas: Sequence[float],
) -> float:
    """Return the log-likelihood of histories of a Brownian drift in pieces.

    An increment between two readings covers the pieces with the overlaps
    ``o_k``; it is Gaussian with the mean ``sum_k o_k mu_k`` and the variance
    ``V = sum_k o_k sigma_k^2``, and the log-likelihood is
    ``-sum [log(2 pi V) / 2 + (dy - mean)^2 / (2 V)]`` over all increments of
    all histories, conditional on the first reading of each [EQ-MEAS-TRC-092].

    Args:
        histories: Histories (times since adjustment and readings).
        breaks: The ``K - 1`` increasing times between the pieces.
        drifts: The ``K`` drift rates.
        sigmas: The ``K`` positive diffusions.

    Returns:
        The log-likelihood.

    Raises:
        ValueError: If the numbers of parameters do not match the breaks, a
            diffusion is not positive or the histories are invalid.

    References:
        [EQ-MEAS-TRC-092] (derived here, a sum of independent Gaussian terms).

    """
    b = _check_breaks(breaks)
    mu = [require_finite_real(d, name="drift") for d in drifts]
    s2 = [_positive(s, "sigma") ** 2 for s in sigmas]
    if len(mu) != len(b) + 1 or len(s2) != len(b) + 1:
        raise ValueError("one drift and one sigma per piece are required")
    total = 0.0
    for ov, dy in _piece_increments(histories, b):
        mean = math.fsum(o * m for o, m in zip(ov, mu, strict=True))
        var = math.fsum(o * v for o, v in zip(ov, s2, strict=True))
        total -= 0.5 * math.log(2.0 * math.pi * var) + (dy - mean) ** 2 / (2.0 * var)
    return total


@_equation("EQ-MEAS-TRC-093")
def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve a small linear system by Gaussian elimination with pivoting.

    Args:
        a: Square matrix (modified).
        b: Right-hand side (modified).

    Returns:
        The solution.

    Raises:
        ValueError: If the matrix is singular.

    References:
        [EQ-MEAS-TRC-093]. Classical elimination (not read).

    """
    n = len(b)
    scale = max(abs(v) for row in a for v in row) or 1.0
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(a[r][c]))
        if abs(a[piv][c]) < 1e-13 * scale:
            raise ValueError("the pieces are not identified by the increments")
        a[c], a[piv] = a[piv], a[c]
        b[c], b[piv] = b[piv], b[c]
        for r in range(c + 1, n):
            f = a[r][c] / a[c][c]
            for k in range(c, n):
                a[r][k] -= f * a[c][k]
            b[r] -= f * b[c]
    x = [0.0] * n
    for c in range(n - 1, -1, -1):
        x[c] = (b[c] - sum(a[c][k] * x[k] for k in range(c + 1, n))) / a[c][c]
    return x


@_equation("EQ-MEAS-TRC-093")
def _inverse_diagonal(a: list[list[float]]) -> list[float]:
    """Return the diagonal of the inverse of a small symmetric matrix.

    Args:
        a: Square matrix.

    Returns:
        The diagonal entries of its inverse.

    Raises:
        ValueError: If the matrix is singular.

    References:
        [EQ-MEAS-TRC-093].

    """
    n = len(a)
    out = []
    for j in range(n):
        e = [1.0 if i == j else 0.0 for i in range(n)]
        out.append(_solve([row[:] for row in a], e)[j])
    return out


@dataclass(frozen=True)
class PiecewiseBrownianFit:
    """Maximum-likelihood Brownian drift and diffusion in pieces.

    Args:
        breaks: The break times between the pieces.
        drifts: Drift rate of every piece.
        sigmas: Diffusion of every piece.
        se_drifts: Standard errors of the drifts (inverse expected
            information).
        se_sigmas: Standard errors of the diffusions (delta method on the
            variance rates).
        loglik: Log-likelihood at the maximum.
        n_increments: Number of increments that overlap each piece.
        times: Total time of the increments inside each piece.
        iterations: Fisher-scoring iterations used.
        gradient_norm: Largest scaled step of the last iteration.

    References:
        [EQ-MEAS-TRC-093]. No mathematical equation is evaluated.

    """

    breaks: tuple[float, ...]
    drifts: tuple[float, ...]
    sigmas: tuple[float, ...]
    se_drifts: tuple[float, ...]
    se_sigmas: tuple[float, ...]
    loglik: float
    n_increments: tuple[int, ...]
    times: tuple[float, ...]
    iterations: int
    gradient_norm: float

    @_equation("EQ-MEAS-TRC-094")
    def stay_probability(
        self, time: float, lower: float, upper: float, start: float = 0.0
    ) -> float:
        """Return the probability that the error stays inside the band.

        Args:
            time: Non-negative time since the start.
            lower: Lower tolerance limit of the error.
            upper: Upper tolerance limit of the error.
            start: Error at time zero, strictly inside the band.

        Returns:
            The probability of no exit up to ``time`` under the fitted pieces.

        References:
            [EQ-MEAS-TRC-094].

        """
        return piecewise_brownian_stay_probability(
            time, self.breaks, self.drifts, self.sigmas, lower, upper, start
        )


@_equation("EQ-MEAS-TRC-093")
@_scientific_method(
    "uncertis.fit_piecewise_brownian",
    operation="measurement.traceability.drift_model_fit",
)
def fit_piecewise_brownian(
    histories: Sequence[DriftHistory],
    breaks: Sequence[float],
    *,
    tol: float = 1e-13,
    max_iter: int = 200,
) -> PiecewiseBrownianFit:
    """Fit a Brownian motion with a drift and a diffusion per piece.

    With the overlaps ``o_i`` of an increment and the parameters ``mu`` and
    ``v = sigma^2``, the increment ``dy_i`` is ``N(o_i' mu, o_i' v)``. Fisher
    scoring uses the scores ``sum_i (r_i / V_i) o_i`` and
    ``sum_i (r_i^2 / V_i^2 - 1 / V_i) o_i / 2`` with ``r_i = dy_i - o_i' mu``
    and the expected information ``sum_i o_i o_i' / V_i`` for ``mu`` and
    ``sum_i o_i o_i' / (2 V_i^2)`` for ``v`` (no cross terms), with step
    halving that keeps ``v`` positive and the log-likelihood from falling.
    The start is the weighted-least-squares drift and the variance rate of the
    increments, which is the exact maximum when no increment straddles a
    break, so the iteration then stops at once [EQ-MEAS-TRC-093] (derived
    here).

    Args:
        histories: One or more histories, each with at least two readings.
        breaks: The known increasing times between the pieces (empty for a
            single piece).
        tol: Largest scaled step at which to stop.
        max_iter: Maximum iterations.

    Returns:
        The fit.

    Raises:
        ValueError: If a piece overlaps fewer than two increments, the pieces
            are not identified, the increments have no scatter or the
            iteration does not converge.

    References:
        [EQ-MEAS-TRC-093].

    """
    b = _check_breaks(breaks)
    inc = _piece_increments(histories, b)
    k_pieces = len(b) + 1
    counts = tuple(sum(1 for ov, _ in inc if ov[k] > 0.0) for k in range(k_pieces))
    if min(counts) < 2:
        raise ValueError("every piece needs at least two overlapping increments")
    times = tuple(math.fsum(ov[k] for ov, _ in inc) for k in range(k_pieces))

    def solve_mu(var: Sequence[float] | None) -> list[float]:
        """Return the generalized-least-squares drifts for given variances.

        Args:
            var: Variance rates per piece, or ``None`` for variance
                proportional to the length of the increment.

        Returns:
            The drift rates.

        References:
            [EQ-MEAS-TRC-093].

        """
        mat = [[0.0] * k_pieces for _ in range(k_pieces)]
        rhs = [0.0] * k_pieces
        for ov, dy in inc:
            v = (
                math.fsum(ov)
                if var is None
                else math.fsum(o * s for o, s in zip(ov, var, strict=True))
            )
            for i in range(k_pieces):
                rhs[i] += ov[i] * dy / v
                for j in range(k_pieces):
                    mat[i][j] += ov[i] * ov[j] / v
        return _solve(mat, rhs)

    def evaluate(mu: Sequence[float], var: Sequence[float]) -> float:
        """Return the log-likelihood at natural parameters.

        Args:
            mu: Drift rates.
            var: Variance rates (positive).

        Returns:
            The log-likelihood, ``-inf`` if a variance is not positive.

        References:
            [EQ-MEAS-TRC-092].

        """
        if min(var) <= 0.0:
            return -math.inf
        total = 0.0
        for ov, dy in inc:
            mean = math.fsum(o * m for o, m in zip(ov, mu, strict=True))
            v = math.fsum(o * s for o, s in zip(ov, var, strict=True))
            total -= 0.5 * math.log(2.0 * math.pi * v) + (dy - mean) ** 2 / (2.0 * v)
        return total

    mu = solve_mu(None)
    num = [0.0] * k_pieces
    den = [0.0] * k_pieces
    for ov, dy in inc:
        total = math.fsum(ov)
        r = dy - math.fsum(o * m for o, m in zip(ov, mu, strict=True))
        for k in range(k_pieces):
            num[k] += ov[k] / total * r * r / total
            den[k] += ov[k] / total
    var = [n_k / d_k for n_k, d_k in zip(num, den, strict=True)]
    if min(var) <= 0.0:
        raise ValueError("the increments have no scatter about a straight line")
    ell = evaluate(mu, var)
    step_size = math.inf
    used = 0
    for _iter in range(1, max_iter + 1):
        used = _iter
        g_mu = [0.0] * k_pieces
        g_v = [0.0] * k_pieces
        i_mu = [[0.0] * k_pieces for _ in range(k_pieces)]
        i_v = [[0.0] * k_pieces for _ in range(k_pieces)]
        for ov, dy in inc:
            mean = math.fsum(o * m for o, m in zip(ov, mu, strict=True))
            v = math.fsum(o * s for o, s in zip(ov, var, strict=True))
            r = dy - mean
            for i in range(k_pieces):
                g_mu[i] += ov[i] * r / v
                g_v[i] += 0.5 * (r * r / (v * v) - 1.0 / v) * ov[i]
                for j in range(k_pieces):
                    i_mu[i][j] += ov[i] * ov[j] / v
                    i_v[i][j] += 0.5 * ov[i] * ov[j] / (v * v)
        d_mu = _solve([row[:] for row in i_mu], g_mu[:])
        d_v = _solve([row[:] for row in i_v], g_v[:])
        step_size = max(
            max(abs(d) / (1.0 + abs(m)) for d, m in zip(d_mu, mu, strict=True)),
            max(abs(d) / s for d, s in zip(d_v, var, strict=True)),
        )
        if step_size < tol:
            break
        scale = 1.0
        for _ in range(60):
            new_mu = [m + scale * d for m, d in zip(mu, d_mu, strict=True)]
            new_v = [s + scale * d for s, d in zip(var, d_v, strict=True)]
            new_ell = evaluate(new_mu, new_v)
            if new_ell >= ell - 1e-12 * abs(ell):
                break
            scale *= 0.5
        else:
            break
        mu, var, ell = new_mu, new_v, new_ell
    else:
        raise ValueError("Fisher scoring did not converge")
    i_mu = [[0.0] * k_pieces for _ in range(k_pieces)]
    i_v = [[0.0] * k_pieces for _ in range(k_pieces)]
    for ov, _ in inc:
        v = math.fsum(o * s for o, s in zip(ov, var, strict=True))
        for i in range(k_pieces):
            for j in range(k_pieces):
                i_mu[i][j] += ov[i] * ov[j] / v
                i_v[i][j] += 0.5 * ov[i] * ov[j] / (v * v)
    se_mu = [math.sqrt(d) for d in _inverse_diagonal(i_mu)]
    se_v = _inverse_diagonal(i_v)
    return PiecewiseBrownianFit(
        breaks=b,
        drifts=tuple(mu),
        sigmas=tuple(math.sqrt(s) for s in var),
        se_drifts=tuple(se_mu),
        se_sigmas=tuple(
            math.sqrt(d / (4.0 * s)) for d, s in zip(se_v, var, strict=True)
        ),
        loglik=ell,
        n_increments=counts,
        times=times,
        iterations=used,
        gradient_norm=step_size,
    )


@_equation("EQ-MEAS-TRC-094")
def _band_kernel(
    y: float, z: float, s: float, mu: float, sigma: float, w: float
) -> float:
    """Return the density of the error at ``z`` after ``s`` without leaving.

    The band is ``(0, w)``. By a change of measure the density is
    ``exp(c (z - y) - mu^2 s / (2 sigma^2))`` times that of a driftless motion
    killed at both limits, ``sum_k [phi(z - y + 2 k w) - phi(z + y + 2 k w)]``
    with ``phi`` the normal density of variance ``sigma^2 s``, ``c =
    mu / sigma^2`` [EQ-MEAS-TRC-094] (derived here, method of images).

    Args:
        y: Starting position in ``(0, w)``.
        z: End position in ``(0, w)``.
        s: Positive duration.
        mu: Drift rate.
        sigma: Positive diffusion.
        w: Width of the band.

    Returns:
        The sub-density of the position.

    References:
        [EQ-MEAS-TRC-094].

    """
    var = sigma * sigma * s
    c = mu / (sigma * sigma)
    k_max = int(8.0 * math.sqrt(var) / (2.0 * w)) + 2
    total = 0.0
    for k in range(-k_max, k_max + 1):
        d1 = z - y + 2.0 * k * w
        d2 = z + y + 2.0 * k * w
        total += math.exp(-d1 * d1 / (2.0 * var)) - math.exp(-d2 * d2 / (2.0 * var))
    pref = math.exp(c * (z - y) - mu * mu * s / (2.0 * sigma * sigma))
    return pref * total / math.sqrt(2.0 * math.pi * var)


@_equation("EQ-MEAS-TRC-094")
@_scientific_method(
    "uncertis.piecewise_brownian_stay_probability",
    operation="stats.stochastic.piecewise_brownian_band_probability",
)
def piecewise_brownian_stay_probability(
    time: float,
    breaks: Sequence[float],
    drifts: Sequence[float],
    sigmas: Sequence[float],
    lower: float,
    upper: float,
    start: float = 0.0,
) -> float:
    """Return the probability that a Brownian error in pieces stays in a band.

    The pieces up to ``time`` give the durations ``s_1, ..., s_J``. The
    sub-density of the error at the end of the first piece, started at
    ``start``, is the killed kernel of :func:`_band_kernel`; each further piece
    maps the sub-density to a new one by the same kernel on a grid of
    Gauss-Legendre panels in the band, and the last piece multiplies the
    sub-density by
    :func:`uncertis.measurement.traceability.oot_interval_brownian.brownian_stay_probability`
    of its duration from each grid point. This is a recursion over the pieces
    of the Chapman-Kolmogorov equation for the killed process
    [EQ-MEAS-TRC-094] (derived here). With one piece it is that function.

    Args:
        time: Non-negative time.
        breaks: The ``K - 1`` increasing times between the pieces.
        drifts: The ``K`` drift rates.
        sigmas: The ``K`` positive diffusions.
        lower: Lower tolerance limit of the error.
        upper: Upper tolerance limit, larger than ``lower``.
        start: Error at time zero, strictly between the limits.

    Returns:
        The probability, between zero and one; one at ``time = 0``.

    Raises:
        ValueError: If an argument is invalid or the pieces are so short that
            more than eighty grid panels would be needed.

    References:
        [EQ-MEAS-TRC-094].

    """
    t = require_finite_real(time, name="time")
    if t < 0.0:
        raise ValueError("time must be non-negative")
    b = _check_breaks(breaks)
    mu = [require_finite_real(d, name="drift") for d in drifts]
    sig = [_positive(s, "sigma") for s in sigmas]
    if len(mu) != len(b) + 1 or len(sig) != len(b) + 1:
        raise ValueError("one drift and one sigma per piece are required")
    lo = require_finite_real(lower, name="lower")
    hi = require_finite_real(upper, name="upper")
    x0 = require_finite_real(start, name="start")
    if not lo < x0 < hi:
        raise ValueError("start must lie strictly inside the tolerance limits")
    edges = (0.0, *b, math.inf)
    segs = [
        (min(t, e1) - e0, mu[k], sig[k])
        for k, (e0, e1) in enumerate(zip(edges[:-1], edges[1:], strict=True))
        if t > e0
    ]
    if t == 0.0:
        return 1.0
    if len(segs) == 1:
        return brownian_stay_probability(t, segs[0][1], segs[0][2], lo, hi, x0)
    w = hi - lo
    spread = min(sg * math.sqrt(s) for s, _, sg in segs[:-1])
    n_pan = max(6, math.ceil(w / (1.5 * spread)))
    if n_pan > _MAX_PANELS:
        raise ValueError("pieces too short for the grid; merge them")
    xs, ws = _legendre_rule(_BAND_ORDER)
    zs: list[float] = []
    om: list[float] = []
    for p in range(n_pan):
        a, c = w * p / n_pan, w * (p + 1) / n_pan
        for x, wt in zip(xs, ws, strict=True):
            zs.append(0.5 * (a + c) + 0.5 * (c - a) * x)
            om.append(0.5 * (c - a) * wt)
    s1, m1, g1 = segs[0]
    dens = [_band_kernel(x0 - lo, z, s1, m1, g1, w) for z in zs]
    for s_k, m_k, g_k in segs[1:-1]:
        dens = [
            math.fsum(
                o * d * _band_kernel(y, z, s_k, m_k, g_k, w)
                for y, o, d in zip(zs, om, dens, strict=True)
            )
            for z in zs
        ]
    s_l, m_l, g_l = segs[-1]
    value = math.fsum(
        o * d * brownian_stay_probability(s_l, m_l, g_l, lo, hi, lo + y)
        for y, o, d in zip(zs, om, dens, strict=True)
    )
    return min(1.0, max(0.0, value))
