"""An EWMA limit that accounts for a baseline estimated from ``m`` readings.

A Phase II EWMA chart standardizes its readings with a mean and a standard
deviation estimated from ``m`` in-control readings. For a normal process the
sample mean ``xbar`` and the sample standard deviation ``s`` of the baseline
are independent, and given them the standardized readings are independent
``N(a, b^2)`` with ``a = (mu - xbar) / s`` and ``b = sigma / s``. The EWMA is
equivariant under a change of scale, so the chart behaves as the known-baseline
chart with the limit width multiplied by ``s / sigma`` and the readings
shifted by ``(mu - xbar) / sigma``: the in-control run length given the
baseline (the conditional run length) is

``CARL = ARL_known(lambda, L W, Z / sqrt(m))`` with ``Z ~ N(0, 1)``,
``W = s / sigma``, ``(m - 1) W^2 ~ chi-square(m - 1)``, ``Z`` independent of ``W``

([EQ-MEAS-QC-084], derived here, written in terms of
:func:`uncertis.measurement.quality_control.monitors.ewma_arl`). Three things follow.

* The unconditional run length ``E[CARL]`` averaged over the baseline is a
  two-dimensional integral, taken by a composite Gauss-Legendre rule in
  ``|Z|`` with panels clustered at zero (the run length is a narrow bump in
  the shift, which a Gauss-Hermite rule resolves poorly) and one in ``W``
  against the density of ``W`` ([EQ-MEAS-QC-084]). When the scale is
  estimated the average is dominated by baselines with a large ``s`` and may
  be astronomically large for short baselines, so the harmonic mean
  ``1 / E[1 / CARL]`` and the mass left out by the quadrature are reported
  with it.
* A limit that makes the conditional run length exceed a target ``tau`` with a
  stated probability ``q`` ([EQ-MEAS-QC-085], derived here). Since ``CARL``
  decreases in ``|Z|`` and increases in ``W``, the event ``CARL >= tau`` is
  ``L W >= width*(Z / sqrt(m))`` with ``width*(delta)`` the width at which the
  known-baseline run length at shift ``delta`` equals ``tau``. With the scale
  known the limit solves ``ARL_known(L, z_q / sqrt(m)) = tau`` with ``z_q``
  the ``(1 + q) / 2`` normal quantile; with the scale estimated the
  probability is ``E_Z[ P(W >= width*(Z / sqrt(m)) / L) ]``, one
  chi-square survival function per quadrature node, and the limit is its root
  in ``L``.
* The rate at which the limit tends to the known-baseline limit ``L_0``
  ([EQ-MEAS-QC-086], derived here): with the scale known the shift
  ``z_q / sqrt(m)`` is of order ``m^{-1/2}`` and the run length is even in it,
  so ``L_m - L_0`` is of order ``1 / m``; with the scale estimated ``W`` has
  spread ``1 / sqrt(2 (m - 1))`` and ``L_m - L_0 = L_0 z_q' / sqrt(2 (m - 1))``
  to first order, where ``z_q'`` is the ``q`` normal quantile, so the limit
  tends to ``L_0`` only at the rate ``m^{-1/2}``. The unconditional run length
  tends to the known value at the rate ``1 / m``.

The numbers inherit the discretization of ``ewma_arl`` (its ``n_states``); the
known-baseline values used for comparison are computed with the same ``n_states``.
A seeded study simulates the baseline from raw readings and runs the chart.

Experimental (unreleased; ADR-0289).

References:
    [REF-ROBERTS-1959], [REF-BROOK-EVANS-1972]. Equations [EQ-MEAS-QC-084],
    [EQ-MEAS-QC-085], [EQ-MEAS-QC-086].

"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from itertools import pairwise
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.core._checks import integer_at_least, known_number
from uncertis.core.random_streams import derive_seed
from uncertis.measurement.quality_control.monitor_delay_ar1 import _gauss_legendre
from uncertis.measurement.quality_control.monitor_steady_ar1 import _bracket, _illinois
from uncertis.measurement.quality_control.monitors import ewma_arl
from uncertis.stats.distributions import ChiSquare

__all__ = [
    "BaselineChartStudy",
    "EstimatedBaselineRunLength",
    "EstimatedBaselineLimit",
    "ewma_arl_estimated_baseline",
    "ewma_baseline_conditional_arl",
    "ewma_exceedance_probability",
    "ewma_estimated_baseline_study",
    "ewma_limit_estimated_baseline",
    "ewma_width_for_arl",
]

_NORMAL = NormalDist()
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_MEAN_PANELS = 10
_MEAN_TOP = 9.0
_PANEL_PROBABILITIES = (0.001, 0.02, 0.15, 0.4, 0.6, 0.85, 0.98, 0.999)


@_equation("EQ-MEAS-QC-084")
def _check_design(smoothing: float, m: int) -> tuple[float, int]:
    """Validate the EWMA weight and the baseline size.

    Args:
        smoothing: ``lambda`` in ``(0, 1]``.
        m: Number of baseline readings, at least 3.

    Returns:
        The pair.

    Raises:
        ValueError: If a value is out of range.

    References:
        [EQ-MEAS-QC-084]. No mathematical equation is evaluated.

    """
    lam = require_finite_real(smoothing, name="smoothing")
    if not 0.0 < lam <= 1.0:
        raise ValueError("need 0 < smoothing <= 1")
    if isinstance(m, bool) or not isinstance(m, int) or m < 3:
        raise ValueError("m must be an integer of at least 3")
    return lam, m


@_equation("EQ-MEAS-QC-084")
def _check_states(n_states: int) -> int:
    """Validate the number of cells of the run-length chain.

    Args:
        n_states: Cells, an odd positive integer.

    Returns:
        The same integer.

    Raises:
        ValueError: If it is not an odd positive integer.

    References:
        [EQ-MEAS-QC-084]. No mathematical equation is evaluated.

    """
    if (
        isinstance(n_states, bool)
        or not isinstance(n_states, int)
        or n_states < 1
        or n_states % 2 == 0
    ):
        raise ValueError("n_states must be an odd positive integer")
    return n_states


@_equation("EQ-MEAS-QC-084")
def _check_count(value: int, name: str, upper: int) -> int:
    """Validate a quadrature order.

    Args:
        value: Order.
        name: Argument name for the message.
        upper: Largest allowed value.

    Returns:
        The same integer.

    Raises:
        ValueError: If it is not an integer in ``[1, upper]``.

    References:
        [EQ-MEAS-QC-084]. No mathematical equation is evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if not 1 <= value <= upper:
        raise ValueError(f"{name} must lie between 1 and {upper}")
    return value


@_equation("EQ-MEAS-QC-084")
@_scientific_method(
    "uncertis.ewma_baseline_conditional_arl",
    operation="measurement.monitoring.conditional_run_length",
)
def ewma_baseline_conditional_arl(
    smoothing: float,
    width: float,
    *,
    baseline_offset: float = 0.0,
    scale_ratio: float = 1.0,
    n_states: int = 41,
) -> float:
    """In-control run length of an EWMA given the estimated baseline.

    The readings are ``N(mu, sigma^2)`` and are standardized with an estimated
    mean ``mu_hat`` and standard deviation ``sigma_hat``. By the scale
    equivariance of the EWMA the run length equals the known-baseline run
    length with width ``L sigma_hat / sigma`` and shift
    ``(mu - mu_hat) / sigma`` (the chart is symmetric, so the sign is
    immaterial).

    Args:
        smoothing: ``lambda`` in ``(0, 1]``.
        width: ``L > 0`` in asymptotic standard deviations of the statistic.
        baseline_offset: ``(mu_hat - mu) / sigma``, the error of the baseline
            mean in true standard deviations.
        scale_ratio: ``sigma_hat / sigma > 0``.
        n_states: Odd number of cells of
            :func:`uncertis.measurement.quality_control.monitors.ewma_arl`.

    Returns:
        The mean number of readings up to the first signal.

    Raises:
        ValueError: If a parameter is out of range.

    References:
        [EQ-MEAS-QC-084].

    """
    lam = require_finite_real(smoothing, name="smoothing")
    big_l = require_finite_real(width, name="width")
    offset = require_finite_real(baseline_offset, name="baseline_offset")
    ratio = require_finite_real(scale_ratio, name="scale_ratio")
    if ratio <= 0.0:
        raise ValueError("scale_ratio must be positive")
    return ewma_arl(lam, big_l * ratio, shift=offset, n_states=_check_states(n_states))


@_equation("EQ-MEAS-QC-085")
@_scientific_method(
    "uncertis.ewma_width_for_arl",
    operation="measurement.quality_control.ewma_limit_for_arl",
)
def ewma_width_for_arl(
    smoothing: float,
    target_arl: float,
    *,
    shift: float = 0.0,
    n_states: int = 41,
) -> float:
    """Width ``L`` at which the known-baseline run length equals a target.

    Args:
        smoothing: ``lambda`` in ``(0, 1]``.
        target_arl: Run length to reach, above one.
        shift: Mean of the standardized readings (either sign).
        n_states: Odd number of cells of ``ewma_arl``.

    Returns:
        ``L`` with ``ewma_arl(smoothing, L, shift=shift) = target_arl`` (to
        about ``1e-10`` in the logarithm); the run length increases with ``L``.

    Raises:
        ValueError: If a parameter is out of range or no ``L`` in
            ``[0.05, 12]`` reaches the target.

    References:
        [EQ-MEAS-QC-085]. Evaluates the root of ``log ARL(L) - log target`` by
        a bracketed Illinois search.

    """
    lam = require_finite_real(smoothing, name="smoothing")
    tau = require_finite_real(target_arl, name="target_arl")
    delta = require_finite_real(shift, name="shift")
    states = _check_states(n_states)
    if not 0.0 < lam <= 1.0 or tau <= 1.0:
        raise ValueError("need 0 < smoothing <= 1 and target_arl > 1")
    goal = math.log(tau)

    def gap(big_l: float) -> float:
        """Return ``log ARL(L) - log target``.

        Args:
            big_l: Width.

        Returns:
            The difference of logarithms.

        References:
            [EQ-MEAS-QC-085]. Evaluates the logarithm of the run length.

        """
        return math.log(ewma_arl(lam, big_l, shift=delta, n_states=states)) - goal

    low, high = _bracket(gap, 3.0, 0.05, 12.0)
    return _illinois(gap, low, high, 1e-11)


@_equation("EQ-MEAS-QC-084")
def _mean_rule(order: int) -> tuple[list[float], list[float]]:
    """Return a quadrature rule for ``|Z|`` with ``Z`` standard normal.

    The conditional run length is a narrow bump in the shift, so a rule with
    nodes clustered near zero is used instead of a Gauss-Hermite rule:
    composite Gauss-Legendre over ``[0, 9]`` with panel edges
    ``9 (j / 10)^2`` and the density ``2 phi(z)`` (the run length is even in
    the shift when the process is in control).

    Args:
        order: Gauss-Legendre points per panel.

    Returns:
        Nodes ``z >= 0`` and weights ``2 phi(z) dz`` summing to one up to the
        quadrature error.

    References:
        [EQ-MEAS-QC-084]. Evaluates ``E[g(|Z|)] = integral_0^9 2 phi(z) g(z) dz``,
        the neglected tail being below ``1e-18``.

    """
    nodes, weights = _gauss_legendre(order)
    edges = [_MEAN_TOP * (j / _MEAN_PANELS) ** 2 for j in range(_MEAN_PANELS + 1)]
    z_out: list[float] = []
    w_out: list[float] = []
    for lo, hi in pairwise(edges):
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        for t, g in zip(nodes, weights, strict=True):
            z = mid + half * t
            z_out.append(z)
            w_out.append(half * g * 2.0 * math.exp(-0.5 * z * z) / _SQRT_2PI)
    return z_out, w_out


@_equation("EQ-MEAS-QC-084")
def _scale_rule(
    m: int, order: int, tail: float
) -> tuple[list[float], list[float], float]:
    """Return a quadrature rule for ``W = s / sigma``.

    Args:
        m: Baseline size; ``(m - 1) W^2`` is chi-square with ``m - 1`` degrees
            of freedom.
        order: Gauss-Legendre points per panel.
        tail: Probability left out in each tail.

    Returns:
        Nodes ``w``, weights ``f_W(w) * dw`` and the probability mass left out
        (the two tails plus the quadrature remainder is not included).

    References:
        [EQ-MEAS-QC-084]. Evaluates the composite Gauss-Legendre rule of
        ``E[g(W)] = integral of g(w) f_W(w) dw`` with
        ``f_W(w) = 2 nu w f_chi2(nu w^2)``, ``nu = m - 1``.

    """
    nu = m - 1
    law = ChiSquare(float(nu))
    probs = (tail, *_PANEL_PROBABILITIES, 1.0 - tail)
    edges = [math.sqrt(law.quantile(p) / nu) for p in probs]
    nodes, weights = _gauss_legendre(order)
    w_out: list[float] = []
    p_out: list[float] = []
    for lo, hi in pairwise(edges):
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        for t, g in zip(nodes, weights, strict=True):
            w = mid + half * t
            w_out.append(w)
            p_out.append(half * g * 2.0 * nu * w * law.pdf(nu * w * w))
    return w_out, p_out, 1.0 - math.fsum(p_out)


@dataclass(frozen=True)
class EstimatedBaselineRunLength:
    """Run length of an EWMA averaged over the estimated baseline.

    Attributes:
        arl: ``E[CARL]`` over the baseline (mass left out of the quadrature is
            not added back).
        harmonic_arl: ``1 / E[1 / CARL]``, finite even when ``arl`` is not.
        known_arl: The run length with the baseline known.
        m: Baseline size.
        missing_mass: Probability mass that the quadrature did not cover.

    References:
        [EQ-MEAS-QC-084]. No mathematical equation is evaluated.

    """

    arl: float
    harmonic_arl: float
    known_arl: float
    m: int
    missing_mass: float


@_equation("EQ-MEAS-QC-084")
@_scientific_method(
    "uncertis.ewma_arl_estimated_baseline",
    operation="measurement.quality_control.average_run_length",
)
def ewma_arl_estimated_baseline(
    smoothing: float,
    width: float,
    m: int,
    *,
    shift: float = 0.0,
    estimate_scale: bool = True,
    n_states: int = 41,
    n_mean: int = 3,
    n_scale: int = 5,
    tail: float = 1e-10,
) -> EstimatedBaselineRunLength:
    """Unconditional EWMA run length averaged over an estimated baseline.

    Args:
        smoothing: ``lambda`` in ``(0, 1]``.
        width: ``L > 0``.
        m: Number of baseline readings, at least 3.
        shift: Sustained mean shift of the process in true standard
            deviations (zero for the in-control run length).
        estimate_scale: Estimate the standard deviation from the baseline too;
            if ``False`` it is known and only the mean is estimated.
        n_states: Odd number of cells of ``ewma_arl``.
        n_mean: Gauss-Legendre points per panel (ten panels) for the
            baseline mean.
        n_scale: Gauss-Legendre points per panel (nine panels) for the
            baseline standard deviation.
        tail: Probability left out in each tail of the standard deviation.

    Returns:
        The averaged run lengths.

    Raises:
        ValueError: If a parameter is out of range.

    References:
        [EQ-MEAS-QC-084].

    """
    integer_at_least(n_scale, "n_scale", 0)
    known_number(tail, "tail")
    lam, size = _check_design(smoothing, m)
    big_l = require_finite_real(width, name="width")
    delta = require_finite_real(shift, name="shift")
    states = _check_states(n_states)
    zs, zw = _mean_rule(_check_count(n_mean, "n_mean", 20))
    if estimate_scale:
        if not 0.0 < tail < 0.01:
            raise ValueError("tail must lie in (0, 0.01)")
        ws, wp, missing = _scale_rule(size, _check_count(n_scale, "n_scale", 40), tail)
    else:
        ws, wp, missing = [1.0], [1.0], 0.0
    root = math.sqrt(size)

    def carl(w: float, z: float) -> float:
        """Return the conditional run length for one baseline.

        Args:
            w: Ratio ``s / sigma``.
            z: Standardized mean error ``Z``.

        Returns:
            ``ewma_arl(lambda, L w, shift = delta + z / sqrt(m))``.

        References:
            [EQ-MEAS-QC-084]. Evaluates the conditional run length.

        """
        return ewma_arl(lam, big_l * w, shift=delta + z / root, n_states=states)

    mean = 0.0
    rate = 0.0
    for z, a in zip(zs, zw, strict=True):
        for w, p in zip(ws, wp, strict=True):
            # the rule covers |Z|; the mean error has either sign, and the run
            # length is even in the shift only when the process is in control
            one = carl(w, z)
            other = one if delta == 0.0 else carl(w, -z)
            mean += a * p * 0.5 * (one + other)
            rate += a * p * 0.5 * (1.0 / one + 1.0 / other)
    known = ewma_arl(lam, big_l, shift=delta, n_states=states)
    return EstimatedBaselineRunLength(
        mean, 1.0 / rate if rate > 0.0 else math.inf, known, size, missing
    )


@_equation("EQ-MEAS-QC-085")
def _width_nodes(
    lam: float, tau: float, m: int, n_mean: int, n_states: int
) -> tuple[list[float], list[float]]:
    """Return the Gauss-Hermite weights and the widths ``width*(z / sqrt(m))``.

    Args:
        lam: ``lambda``.
        tau: Target run length.
        m: Baseline size.
        n_mean: Gauss-Legendre points per panel.
        n_states: Cells of ``ewma_arl``.

    Returns:
        Weights and, for each node, the width at which the known-baseline run
        length at shift ``z / sqrt(m)`` equals ``tau``.

    References:
        [EQ-MEAS-QC-085]. Evaluates ``width*(delta)`` once per ``|node|``.

    """
    zs, zw = _mean_rule(n_mean)
    seen: dict[float, float] = {}
    widths: list[float] = []
    for z in zs:
        key = abs(z)
        if key not in seen:
            seen[key] = ewma_width_for_arl(
                lam, tau, shift=key / math.sqrt(m), n_states=n_states
            )
        widths.append(seen[key])
    return list(zw), widths


@_equation("EQ-MEAS-QC-085")
@_scientific_method(
    "uncertis.ewma_exceedance_probability",
    operation="measurement.quality_control.exceedance_probability",
)
def ewma_exceedance_probability(
    smoothing: float,
    width: float,
    m: int,
    target_arl: float,
    *,
    estimate_scale: bool = True,
    n_states: int = 41,
    n_mean: int = 3,
) -> float:
    """Probability that the conditional in-control run length reaches a target.

    Args:
        smoothing: ``lambda`` in ``(0, 1]``.
        width: ``L > 0``.
        m: Baseline size, at least 3.
        target_arl: Run length ``tau`` above one.
        estimate_scale: Estimate the standard deviation too.
        n_states: Odd number of cells of ``ewma_arl``.
        n_mean: Gauss-Legendre points per panel (ten panels) for the
            baseline mean.

    Returns:
        ``P(CARL >= tau)`` over the baseline.

    Raises:
        ValueError: If a parameter is out of range.

    References:
        [EQ-MEAS-QC-085]. Evaluates ``2 Phi(sqrt(m) delta*(L)) - 1`` with the
        scale known, and ``sum_i w_i P(W >= width*(z_i / sqrt(m)) / L)`` with
        the scale estimated.

    """
    lam, size = _check_design(smoothing, m)
    big_l = require_finite_real(width, name="width")
    tau = require_finite_real(target_arl, name="target_arl")
    states = _check_states(n_states)
    if big_l <= 0.0 or tau <= 1.0:
        raise ValueError("need width > 0 and target_arl > 1")
    count = _check_count(n_mean, "n_mean", 20)
    if estimate_scale:
        weights, widths = _width_nodes(lam, tau, size, count, states)
        law = ChiSquare(float(size - 1))
        nu = size - 1
        total = math.fsum(
            a * law.sf(nu * (c / big_l) ** 2)
            for a, c in zip(weights, widths, strict=True)
        )
        return min(1.0, max(0.0, total))
    if ewma_arl(lam, big_l, n_states=states) < tau:
        return 0.0
    goal = math.log(tau)

    def gap(delta: float) -> float:
        """Return ``log target - log ARL(L, delta)``, increasing in ``delta``.

        Args:
            delta: Shift of the standardized readings.

        Returns:
            The difference of logarithms; the run length decreases with the
            absolute shift.

        References:
            [EQ-MEAS-QC-085]. Evaluates the logarithm of the run length.

        """
        return goal - math.log(ewma_arl(lam, big_l, shift=delta, n_states=states))

    low, high = _bracket(gap, 0.5, 0.0, 12.0)
    star = _illinois(gap, low, high, 1e-11)
    return 2.0 * _NORMAL.cdf(math.sqrt(size) * star) - 1.0


@dataclass(frozen=True)
class EstimatedBaselineLimit:
    """An EWMA width that allows for the estimated baseline.

    Attributes:
        width: The width ``L_m``.
        known_width: The known-baseline width ``L_0`` with the same target.
        probability: Stated probability that the conditional run length
            reaches the target.
        target_arl: The target.
        m: Baseline size.
        estimate_scale: Whether the scale was estimated.

    References:
        [EQ-MEAS-QC-085]. No mathematical equation is evaluated.

    """

    width: float
    known_width: float
    probability: float
    target_arl: float
    m: int
    estimate_scale: bool


@_equation("EQ-MEAS-QC-085")
@_equation("EQ-MEAS-QC-086")
@_scientific_method(
    "uncertis.ewma_limit_estimated_baseline",
    operation="measurement.monitoring.estimated_baseline_limit",
)
def ewma_limit_estimated_baseline(
    smoothing: float,
    m: int,
    target_arl: float,
    probability: float,
    *,
    estimate_scale: bool = True,
    n_states: int = 41,
    n_mean: int = 3,
) -> EstimatedBaselineLimit:
    """Width for which ``P(CARL >= target)`` equals a stated probability.

    Args:
        smoothing: ``lambda`` in ``(0, 1]``.
        m: Baseline size, at least 3.
        target_arl: In-control run length ``tau`` above one.
        probability: Probability ``q`` in ``(0, 1)`` that the conditional run
            length reaches ``tau``.
        estimate_scale: Estimate the standard deviation too; if ``False`` the
            scale is known and the width is one root solve.
        n_states: Odd number of cells of ``ewma_arl``.
        n_mean: Gauss-Legendre points per panel (ten panels) for the
            baseline mean.

    Returns:
        The width, with the known-baseline width for comparison.

    Raises:
        ValueError: If a parameter is out of range or no width in
            ``[0.05, 12]`` gives the probability.

    References:
        [EQ-MEAS-QC-085], [EQ-MEAS-QC-086].

    """
    lam, size = _check_design(smoothing, m)
    tau = require_finite_real(target_arl, name="target_arl")
    q = require_finite_real(probability, name="probability")
    if tau <= 1.0 or not 0.0 < q < 1.0:
        raise ValueError("need target_arl > 1 and 0 < probability < 1")
    states = _check_states(n_states)
    count = _check_count(n_mean, "n_mean", 20)
    known = ewma_width_for_arl(lam, tau, n_states=states)
    if not estimate_scale:
        z_q = _NORMAL.inv_cdf(0.5 * (1.0 + q))
        width = ewma_width_for_arl(
            lam, tau, shift=z_q / math.sqrt(size), n_states=states
        )
        return EstimatedBaselineLimit(width, known, q, tau, size, False)
    weights, widths = _width_nodes(lam, tau, size, count, states)
    law = ChiSquare(float(size - 1))
    nu = size - 1

    def gap(big_l: float) -> float:
        """Return ``P(CARL >= tau) - q``, increasing in ``L``.

        Args:
            big_l: Width.

        Returns:
            The excess probability.

        References:
            [EQ-MEAS-QC-085]. Evaluates the chi-square survival sum.

        """
        total = math.fsum(
            a * law.sf(nu * (c / big_l) ** 2)
            for a, c in zip(weights, widths, strict=True)
        )
        return total - q

    low, high = _bracket(gap, known * 1.05, 0.05, 12.0)
    return EstimatedBaselineLimit(
        _illinois(gap, low, high, 1e-12), known, q, tau, size, True
    )


@dataclass(frozen=True)
class BaselineChartStudy:
    """Result of a seeded simulation of the whole baseline-and-chart procedure.

    Attributes:
        mean_run_length: Mean run length over the baselines (censored runs
            count as ``max_length``).
        standard_error: Standard deviation of the run lengths over
            ``sqrt(n_baselines)``.
        exceedance_fraction: Fraction of baselines whose conditional run length
            reaches the target (``nan`` without a target).
        exceedance_standard_error: Binomial standard error of that fraction.
        n_baselines: Number of simulated baselines.
        n_censored: Runs that had not signalled at ``max_length``.

    References:
        [EQ-MEAS-QC-085]. No mathematical equation is evaluated.

    """

    mean_run_length: float
    standard_error: float
    exceedance_fraction: float
    exceedance_standard_error: float
    n_baselines: int
    n_censored: int


@_equation("EQ-MEAS-QC-085")
@_scientific_method(
    "uncertis.ewma_estimated_baseline_study",
    operation="measurement.quality_control.baseline_run_length_simulation",
)
def ewma_estimated_baseline_study(
    smoothing: float,
    width: float,
    m: int,
    *,
    shift: float = 0.0,
    estimate_scale: bool = True,
    target_arl: float | None = None,
    n_baselines: int = 2000,
    max_length: int = 100000,
    n_states: int = 41,
    seed: int = 0,
) -> BaselineChartStudy:
    """Simulate the estimated baseline and the chart from raw readings.

    Each replicate draws ``m`` standard normal baseline readings, estimates
    the mean (and the standard deviation with divisor ``m - 1`` unless the
    scale is known), runs the EWMA on ``N(shift, 1)`` readings standardized
    with them and records the run length; with a target it also evaluates the
    conditional run length of that baseline and counts the baselines that
    reach the target.

    Args:
        smoothing: ``lambda`` in ``(0, 1]``.
        width: ``L > 0``.
        m: Baseline size, at least 3.
        shift: Sustained mean shift of the process.
        estimate_scale: Estimate the standard deviation too.
        target_arl: Target for the exceedance fraction, or ``None``.
        n_baselines: Number of baselines, at least 2.
        max_length: Censoring length of a run.
        n_states: Odd number of cells of ``ewma_arl`` for the target check.
        seed: Root seed.

    Returns:
        The study.

    Raises:
        ValueError: If a parameter is out of range.

    References:
        [EQ-MEAS-QC-085].

    """
    lam, size = _check_design(smoothing, m)
    big_l = require_finite_real(width, name="width")
    delta = require_finite_real(shift, name="shift")
    states = _check_states(n_states)
    if big_l <= 0.0:
        raise ValueError("width must be positive")
    if isinstance(n_baselines, bool) or not isinstance(n_baselines, int):
        raise ValueError("n_baselines must be an integer of at least 2")
    if n_baselines < 2 or isinstance(max_length, bool) or max_length < 1:
        raise ValueError("need n_baselines >= 2 and max_length >= 1")
    tau = (
        None
        if target_arl is None
        else require_finite_real(target_arl, name="target_arl")
    )
    if tau is not None and tau <= 1.0:
        raise ValueError("target_arl must exceed 1")
    rng = random.Random(derive_seed(seed, "ewma-estimated-baseline"))
    limit = big_l * math.sqrt(lam / (2.0 - lam))
    lengths: list[int] = []
    hits = 0
    censored = 0
    for _ in range(n_baselines):
        base = [rng.gauss(0.0, 1.0) for _ in range(size)]
        xbar = math.fsum(base) / size
        s = (
            math.sqrt(math.fsum((x - xbar) ** 2 for x in base) / (size - 1))
            if estimate_scale
            else 1.0
        )
        y = 0.0
        length = max_length
        for t in range(1, max_length + 1):
            z = (rng.gauss(delta, 1.0) - xbar) / s
            y = lam * z + (1.0 - lam) * y
            if abs(y) >= limit:
                length = t
                break
        else:
            censored += 1
        lengths.append(length)
        if tau is not None:
            carl = ewma_baseline_conditional_arl(
                lam,
                big_l,
                baseline_offset=xbar - delta,
                scale_ratio=s,
                n_states=states,
            )
            hits += carl >= tau
    mean = math.fsum(lengths) / n_baselines
    var = math.fsum((v - mean) ** 2 for v in lengths) / (n_baselines - 1)
    frac = hits / n_baselines if tau is not None else math.nan
    err = math.sqrt(frac * (1.0 - frac) / n_baselines) if tau is not None else math.nan
    return BaselineChartStudy(
        mean, math.sqrt(var / n_baselines), frac, err, n_baselines, censored
    )
