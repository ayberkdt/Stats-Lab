"""Lot risks when the readings of a lot share a common non-normal error.

A lot of ``k`` items has true values with an exchangeable normal law,
``q_i = mu + s (sqrt(rho) c + sqrt(1 - rho) z_i)`` with ``c`` and the ``z_i``
independent standard normal variables and ``0 <= rho < 1``, and readings
``y_i = q_i + u + w_i``. The error ``u`` is one draw shared by every reading of
the lot (for example the calibration error of the instrument used for the whole
lot) with a stated :class:`uncertis.engineering.risk.MeasurementErrorLaw`; the errors
``w_i`` are independent of each other, of ``u`` and of the true values, with
another stated law. The reading errors ``e_i = u + w_i`` are then correlated
and non-normal. The lot is accepted when every reading lies in its acceptance
interval and conforms when every true value lies in its tolerance interval.
The module extends :mod:`uncertis.engineering.risk.lot.nonnormal`, which is the
case without ``u``, and :class:`uncertis.engineering.risk.LotModel` of
:mod:`uncertis.engineering.risk.lot.correlated`, which is the case of normal laws only
(derived here).

*Reduction (derived here).* Given the common factor ``c`` of the true values
and the common error ``u`` the items are independent and identically
distributed: ``q_i ~ N(m_c, s_in^2)`` with ``m_c = mu + s sqrt(rho) c`` and
``s_in = s sqrt(1 - rho)``, and the reading of an item is accepted with
probability ``P_w(q + u) = F_w(A_U - u - q) - F_w(A_L - u - q)`` (``F_w`` the
distribution function of ``w``). With ``a(c, u) = int phi(q; m_c, s_in)
P_w(q + u) dq`` and ``b(c, u)`` the same integral over the tolerance interval,
``P(accept) = E[a(c, u)^k]`` and ``P(accept and conform) = E[b(c, u)^k]``, the
expectations being over ``c`` and ``u`` independent; ``P(conform) = E[t(c)^k]``
does not depend on ``u``. The consumer's and producer's lot risks are
``P(accept) - P(accept and conform)`` and ``P(conform) - P(accept and
conform)`` [EQ-MEAS-CONF-120], [EQ-MEAS-CONF-121]. Because ``q + u`` given
``c`` and ``u`` is ``N(m_c + u, s_in^2)``, ``a`` depends on ``(c, u)`` only
through ``m_c + u`` (a shift of the process mean by the common error); ``b``
depends on both.

*Quadrature (derived here, the panel rule of
:mod:`uncertis.engineering.risk.lot.nonnormal` reused).* The integral over
``q`` is done for each node ``u`` on composite Gauss-Legendre panels
(:func:`uncertis.engineering.risk.lot.nonnormal._panels`) that end at the
tolerance limits and at the kinks of a rectangular ``w``, the integral over
``c`` on panels over ``[-8.5, 8.5]`` and the integral over ``u`` on panels
over the interval outside which the law of ``u`` has mass at most ``1e-13``
(the whole support of a rectangular ``u``). The integrand is a probability in
``[0, 1]``, so the mass left out of the ``u`` range bounds the truncation
error and is reported. For a rectangular ``w`` the function ``b(c, u)`` has a
jump in its second derivative at the values of ``u`` where a kink of the error
reaches a tolerance limit; those values are panel ends. Outside eight standard
deviations of ``u`` the panels grow geometrically, with a lower order, so
that a heavy-tailed ``u`` is covered with a few nodes. The width of every panel
is a fixed multiple of the smallest scale of the integrand, and
``halving=True`` repeats the whole computation with every width halved and
reports the largest difference of the five probabilities, an estimate of the
discretisation error and not a bound.

*What is derived, what is classical and what was read.* The reduction, the
two-variable quadrature and the halving estimate are derived here. Classical
and not read: the normal law of a sum of independent normal variables, the
exchangeable covariance of ``u + w_i`` for normal ``u`` and ``w_i``, and the
mean ``(c - m) Phi(d) + s phi(d)`` of a positive part of a normal variable. The
conformity definitions follow JCGM 106 (Sections 9.5.2 to 9.5.4 as cited by
the neighbouring modules); no new source was read for this module.

*What the tests check* (``tests/test_risk_conformity_lot_common_error.py``).
Without a common error the lot of
:func:`uncertis.engineering.risk.lot_risks_nonnormal` is reproduced at 1e-10. A normal
common error and a normal item error reproduce the stored single-item risks of the
fixture ``FX-14-GLOBAL-RISK`` (the variances add), the single normal error of the summed
variance at ``k = 1``, :func:`uncertis.engineering.risk.pair_global_risks` with the
equivalent error correlation at ``k = 2`` and, at ``k = 3``, an assembly that integrates
the existing lot with moved acceptance limits over the common error. For a rectangular
item error a closed form (the piecewise linear ``P_w`` against a normal density)
integrated by an adaptive rule over ``u`` at ``rho = 0`` and by fixed rules at
``rho > 0`` is the reference, for a rectangular, normal or Student-t common error at
``rho = 0`` and for a rectangular one at ``rho > 0``; a rectangular item error with a
Student-t common error at ``rho = 0.6`` is checked by a stdlib route that integrates
over the item error instead of the true value. A scale-mixture common error equals the
mixture of the lots of its normal components. A seeded simulation of whole lots with a
rectangular common error and Student-t item errors agrees within four standard errors
for the five probabilities and rejects the lot of independent errors with the same total
variance. The halving difference is small on a fine grid and large on a coarse one, and
the mass of a heavy-tailed common error left out of its grid is reported. That mass
bounds only the truncation of the integral over ``u``: for a heavy-tailed ``u`` the
quadrature error of the geometric tail panels on the default grid (about 1e-10 in the
cases measured, a Student-t ``u`` of 2.5 degrees of freedom) exceeds it by a factor of
about 1000, and the halving difference, which a test compares with the actual error, is
the honest estimate.

*An AR(1) structure of the true values (not implemented).* With true values
that follow an AR(1) chain along the lot the true values are not exchangeable,
so they are not independent given one common factor (nor given any fixed
number of factors that does not grow with ``k``) and the reduction above does
not apply. A reduction exists but is not implemented: given ``u`` the items
form a chain, and a forward recursion over a grid of true values with the
transition kernel gives the probabilities at a cost of the square of the grid
size per item and per node of ``u``.

References:
    [EQ-MEAS-CONF-120], [EQ-MEAS-CONF-121], [EQ-MEAS-CONF-122],
    [REF-JCGM-106-2012, Sections 9.5.2 to 9.5.4].

"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import integer_at_least
from uncertis.core._scalar import normal_cdf as _phi
from uncertis.engineering.risk.conformity.nonnormal import MeasurementErrorLaw
from uncertis.engineering.risk.lot.nonnormal import _panels

__all__ = ["CommonErrorLotRisks", "lot_risks_common_error"]

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_FACTOR_RANGE = 8.5
_KERNEL = 9.5
_TAIL = 1.0e-13
_CORE = 8.0
_RESOLUTION = 2.0
_PRUNE = 1.0e-19


@dataclass(frozen=True)
class CommonErrorLotRisks:
    """Risks of accepting a lot whose readings share a common error.

    Args:
        consumer_risk: ``P(accept lot and not every item conforms)``.
        producer_risk: ``P(reject lot and every item conforms)``.
        probability_accept: ``P(every reading in its acceptance interval)``.
        probability_all_conforming: ``P(every true value conforms)``.
        accept_and_all_conforming: ``P(accept lot and every item conforms)``.
        conditional_consumer_risk: ``consumer_risk / probability_accept``
            (``nan`` when the lot is never accepted).
        items: Lot size ``k``.
        common_nodes: Number of nodes over the common error (1 without one).
        factor_nodes: Number of nodes over the common factor of the process.
        item_nodes: Largest number of nodes over the true value of an item
            for one value of the common error.
        common_tail_mass: Mass of the common error outside the range of the
            grid, an upper bound of the truncation error of every probability
            (0 for a rectangular or absent common error). It bounds only the
            truncation: for a heavy-tailed common error the panel quadrature
            error of the default grid (about 1e-10 in the measured cases)
            can be larger; ``halving=True`` reports it.
        halving_difference: Largest absolute difference of the five
            probabilities between the grid and the grid with every panel
            width halved (``nan`` when it was not requested); the reported
            values are those of the finer grid.

    References:
        [EQ-MEAS-CONF-121], [EQ-MEAS-CONF-122].

    """

    consumer_risk: float
    producer_risk: float
    probability_accept: float
    probability_all_conforming: float
    accept_and_all_conforming: float
    conditional_consumer_risk: float
    items: int
    common_nodes: int
    factor_nodes: int
    item_nodes: int
    common_tail_mass: float
    halving_difference: float


@_equation("EQ-MEAS-CONF-020")
@_equation("EQ-MEAS-CONF-122")
def _scale(law: MeasurementErrorLaw) -> float:
    """Return the smallest length on which the law's distribution varies.

    Args:
        law: A measurement-error law.

    Returns:
        The standard deviation of a normal law, the scale of a Student-t law,
        the smallest component deviation of a mixture and infinity for a
        rectangular law (whose kinks are panel ends, so that it sets no limit
        on a panel width).

    References:
        [EQ-MEAS-CONF-122]. No mathematical equation of the registry is
        evaluated beyond the scale of the Student-t law of
        [EQ-MEAS-CONF-020].

    """
    if law.kind == "uniform":
        return math.inf
    if law.kind == "student_t":
        nu = float(law.dof or 3.0)
        return law.sd * math.sqrt((nu - 2.0) / nu)
    if law.kind == "scale_mixture":
        return min(s for _, s in law._components())
    return law.sd


@_equation("EQ-MEAS-CONF-122")
def _tail_radius(law: MeasurementErrorLaw) -> float:
    """Return a radius outside which the law has at most ``_TAIL`` of its mass.

    Args:
        law: A symmetric measurement-error law.

    Returns:
        The half-width of a rectangular law, else a radius ``R`` with
        ``2 F(-R) <= _TAIL`` found by doubling and bisection.

    References:
        [EQ-MEAS-CONF-122]. No mathematical equation of the registry is
        evaluated beyond the distribution function of the law.

    """
    half = law.half_width
    if half is not None:
        return half
    hi = law.sd
    for _ in range(400):
        if 2.0 * law.cdf(-hi) <= _TAIL:
            break
        hi *= 2.0
    lo = 0.5 * hi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if 2.0 * law.cdf(-mid) <= _TAIL:
            hi = mid
        else:
            lo = mid
    return hi


@_equation("EQ-MEAS-CONF-122")
def _common_grid(
    law: MeasurementErrorLaw,
    cuts: list[float],
    width: float,
    order: int,
    scale: float,
) -> tuple[list[float], list[float], float]:
    """Return nodes and density weights for the integral over the common error.

    Args:
        law: Law of the common error.
        cuts: Values of the common error at which the integrand has a kink in
            a derivative; they become panel ends.
        width: Largest panel width inside eight standard deviations.
        order: Gauss-Legendre nodes per panel there.
        scale: Width multiplier of the geometric growth outside.

    Returns:
        The nodes, the weights (panel weight times the density) and the mass
        of the law outside the grid.

    References:
        [EQ-MEAS-CONF-122]. No mathematical equation of the registry is
        evaluated beyond the density of the law.

    """
    radius = _tail_radius(law)
    core = min(radius, _CORE * law.sd)
    edges = sorted({-core, core, *(c for c in cuts if -core < c < core)})
    nodes, weights, _ = _panels(edges, width, order)
    tail_order = max(4, order // 2)
    x = core
    geometric = []
    while x < radius:
        x = min(x + max(scale * x, width), radius)
        geometric.append(x)
    for sign in (1.0, -1.0):
        extra = [sign * c for c in cuts if core < sign * c < radius]
        ends = sorted({core, *geometric, *extra})
        if len(ends) > 1:
            side, side_weights, _ = _panels(ends, math.inf, tail_order)
            nodes += [sign * v for v in side]
            weights += side_weights
    mass = 0.0 if law.half_width is not None else 2.0 * law.cdf(-radius)
    return nodes, [w * law.pdf(v) for v, w in zip(nodes, weights, strict=True)], mass


@_equation("EQ-MEAS-CONF-120")
@_equation("EQ-MEAS-CONF-121")
@_equation("EQ-MEAS-CONF-122")
def _lot_sums(
    items: int,
    mu: float,
    sd: float,
    rho: float,
    limits: tuple[float, float, float, float],
    item_error: MeasurementErrorLaw,
    common_error: MeasurementErrorLaw | None,
    order: int,
    shrink: float,
    max_nodes: int,
) -> tuple[float, float, float, int, int, int, float]:
    """Return the three lot probabilities on one grid.

    Args:
        items: Lot size.
        mu: Process mean.
        sd: Process standard deviation.
        rho: Common correlation of the true values.
        limits: Tolerance limits ``(lo, hi)`` and acceptance limits
            ``(alo, ahi)``, an open end being infinite.
        item_error: Law of the independent item errors ``w``.
        common_error: Law of the common error ``u``, or ``None``.
        order: Gauss-Legendre nodes per panel.
        shrink: Multiplier of every panel width (1 for the stated grid).
        max_nodes: Largest size of each grid.

    Returns:
        ``P(accept)``, ``P(conform)``, ``P(accept and conform)``, the numbers
        of nodes over the common error, over the factor and over the true
        value, and the mass of the common error outside its grid.

    Raises:
        ValueError: If a grid would need more than ``max_nodes`` nodes.

    References:
        [EQ-MEAS-CONF-120], [EQ-MEAS-CONF-121], [EQ-MEAS-CONF-122].

    """
    lo, hi, alo, ahi = limits
    s_in = sd * math.sqrt(1.0 - rho)
    spread = sd * math.sqrt(rho)
    reach = _FACTOR_RANGE * spread + _KERNEL * s_in
    item_scale = _scale(item_error)
    q_width = _RESOLUTION * shrink * min(s_in, item_scale)
    if rho == 0.0:
        factors = [(0.0, 1.0)]
    else:
        c_width = shrink * min(1.0, _RESOLUTION * s_in / spread)
        c_nodes, c_weights, _ = _panels([-_FACTOR_RANGE, _FACTOR_RANGE], c_width, order)
        factors = [
            (c, w * _INV_SQRT_2PI * math.exp(-0.5 * c * c))
            for c, w in zip(c_nodes, c_weights, strict=True)
        ]
    if len(factors) > max_nodes or 2.0 * reach / q_width * order > max_nodes:
        raise ValueError("the grid needs more than max_nodes nodes; raise max_nodes")
    t_values = []
    for c, _ in factors:
        m = mu + spread * c
        t_hi = 1.0 if math.isinf(hi) else _phi((hi - m) / s_in)
        t_lo = 0.0 if math.isinf(lo) else _phi((lo - m) / s_in)
        t_values.append(t_hi - t_lo)
    p_conf = math.fsum(
        w * t**items for (_, w), t in zip(factors, t_values, strict=True)
    )
    if common_error is None:
        commons = [(0.0, 1.0)]
        tail_mass = 0.0
    else:
        cuts = [
            a - kink - t_edge
            for a in (alo, ahi)
            for t_edge in (lo, hi)
            for kink in item_error.kinks()
            if math.isfinite(a) and math.isfinite(t_edge)
        ]
        u_width = _RESOLUTION * shrink * min(_scale(common_error), s_in, item_scale)
        if 2.0 * _CORE * common_error.sd / u_width * order > max_nodes:
            raise ValueError(
                "the grid needs more than max_nodes nodes; raise max_nodes"
            )
        u_nodes, u_weights, tail_mass = _common_grid(
            common_error, cuts, u_width, order, shrink
        )
        commons = list(zip(u_nodes, u_weights, strict=True))
    q_cuts = [t_edge for t_edge in (lo, hi) if math.isfinite(t_edge)]
    shared = not item_error.kinks()
    cache: tuple[list[float], list[float], list[tuple[int, list[float]]]] | None = None
    p_acc = p_joint = 0.0
    item_nodes = 0
    inv = 1.0 / s_in
    for u, wu in commons:
        x_lo = mu - reach + u
        x_hi = mu + reach + u
        bound = 1.0
        if math.isfinite(ahi) and x_lo >= ahi:
            bound = min(bound, item_error.cdf(ahi - x_lo))
        if math.isfinite(alo) and x_hi <= alo:
            bound = min(bound, item_error.cdf(x_hi - alo))
        if wu * bound < _PRUNE:
            continue
        if cache is None or not shared:
            edges = {mu - reach, mu + reach, *q_cuts}
            for a in (alo, ahi):
                if math.isfinite(a):
                    edges.update(a - u - kink for kink in item_error.kinks())
            grid = sorted(e for e in edges if mu - reach <= e <= mu + reach)
            q_nodes, q_weights, _ = _panels(grid, q_width, order)
            kernels = []
            for c, _ in factors:
                m = mu + spread * c
                j0 = bisect_left(q_nodes, m - _KERNEL * s_in)
                j1 = bisect_right(q_nodes, m + _KERNEL * s_in)
                kernels.append(
                    (
                        j0,
                        [math.exp(-0.5 * ((q - m) * inv) ** 2) for q in q_nodes[j0:j1]],
                    )
                )
            cache = (q_nodes, q_weights, kernels)
            item_nodes = max(item_nodes, len(q_nodes))
        q_nodes, q_weights, kernels = cache
        scaled = [
            max(item_error.cdf(ahi - u - q) - item_error.cdf(alo - u - q), 0.0)
            * w
            * _INV_SQRT_2PI
            * inv
            for q, w in zip(q_nodes, q_weights, strict=True)
        ]
        i_lo = bisect_left(q_nodes, lo)
        i_hi = bisect_right(q_nodes, hi)
        for (_, wc), (j0, kernel) in zip(factors, kernels, strict=True):
            weight = wc * wu
            if weight < _PRUNE:
                continue
            j1 = j0 + len(kernel)
            a_val = sum(map(mul, kernel, scaled[j0:j1]))
            k0 = max(j0, i_lo)
            k1 = min(j1, i_hi)
            b_val = sum(map(mul, kernel[k0 - j0 : k1 - j0], scaled[k0:k1]))
            p_acc += weight * a_val**items
            p_joint += weight * b_val**items
    return p_acc, p_conf, p_joint, len(commons), len(factors), item_nodes, tail_mass


@_equation("EQ-MEAS-CONF-120")
@_equation("EQ-MEAS-CONF-121")
@_equation("EQ-MEAS-CONF-122")
@_source(
    "REF-JCGM-106-2012",
    where="Section 9.5.2.2, Eqs. (17)-(18)",
    review="equation_read",
    relation="background",
    note=(
        "The false-accept and false-reject event integrals are generalized to a "
        "lot with shared error."
    ),
)
@_scientific_method(
    "uncertis.lot_risks_common_error", operation="uq.lot.acceptance_risks"
)
def lot_risks_common_error(
    items: int,
    process_mean: float,
    process_sd: float,
    item_error: MeasurementErrorLaw,
    common_error: MeasurementErrorLaw | None = None,
    *,
    process_correlation: float = 0.0,
    lower: float | None = None,
    upper: float | None = None,
    accept_lower: float | None = None,
    accept_upper: float | None = None,
    order: int = 12,
    halving: bool = False,
    max_nodes: int = 200_000,
) -> CommonErrorLotRisks:
    """Return a lot's risks when the readings share a common error.

    Every reading is ``y_i = q_i + u + w_i`` with a common error ``u`` of law
    ``common_error`` and independent item errors ``w_i`` of law
    ``item_error``. The probabilities of acceptance, of conformity and of both
    are double expectations over the common factor of the process and the
    common error of the ``k``-th power of the single-item probabilities of
    one value of each, an integral over the true value of an item
    [EQ-MEAS-CONF-120]; the risks are their differences [EQ-MEAS-CONF-121].

    Args:
        items: Number of items ``k`` in the lot, at least 1.
        process_mean: Common mean ``mu`` of the true values.
        process_sd: Positive common standard deviation ``s`` of the true
            values.
        item_error: Law of the independent error of each reading.
        common_error: Law of the error shared by all readings of the lot, or
            ``None`` for no shared error (the lot of
            :func:`uncertis.engineering.risk.lot_risks_nonnormal`).
        process_correlation: Common correlation ``rho`` in ``[0, 1)`` of the
            true values.
        lower: Lower tolerance limit or ``None``.
        upper: Upper tolerance limit or ``None``.
        accept_lower: Lower acceptance limit; defaults to ``lower``.
        accept_upper: Upper acceptance limit; defaults to ``upper``.
        order: Gauss-Legendre nodes per panel, at least 2.
        halving: Repeat the computation with every panel width halved and
            report the difference, returning the finer result.
        max_nodes: Largest number of nodes of each grid.

    Returns:
        The risks, the probabilities they are built from, the grid sizes, the
        mass of the common error left out and, if requested, the halving
        difference.

    Raises:
        ValueError: If a size or a value is out of range, no tolerance limit
            is given, a limit pair is reversed, a law is not a
            ``MeasurementErrorLaw`` or a grid would need more than
            ``max_nodes`` nodes.

    References:
        [EQ-MEAS-CONF-120], [EQ-MEAS-CONF-121], [EQ-MEAS-CONF-122],
        [REF-JCGM-106-2012, Section 9.5.2].

    """
    integer_at_least(max_nodes, "max_nodes", 0)
    if isinstance(items, bool) or not isinstance(items, int) or items < 1:
        raise ValueError("items must be an integer of at least 1")
    mu = float(require_finite_real(process_mean, name="process_mean"))
    sd = float(require_finite_real(process_sd, name="process_sd"))
    rho = float(require_finite_real(process_correlation, name="process_correlation"))
    if sd <= 0.0:
        raise ValueError("process_sd must be positive")
    if not 0.0 <= rho < 1.0:
        raise ValueError("process_correlation must lie in [0, 1)")
    if isinstance(order, bool) or not isinstance(order, int) or order < 2:
        raise ValueError("order must be an integer of at least 2")
    if not isinstance(item_error, MeasurementErrorLaw):
        raise ValueError("item_error must be a MeasurementErrorLaw")
    if common_error is not None and not isinstance(common_error, MeasurementErrorLaw):
        raise ValueError("common_error must be a MeasurementErrorLaw or None")
    if lower is None and upper is None:
        raise ValueError("at least one tolerance limit is required")
    lo = -math.inf if lower is None else float(require_finite_real(lower, name="lower"))
    hi = math.inf if upper is None else float(require_finite_real(upper, name="upper"))
    alo = lo if accept_lower is None else float(accept_lower)
    ahi = hi if accept_upper is None else float(accept_upper)
    if math.isnan(alo) or math.isnan(ahi):
        raise ValueError("acceptance limits must not be NaN")
    if lo >= hi or alo >= ahi:
        raise ValueError("limits must satisfy lower < upper")
    limits = (lo, hi, alo, ahi)
    args = (items, mu, sd, rho, limits, item_error, common_error, order)
    coarse = _lot_sums(*args, 1.0, max_nodes)
    if halving:
        fine = _lot_sums(*args, 0.5, max_nodes)
        difference = max(abs(a - b) for a, b in zip(coarse[:3], fine[:3], strict=True))
        difference = max(
            difference,
            abs((coarse[0] - coarse[2]) - (fine[0] - fine[2])),
            abs((coarse[1] - coarse[2]) - (fine[1] - fine[2])),
        )
        final = fine
    else:
        difference = math.nan
        final = coarse
    p_acc, p_conf, p_joint, n_common, n_factor, n_item, tail = final
    consumer = p_acc - p_joint
    return CommonErrorLotRisks(
        consumer,
        p_conf - p_joint,
        p_acc,
        p_conf,
        p_joint,
        consumer / p_acc if p_acc > 0.0 else math.nan,
        items,
        n_common,
        n_factor,
        n_item,
        tail,
        difference,
    )
