"""Lot risks of items whose readings have a non-normal measurement error.

A lot of ``k`` items has true values with an exchangeable normal law,
``q_i = mu + s (sqrt(rho) c + sqrt(1 - rho) z_i)`` with ``c`` and the ``z_i``
independent standard normal variables and ``0 <= rho < 1`` (``rho = 0`` is a
lot of independent items), and readings ``y_i = q_i + e_i`` whose errors are
independent of each other and of the true values, with a common
:class:`uncertis.engineering.risk.MeasurementErrorLaw` of known standard deviation (a
Student-t, rectangular, normal or scale-mixture law). The lot is accepted
when every reading lies in its acceptance interval and conforms when every
true value lies in its tolerance interval. The module extends
:mod:`uncertis.engineering.risk.lot.correlated` and
:func:`uncertis.engineering.risk.global_risks_nonnormal` to the lot (derived here).

*Reduction.* Given the common factor ``c`` the items are independent and
identically distributed with ``q_i ~ N(m_c, s_w^2)``, ``m_c = mu + s sqrt(rho)
c`` and ``s_w = s sqrt(1 - rho)``. With ``P_acc(q) = F_e(A_U - q) - F_e(A_L -
q)`` the probability that an item is accepted is
``a(c) = int phi(q; m_c, s_w) P_acc(q) dq``, that it is accepted and conforms
``b(c)`` (the same integral over the tolerance interval) and that it conforms
``t(c) = Phi((T_U - m_c) / s_w) - Phi((T_L - m_c) / s_w)``. The lot
probabilities are the integrals over ``c`` of the ``k``-th powers,
``P(accept) = E[a(c)^k]``, ``P(conform) = E[t(c)^k]`` and
``P(accept and conform) = E[b(c)^k]``, and the consumer's and producer's lot
risks are ``P(accept) - P(accept and conform)`` and ``P(conform) -
P(accept and conform)`` [EQ-MEAS-CONF-072], [EQ-MEAS-CONF-073]. The integrals
over ``q`` use one fixed Gauss-Legendre grid in panels that end at the limits
and at the ends of a rectangular error's support, so that ``P_acc`` is
evaluated once for all values of ``c``; the integral over ``c`` uses
Gauss-Legendre panels of unit width.

*Limits.* At ``k = 1`` the lot risks equal the single-item global risks of
:func:`uncertis.engineering.risk.global_risks_nonnormal` for every ``rho``, a normal
error gives the results of :func:`uncertis.engineering.risk.lot_global_risks`, and a
Student-t error with fixed standard deviation tends to the normal error as its degrees
of freedom grow (its distribution function converges uniformly, and every quantity above
is a bounded integral of it), the difference being of order ``1 / dof``.

References:
    [EQ-MEAS-CONF-072], [EQ-MEAS-CONF-073], [REF-JCGM-106-2012,
    Sections 9.5.2 to 9.5.4], [REF-JKB-1995, Chapter 28].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import integer_at_least
from uncertis.engineering.risk.conformity.nonnormal import MeasurementErrorLaw
from uncertis.engineering.risk.conformity.scalar import _legendre_rule

__all__ = ["NonNormalLotRisks", "lot_risks_nonnormal"]

_STANDARD = NormalDist()
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_RANGE = 12.0
_FACTOR_RANGE = 8.5


@dataclass(frozen=True)
class NonNormalLotRisks:
    """Risks of accepting a lot only when every reading is accepted.

    Args:
        consumer_risk: ``P(accept lot and not every item conforms)``.
        producer_risk: ``P(reject lot and every item conforms)``.
        probability_accept: ``P(every reading in its acceptance interval)``.
        probability_all_conforming: ``P(every true value conforms)``.
        accept_and_all_conforming: ``P(accept lot and every item conforms)``.
        conditional_consumer_risk: ``consumer_risk / probability_accept``
            (``nan`` when the lot is never accepted).
        items: Lot size ``k``.
        nodes: Number of nodes of the grid over the true value.

    References:
        [EQ-MEAS-CONF-073].

    """

    consumer_risk: float
    producer_risk: float
    probability_accept: float
    probability_all_conforming: float
    accept_and_all_conforming: float
    conditional_consumer_risk: float
    items: int
    nodes: int


@_equation("EQ-MEAS-CONF-072")
def _panels(
    edges: Sequence[float], width: float, order: int
) -> tuple[list[float], list[float], list[tuple[float, float]]]:
    """Return composite Gauss-Legendre nodes over consecutive intervals.

    Args:
        edges: Increasing interval ends.
        width: Largest panel width; an interval is split into equal panels
            no wider than this.
        order: Gauss-Legendre nodes per panel.

    Returns:
        The nodes, the weights and the panel ends.

    References:
        [EQ-MEAS-CONF-072]. No mathematical equation of the registry is
        evaluated beyond the quadrature rule.

    """
    base_nodes, base_weights = _legendre_rule(order)
    nodes: list[float] = []
    weights: list[float] = []
    ends: list[tuple[float, float]] = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        count = max(1, math.ceil((hi - lo) / width))
        step = (hi - lo) / count
        for i in range(count):
            a = lo + i * step
            half = 0.5 * step
            mid = a + half
            ends.append((a, a + step))
            for x, w in zip(base_nodes, base_weights, strict=True):
                nodes.append(mid + half * x)
                weights.append(half * w)
    return nodes, weights, ends


@_equation("EQ-MEAS-CONF-072")
@_equation("EQ-MEAS-CONF-073")
@_source(
    "REF-JCGM-106-2012",
    where="Section 9.5.2.2, Eqs. (17)-(18)",
    review="equation_read",
    relation="background",
    note=(
        "The general risk events are carried over to a lot with a supplied "
        "error law."
    ),
)
@_scientific_method(
    "uncertis.lot_risks_nonnormal", operation="engineering.risk.lot_conformity_risks"
)
def lot_risks_nonnormal(
    items: int,
    process_mean: float,
    process_sd: float,
    error: MeasurementErrorLaw,
    *,
    process_correlation: float = 0.0,
    lower: float | None = None,
    upper: float | None = None,
    accept_lower: float | None = None,
    accept_upper: float | None = None,
    order: int = 12,
    max_nodes: int = 200_000,
) -> NonNormalLotRisks:
    """Return the lot's consumer's and producer's risks for a given error law.

    The lot has ``items`` true values that are exchangeable normal with a
    common correlation ``process_correlation``; every reading adds an
    independent error with the law ``error``. The probabilities of
    acceptance, of conformity and of both are expectations over the common
    factor of the ``k``-th power of the single-item probabilities, each a
    one-dimensional integral over the true value of an item
    [EQ-MEAS-CONF-072]; the risks are their differences
    [EQ-MEAS-CONF-073].

    Args:
        items: Number of items ``k`` in the lot, at least 1.
        process_mean: Common mean ``mu`` of the true values.
        process_sd: Positive common standard deviation ``s`` of the true
            values.
        error: Error law of every reading (known scale).
        process_correlation: Common correlation ``rho`` in ``[0, 1)`` of the
            true values.
        lower: Lower tolerance limit or ``None``.
        upper: Upper tolerance limit or ``None``.
        accept_lower: Lower acceptance limit; defaults to ``lower``.
        accept_upper: Upper acceptance limit; defaults to ``upper``.
        order: Gauss-Legendre nodes per panel.
        max_nodes: Largest number of nodes of the grid over the true value.

    Returns:
        The risks and the probabilities they are built from.

    Raises:
        ValueError: If a size or a value is out of range, no tolerance limit
            is given, a limit pair is reversed, or the grid would need more
            than ``max_nodes`` nodes (a correlation very close to 1).

    References:
        [EQ-MEAS-CONF-072], [EQ-MEAS-CONF-073], [REF-JCGM-106-2012,
        Section 9.5.2].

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
    s_w = sd * math.sqrt(1.0 - rho)
    root_rho = math.sqrt(rho)
    reach = _RANGE * sd
    cuts = {mu - reach, mu + reach}
    for edge in (lo, hi):
        if math.isfinite(edge):
            cuts.add(edge)
    for edge in (alo, ahi):
        for kink in error.kinks():
            cuts.add(edge - kink)
    edges = sorted(c for c in cuts if mu - reach <= c <= mu + reach)
    width = min(s_w, error.sd)
    estimate = math.ceil(2.0 * reach / width) * order
    if estimate > max_nodes:
        raise ValueError("the grid needs more than max_nodes nodes; raise max_nodes")
    q_nodes, q_weights, _ = _panels(edges, width, order)
    accept = [max(error.cdf(ahi - q) - error.cdf(alo - q), 0.0) for q in q_nodes]
    inside = [lo <= q <= hi for q in q_nodes]
    if rho == 0.0:
        factors = [(0.0, 1.0)]
    else:
        c_nodes, c_weights, _ = _panels([-_FACTOR_RANGE, _FACTOR_RANGE], 1.0, order)
        factors = [
            (c, w * _INV_SQRT_2PI * math.exp(-0.5 * c * c))
            for c, w in zip(c_nodes, c_weights, strict=True)
        ]
    p_acc = p_conf = p_joint = 0.0
    for c, weight in factors:
        m = mu + sd * root_rho * c
        a = b = 0.0
        for q, w, p, ok in zip(q_nodes, q_weights, accept, inside, strict=True):
            z = (q - m) / s_w
            g = w * _INV_SQRT_2PI * math.exp(-0.5 * z * z) / s_w * p
            a += g
            if ok:
                b += g
        t_hi = 1.0 if math.isinf(hi) else _STANDARD.cdf((hi - m) / s_w)
        t_lo = 0.0 if math.isinf(lo) else _STANDARD.cdf((lo - m) / s_w)
        p_acc += weight * a**items
        p_conf += weight * (t_hi - t_lo) ** items
        p_joint += weight * b**items
    consumer = p_acc - p_joint
    return NonNormalLotRisks(
        consumer,
        p_conf - p_joint,
        p_acc,
        p_conf,
        p_joint,
        consumer / p_acc if p_acc > 0.0 else math.nan,
        items,
        len(q_nodes),
    )
