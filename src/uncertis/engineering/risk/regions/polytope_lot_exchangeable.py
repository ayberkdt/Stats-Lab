"""Lot risks of polytope regions when the true values share one lot effect.

The items of :mod:`uncertis.engineering.risk.regions.polytope_lot` are independent. Here
the true value of item ``i`` of group ``j`` is ``x_i = m_j + g + d_i`` with one
lot effect ``g ~ N(0, Sigma_g)`` in ``R^k`` common to every item of the lot
(for example a batch effect of the process), independent of the item deviations
``d_i ~ N(0, Sq_j)`` and of the reading errors ``e_i ~ N(0, Se_j)``; the pairs
``(d_i, e_i)`` are independent across items and the reading is ``y_i = x_i +
e_i``. Two items of the lot have the covariance ``Sigma_g`` between their true
values, so the true values of the lot are correlated, and for one component
the correlation of two items of one group is ``Sg / (Sg + Sq)`` (an
exchangeable correlation). ``g`` has the dimension ``k`` of the items, so every
group must have one dimension. Item ``i`` conforms when ``x_i`` lies in its
tolerance polytope and is accepted when ``y_i`` lies in its acceptance
polytope (both :class:`uncertis.engineering.risk.Polyhedron`).

*What is derived here.* Given ``g`` the items are independent and ``x_i ~
N(m_j + g, Sq_j)``: both the tolerance probability and the acceptance
probability depend on ``g`` (the law of the item is shifted by ``g``, unlike a
shared reading error, which moves only the acceptance region). With
``pa_j(g) = P(x + e in A_j)``, ``pc_j(g) = P(x in T_j)`` and ``pj_j(g) = P(x
in T_j, x + e in A_j)`` for ``x ~ N(m_j + g, Sq_j)`` (the single-item
probabilities of [EQ-MEAS-CONF-082] with the mean ``m_j + g``)

``P(accept) = E_g[prod_j pa_j(g)^(n_j)]``, ``P(conform) = E_g[prod_j
pc_j(g)^(n_j)]``, ``P(accept and conform) = E_g[prod_j pj_j(g)^(n_j)]``

and the consumer's and producer's risks are the differences of these
[EQ-MEAS-CONF-142]. Each expectation in general differs from the product of the
expectations, so ignoring the lot effect (``Sigma_g`` added to ``Sq``, which
keeps each item's marginal law but makes them independent) gives other
probabilities. With ``Sigma_g = 0`` the result is that of
:func:`uncertis.engineering.risk.polytope_lot_risks` (the same calls, the same numbers).

*Quadrature (derived here, copied from the shared-error module).* ``Sigma_g =
F F'`` by the pivoted Cholesky factorisation of
:mod:`uncertis.engineering.risk.regions.polytope_lot_shared` (classical, not read; the
private routines ``_factor`` and ``_nodes`` of that module are imported, not
changed), so a direction with variance below ``1e-12`` times the largest counts
as zero. The expectation over ``g = F z`` is evaluated by the tensor
probabilists' Gauss-Hermite rule of ``order`` nodes per direction and, to
report a difference, of ``order - 1``. The integrands are smooth and not
polynomial, so the rule is not exact and no bound is claimed. The number of
single-item calls is ``G (order**r + (order - 1)**r)`` for ``G`` groups, ``r``
is at most 3 and that number at most 1000.

*Errors reported.* Two errors are reported separately and neither is a bound:
the difference between the two orders (``quadrature_error_*``, a heuristic
indication of the error of the lower order, which can be small by accident) and
the lattice errors of the single-item routine, propagated to first order over
the groups [EQ-MEAS-CONF-131] and averaged with the quadrature weights (derived
here: the weighted sum bounds the standard deviation of the weighted sum of the
node probabilities by the triangle inequality, and equals it if the node errors
are perfectly correlated; that holds only when the lattice shifts are the same
at every node). Unlike
the shared reading error, the probability of conformity depends on ``g`` and has
its own quadrature error.

*What was read, what is classical.* No source was read. Classical and not read:
the pivoted Cholesky factorisation, the Gauss-Hermite rule (the repository's own
routine) and the conditioning on ``g``.

*What the tests check* (``tests/test_risk_conformity_polytope_lot_exchangeable.py``).
``Sigma_g = 0`` equals :func:`uncertis.engineering.risk.polytope_lot_risks` field by
field. One component with interval regions agrees with an independent quadrature of
products of :class:`statistics.NormalDist` terms written in the test, within windows
built from the reported lattice and quadrature errors. Two off-centre groups with a
nonzero ``Sigma_g`` agree with the same independent calculation, and flipping the sign
of ``g`` for one group moves that calculation outside the window. A seeded simulation of
whole lots agrees within four Monte Carlo standard errors. The independent-item
approximation is shown to differ, and the refusals are tested. Nothing here is verified
against a published table.

References:
    [EQ-MEAS-CONF-142], [EQ-MEAS-CONF-131], [EQ-MEAS-CONF-082],
    [REF-JCGM-106-2012, Sections 9.5.2 to 9.5.4].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.engineering.risk.regions.polyhedron import polyhedron_global_risks
from uncertis.engineering.risk.regions.polytope_lot import (
    PolytopeLotItem,
    _groups,
    _lot_probability,
    polytope_lot_risks,
)
from uncertis.engineering.risk.regions.polytope_lot_shared import (
    _MAX_CALLS,
    _MAX_ORDER,
    _MAX_RANK,
    _factor,
    _nodes,
)

__all__ = [
    "ExchangeablePolytopeLotRisks",
    "polytope_lot_risks_exchangeable",
]


@dataclass(frozen=True)
class ExchangeablePolytopeLotRisks:
    """Global risks of a lot whose true values share one normal lot effect.

    Args:
        consumer_risk: ``P(accept lot and not all items conform)``.
        producer_risk: ``P(reject lot and all items conform)``.
        probability_accept: ``P(every reading in its acceptance polytope)``.
        probability_all_conforming: ``P(every true value conforms)``.
        accept_and_all_conforming: ``P(accept lot and all conform)``.
        conditional_consumer_risk: ``consumer_risk / probability_accept``
            (``nan`` when the lot is never accepted).
        error_accept: Lattice error of ``probability_accept``.
        error_conform: Lattice error of ``probability_all_conforming``.
        error_joint: Lattice error of ``accept_and_all_conforming``.
        error_consumer: ``error_accept + error_joint``.
        error_producer: ``error_conform + error_joint``.
        quadrature_error_accept: Absolute difference of ``probability_accept``
            between ``order`` and ``order - 1`` nodes per direction.
        quadrature_error_conform: The same for ``probability_all_conforming``.
        quadrature_error_joint: The same for ``accept_and_all_conforming``.
        quadrature_error_consumer: The same for ``consumer_risk``.
        quadrature_error_producer: The same for ``producer_risk``.
        order: Gauss-Hermite nodes per direction (0 when the rank is zero).
        rank: Rank of ``Sigma_g`` at the threshold of the module.
        nodes: Number of quadrature nodes (1 when the rank is zero).
        items: Number of items of the lot.
        groups: Number of groups.

    A quadrature error is the difference between two orders and a lattice
    error is a first-order standard error; neither is a bound. The risks are
    not clamped at zero.

    References:
        [EQ-MEAS-CONF-142].

    """

    consumer_risk: float
    producer_risk: float
    probability_accept: float
    probability_all_conforming: float
    accept_and_all_conforming: float
    conditional_consumer_risk: float
    error_accept: float
    error_conform: float
    error_joint: float
    error_consumer: float
    error_producer: float
    quadrature_error_accept: float
    quadrature_error_conform: float
    quadrature_error_joint: float
    quadrature_error_consumer: float
    quadrature_error_producer: float
    order: int
    rank: int
    nodes: int
    items: int
    groups: int


@_equation("EQ-MEAS-CONF-131")
@_equation("EQ-MEAS-CONF-142")
def _evaluate(
    groups: Sequence[PolytopeLotItem],
    nodes: Sequence[tuple[float, tuple[float, ...]]],
    lattice_points: int,
    lattice_copies: int,
) -> dict[str, float]:
    """Return the quadrature averages of the lot probabilities and errors.

    Args:
        groups: The groups of the lot.
        nodes: Weights and lot-effect values of the quadrature rule.
        lattice_points: Lattice points per copy.
        lattice_copies: Number of shifted copies.

    Returns:
        The probabilities ``acc``, ``joint`` and ``conf`` and their lattice
        errors ``e_acc``, ``e_joint`` and ``e_conf``.

    References:
        [EQ-MEAS-CONF-142], [EQ-MEAS-CONF-131].

    """
    counts = [g.count for g in groups]
    out = dict.fromkeys(("acc", "joint", "conf", "e_acc", "e_joint", "e_conf"), 0.0)
    for weight, shift in nodes:
        singles = [
            polyhedron_global_risks(
                g.tolerance,
                g.acceptance,
                tuple(m + s for m, s in zip(g.prior_mean, shift, strict=True)),
                g.prior_covariance,
                g.error_covariance,
                lattice_points=lattice_points,
                lattice_copies=lattice_copies,
            )
            for g in groups
        ]
        ej = [r.error_joint for r in singles]
        ea = [
            math.sqrt(max(r.error_consumer**2 - r.error_joint**2, 0.0)) for r in singles
        ]
        ec = [
            math.sqrt(max(r.error_producer**2 - r.error_joint**2, 0.0)) for r in singles
        ]
        for key, values, errors in (
            ("acc", [r.probability_accept for r in singles], ea),
            ("joint", [r.accept_and_conform for r in singles], ej),
            ("conf", [r.probability_conform for r in singles], ec),
        ):
            p, e = _lot_probability(values, counts, errors)
            out[key] += weight * p
            out["e_" + key] += weight * e
    return out


@_equation("EQ-MEAS-CONF-082")
@_equation("EQ-MEAS-CONF-131")
@_equation("EQ-MEAS-CONF-142")
@_source(
    "REF-JCGM-106-2012",
    where="Section 9.5.2.2, Eqs. (17)-(18)",
    review="equation_read",
    relation="background",
    note=(
        "The event definitions carry over; the exchangeable normal lot effect "
        "is a local model."
    ),
)
@_scientific_method(
    "uncertis.polytope_lot_risks_exchangeable",
    operation="engineering.risk.lot_conformance_risks",
)
def polytope_lot_risks_exchangeable(
    items: Sequence[PolytopeLotItem],
    lot_covariance: Sequence[Sequence[float]],
    *,
    order: int = 5,
    lattice_points: int = 4093,
    lattice_copies: int = 8,
) -> ExchangeablePolytopeLotRisks:
    """Return a lot's risks when the true values share one normal lot effect.

    The true value of every item is ``m_j + g + d_i`` with one ``g ~ N(0,
    Sigma_g)`` for the whole lot. Given ``g`` the items are independent with
    the mean shifted by ``g``, so ``P(accept)``, ``P(conform)`` and
    ``P(accept and conform)`` are expectations over ``g`` of products of
    single-item probabilities and the risks are their differences
    [EQ-MEAS-CONF-142]. The expectation is evaluated by a tensor Gauss-Hermite
    rule in the whitened lot effect, at ``order`` and ``order - 1`` nodes per
    direction. For ``lot_covariance = 0`` the result is that of
    :func:`uncertis.engineering.risk.polytope_lot_risks`.

    Args:
        items: Groups of identical items
        (:class:`uncertis.engineering.risk.PolytopeLotItem`)
            of one dimension ``k``; their ``prior_covariance`` is the
            covariance of the item deviation ``d_i``, without the lot effect.
        lot_covariance: Symmetric positive semidefinite ``k`` by ``k``
            covariance ``Sigma_g`` of the lot effect; rank at most 3.
        order: Gauss-Hermite nodes per direction, 2 to 30.
        lattice_points: Lattice points per copy, 4093 or 16381.
        lattice_copies: Number of shifted copies, at least 2.

    Returns:
        The lot risks, their probabilities, the lattice errors and the
        quadrature errors.

    Raises:
        ValueError: If ``items`` is empty or holds a wrong entry, the groups
            differ in dimension, ``lot_covariance`` is not a finite symmetric
            positive semidefinite ``k`` by ``k`` matrix of rank at most 3,
            ``order`` is out of range, the rule would need more than 1000
            single-item calls or a lattice parameter is out of range.

    References:
        [EQ-MEAS-CONF-142], [EQ-MEAS-CONF-131], [EQ-MEAS-CONF-082],
        [REF-JCGM-106-2012, Sections 9.5.2 to 9.5.4].

    """
    groups = _groups(items)
    size = groups[0].tolerance.dimension
    if any(g.tolerance.dimension != size for g in groups):
        raise ValueError("every group must have the dimension of the lot effect")
    if isinstance(order, bool) or not isinstance(order, int):
        raise ValueError("order must be an integer")
    if not 2 <= order <= _MAX_ORDER:
        raise ValueError(f"order must lie between 2 and {_MAX_ORDER}")
    try:
        columns = _factor(lot_covariance, size)
    except ValueError as exc:
        raise ValueError(
            str(exc).replace("error_covariance_shared", "lot_covariance")
        ) from None
    rank = len(columns)
    if rank > _MAX_RANK:
        raise ValueError(
            f"the lot effect must have rank at most {_MAX_RANK}: a tensor rule "
            "needs order**rank quadrature nodes, each costing one single-item "
            "call per group"
        )
    calls = len(groups) * (order**rank + (order - 1) ** rank) if rank else 0
    if calls > _MAX_CALLS:
        raise ValueError(
            f"{len(groups)} groups at order {order} in {rank} directions need "
            f"{calls} single-item calls, more than {_MAX_CALLS}"
        )
    if rank == 0:
        b = polytope_lot_risks(
            groups, lattice_points=lattice_points, lattice_copies=lattice_copies
        )
        return ExchangeablePolytopeLotRisks(
            b.consumer_risk,
            b.producer_risk,
            b.probability_accept,
            b.probability_all_conforming,
            b.accept_and_all_conforming,
            b.conditional_consumer_risk,
            b.error_accept,
            b.error_conform,
            b.error_joint,
            b.error_consumer,
            b.error_producer,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0,
            0,
            1,
            b.items,
            b.groups,
        )
    high = _evaluate(groups, _nodes(columns, order), lattice_points, lattice_copies)
    low = _evaluate(groups, _nodes(columns, order - 1), lattice_points, lattice_copies)
    p_acc, p_joint, p_conf = high["acc"], high["joint"], high["conf"]
    consumer = p_acc - p_joint
    producer = p_conf - p_joint
    return ExchangeablePolytopeLotRisks(
        consumer,
        producer,
        p_acc,
        p_conf,
        p_joint,
        consumer / p_acc if p_acc > 0.0 else math.nan,
        high["e_acc"],
        high["e_conf"],
        high["e_joint"],
        high["e_acc"] + high["e_joint"],
        high["e_conf"] + high["e_joint"],
        abs(p_acc - low["acc"]),
        abs(p_conf - low["conf"]),
        abs(p_joint - low["joint"]),
        abs(consumer - (low["acc"] - low["joint"])),
        abs(producer - (low["conf"] - low["joint"])),
        order,
        rank,
        order**rank,
        sum(g.count for g in groups),
        len(groups),
    )
