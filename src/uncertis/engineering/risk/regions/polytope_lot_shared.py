"""Lot risks of polytope regions when the items share a normal reading error.

The items of :mod:`uncertis.engineering.risk.regions.polytope_lot` are independent and
each reading carries only its own error. Here every reading of the lot carries
in addition the same unknown error vector ``u ~ N(0, Sigma_u)`` in ``R^k``
(for example the calibration error of the instrument used for the whole lot),
so item ``i`` is read as ``y_i = q_i + e_i + u`` with ``q_i ~ N(mu_i, Sq_i)``
and ``e_i ~ N(0, Se_i)`` as before, ``u`` independent of every ``q_i`` and
``e_i``, and the pairs ``(q_i, e_i)`` independent across items. ``u`` has the
dimension ``k`` of the items, so every group of the lot must have one
dimension. Item ``i`` conforms when ``q_i`` lies in its tolerance polytope
``T_i = {x : A_T x <= c_T}`` and is accepted when ``y_i`` lies in its
acceptance polytope ``A_i = {x : A_A x <= c_A}`` (both
:class:`uncertis.engineering.risk.Polyhedron`).

*What is derived here.* Given ``u`` the items are independent, and the reading
of item ``i`` is accepted exactly when ``q_i + e_i`` lies in the acceptance
polytope moved by ``-u``, ``A_i(u) = {x : A_A x <= c_A - A_A u}``. With
``pa_i(u) = P(q_i + e_i in A_i(u))`` and ``pj_i(u) = P(q_i in T_i, q_i + e_i in
A_i(u))`` (the single-item probabilities of [EQ-MEAS-CONF-082] for the moved
acceptance polytope) and ``pc_i = P(q_i in T_i)``, which does not depend on
``u``,

``P(accept) = E_u[ prod_i pa_i(u) ]``, ``P(accept and conform) = E_u[ prod_i
pj_i(u) ]``, ``P(conform) = prod_i pc_i``

and the consumer's risk ``P(accept) - P(accept and conform)`` and the
producer's risk ``P(conform) - P(accept and conform)`` are differences
[EQ-MEAS-CONF-140]. Items of one specification are given once with a count, as
in :class:`uncertis.engineering.risk.PolytopeLotItem`, so ``prod_i`` is ``prod_j
p_j(u)^(n_j)`` over groups. The expectations over ``u`` are the whole content
of the shared error: they differ from the product of the expectations, which
is what the independent-item module would compute with the variance of ``u``
added to ``Se_i``.

*Quadrature (derived here).* ``Sigma_u`` is factored as ``F F'`` with ``F``
of size ``k`` by ``r`` by a pivoted Cholesky factorisation (classical, not
read): the largest remaining diagonal element is taken as pivot until every
remaining diagonal element is at most ``1e-12`` times the largest diagonal
element of ``Sigma_u``. The rank ``r`` is the number of pivots taken: a
direction whose variance is below ``1e-12`` times the largest is treated as
zero, so a matrix that is nearly singular at that level is decided by that
threshold and not by the exact rank. A matrix is accepted as positive
semidefinite when, after the last pivot, every entry of the remaining Schur
complement is at most that threshold in absolute value (a symmetric matrix
that fails this has a negative direction larger than the threshold, or an
off-diagonal entry that no positive semidefinite matrix with those diagonal
elements can have); it is refused otherwise. With ``u = F z`` and ``z ~ N(0,
I_r)`` the expectation over ``u`` is an expectation over ``r`` independent
standard normal variables, and it is evaluated by the tensor product of the
probabilists' Gauss-Hermite rule of ``order`` nodes per direction
(:func:`uncertis.uq.modeling.gauss_hermite`), which is exact for a polynomial of
degree at most ``2 order - 1`` in each direction. The functions
``prod_j p_j(u)^(n_j)`` are smooth but not polynomial, so the rule is not
exact; the expectation of a non-polynomial function is approximated and no
bound of the error is claimed. At each node the single-item routine
:func:`uncertis.engineering.risk.polyhedron_global_risks` is called for each group with
the moved acceptance polytope. The number of single-item calls is ``G
(order**r + (order - 1)**r)`` for ``G`` groups and each costs from a fraction
of a second to several seconds (more with more components, a larger
``lattice_copies`` or a larger ``lattice_points``), so ``r`` is limited to 3
and that number to ``1000``: the cost of a tensor rule grows as ``order**r`` and
a larger dimension needs a different rule, which is not provided. The number
of components ``k`` of the items is not limited by this; only the rank of
``Sigma_u`` is. For ``Sigma_u = 0`` the rank is zero and the result is that of
:func:`uncertis.engineering.risk.polytope_lot_risks` with the same arguments (the same
calls, so the same numbers; ``order`` is then not used and is reported as
zero).

*Errors reported.* Two errors are reported separately and neither is a bound.
(1) The quadrature error: the lot is evaluated at ``order`` and at ``order -
1`` nodes per direction, the values at ``order`` are returned and the
absolute differences of the probabilities of acceptance and of accepting and
conforming and of the two risks between the two orders are reported as
``quadrature_error_*``. A difference between two orders estimates the error of
the lower order; it is a heuristic indication of the error of the returned
value, which is expected to be smaller, and it can be small by accident (two
orders can agree where both are wrong). (2) The lattice error: the first-order
propagated standard errors of [EQ-MEAS-CONF-131] of each node are averaged
with the quadrature weights, ``E = sum_nodes w_node E_node`` (derived here:
this weighted sum equals the standard deviation of the weighted sum of the node
probabilities if the node errors are perfectly correlated and bounds it
otherwise, by the triangle inequality; the lattice shifts are the same at every
node, so the node errors are strongly correlated and they are not combined in
quadrature). The reported lattice errors are those of the returned order. The
probability of conformity is the same at every node and its lattice error is
that of one node. The risks are differences of probabilities, so their errors
are sums, as in [EQ-MEAS-CONF-131].

*What was read, what is classical.* No source was read for this module.
Classical and not read: the pivoted Cholesky factorisation, the Gauss-Hermite
rule (the repository's own routine is used), the normal law of ``F z`` and the
independence of the pairs given ``u``. The conformity definitions follow JCGM
106 as cited by the neighbouring modules.

*What the tests check* (``tests/test_risk_conformity_polytope_lot_shared.py``).
``Sigma_u = 0`` equals :func:`uncertis.engineering.risk.polytope_lot_risks` field by
field. One component with interval regions agrees with
:func:`uncertis.engineering.risk.lot_risks_common_error` for normal laws within the
reported quadrature and lattice errors. Boxes rotated by an orthogonal matrix
with ``Sigma_u`` rotated with them in two components agree with an
independent calculation written in the test from one-dimensional normal terms
and its own quadrature. A seeded simulation of whole lots with a shared error
agrees within four Monte Carlo standard errors. The quadrature error estimate
is compared with the difference to a much higher order, and the unshared
(variance added) approximation is shown to differ. Refusals are tested for an
asymmetric or not positive semidefinite ``Sigma_u``, a wrong size, ``nan`` or
infinite entries, an order out of range, a rank above 3, groups of unlike
dimension and too many nodes. Nothing here is verified against a published
table.

References:
    [EQ-MEAS-CONF-140], [EQ-MEAS-CONF-141], [EQ-MEAS-CONF-131],
    [EQ-MEAS-CONF-082], [REF-JCGM-106-2012, Sections 9.5.2 to 9.5.4].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.engineering.risk.regions.polyhedron import (
    Polyhedron,
    polyhedron_global_risks,
)
from uncertis.engineering.risk.regions.polytope_lot import (
    PolytopeLotItem,
    _groups,
    _lot_probability,
    polytope_lot_risks,
)
from uncertis.numerics.linalg import symmetrize
from uncertis.uq.modeling import gauss_hermite

__all__ = [
    "SharedErrorPolytopeLotRisks",
    "polytope_lot_risks_shared_error",
]

Mat = tuple[tuple[float, ...], ...]

_RANK_TOLERANCE = 1e-12
_MAX_RANK = 3
_MAX_ORDER = 30
_MAX_CALLS = 1000


@dataclass(frozen=True)
class SharedErrorPolytopeLotRisks:
    """Global risks of a lot of polytope items whose readings share an error.

    Args:
        consumer_risk: ``P(accept lot and not all items conform)``.
        producer_risk: ``P(reject lot and all items conform)``.
        probability_accept: ``P(every reading in its acceptance polytope)``.
        probability_all_conforming: ``P(every true value conforms)``.
        accept_and_all_conforming: ``P(accept lot and all conform)``.
        conditional_consumer_risk: ``consumer_risk / probability_accept``
            (``nan`` when the lot is never accepted).
        error_accept: Lattice error of ``probability_accept``, the quadrature
            average of the first-order errors of the nodes.
        error_conform: Lattice error of ``probability_all_conforming``.
        error_joint: Lattice error of ``accept_and_all_conforming``.
        error_consumer: ``error_accept + error_joint``.
        error_producer: ``error_conform + error_joint``.
        quadrature_error_accept: Absolute difference of
            ``probability_accept`` between ``order`` and ``order - 1`` nodes
            per direction (zero when the rank is zero).
        quadrature_error_joint: The same for ``accept_and_all_conforming``.
        quadrature_error_consumer: The same for ``consumer_risk``.
        quadrature_error_producer: The same for ``producer_risk``.
        order: Gauss-Hermite nodes per direction of the returned values
            (0 when the rank of ``Sigma_u`` is zero).
        rank: Rank of ``Sigma_u`` at the threshold of the module.
        nodes: Number of quadrature nodes of the returned values (1 when the
            rank is zero).
        items: Number of items of the lot.
        groups: Number of groups.

    A quadrature error is the difference between two orders and a lattice
    error is a first-order standard error; neither is a bound. The risks are
    not clamped at zero.

    References:
        [EQ-MEAS-CONF-140], [EQ-MEAS-CONF-141].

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
    quadrature_error_joint: float
    quadrature_error_consumer: float
    quadrature_error_producer: float
    order: int
    rank: int
    nodes: int
    items: int
    groups: int


@_equation("EQ-MEAS-CONF-140")
def _factor(matrix: Sequence[Sequence[float]], size: int) -> list[list[float]]:
    """Return a factor ``F`` with ``Sigma_u = F F'`` and ``r`` columns.

    Args:
        matrix: Candidate covariance of the shared error.
        size: Required order ``k``.

    Returns:
        The columns of ``F`` (each of length ``size``), one per pivot; an empty
        list for the zero matrix.

    Raises:
        ValueError: If the matrix is not ``size`` by ``size`` with finite
            entries, is not symmetric (to ``1e-12`` times its largest absolute
            entry) or is not positive semidefinite at the threshold of the
            module.

    References:
        [EQ-MEAS-CONF-140]. No mathematical equation of the registry is
        evaluated.

    """
    if (
        not isinstance(matrix, Sequence)
        or isinstance(matrix, (str, bytes))
        or len(matrix) != size
        or any(
            not isinstance(r, Sequence) or isinstance(r, (str, bytes)) or len(r) != size
            for r in matrix
        )
    ):
        raise ValueError(f"error_covariance_shared must be a {size} by {size} matrix")
    rows: list[list[float]] = []
    for row in matrix:
        values: list[float] = []
        for v in row:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError("error_covariance_shared must hold real numbers")
            try:
                x = float(v)
            except OverflowError:
                raise ValueError("error_covariance_shared must be finite") from None
            if not math.isfinite(x):
                raise ValueError("error_covariance_shared must be finite")
            values.append(x)
        rows.append(values)
    # work on the matrix divided by its largest absolute entry, so that the
    # symmetry test is relative to the scale of the matrix and an entry near
    # the largest float cannot overflow in the averaging
    big = max(abs(v) for row in rows for v in row)
    if big == 0.0:
        return []
    sym = symmetrize(
        [[v / big for v in row] for row in rows], name="error_covariance_shared"
    )
    work = [list(r) for r in sym]
    scale = max(abs(work[i][i]) for i in range(size))
    if scale == 0.0:
        raise ValueError("error_covariance_shared must be positive semidefinite")
    tol = _RANK_TOLERANCE * scale
    columns: list[list[float]] = []
    for _ in range(size):
        pivot = max(range(size), key=lambda i: work[i][i])
        d = work[pivot][pivot]
        if d <= tol:
            break
        root = math.sqrt(d)
        col = [work[i][pivot] / root for i in range(size)]
        for i in range(size):
            for j in range(size):
                work[i][j] -= col[i] * col[j]
        columns.append(col)
    if max(abs(v) for r in work for v in r) > tol:
        raise ValueError("error_covariance_shared must be positive semidefinite")
    root_big = math.sqrt(big)
    return [[v * root_big for v in col] for col in columns]


@_equation("EQ-MEAS-CONF-141")
@_equation("EQ-MOD-GH-001")
def _nodes(
    columns: Sequence[Sequence[float]], order: int
) -> list[tuple[float, tuple[float, ...]]]:
    """Return the weights and shifts ``u = F z`` of the tensor rule.

    Args:
        columns: Columns of the factor ``F``.
        order: Gauss-Hermite nodes per direction.

    Returns:
        One ``(weight, u)`` pair per node of the tensor rule.

    References:
        [EQ-MEAS-CONF-141]. No mathematical equation of the registry is
        evaluated beyond the nodes of the rule of [EQ-MOD-GH-001].

    """
    z, w = gauss_hermite(order)
    size = len(columns[0])
    out: list[tuple[float, tuple[float, ...]]] = []
    for index in itertools.product(range(order), repeat=len(columns)):
        weight = 1.0
        for i in index:
            weight *= w[i]
        shift = tuple(
            math.fsum(z[i] * col[a] for i, col in zip(index, columns, strict=True))
            for a in range(size)
        )
        out.append((weight, shift))
    return out


@_equation("EQ-MEAS-CONF-140")
def _moved(region: Polyhedron, shift: Sequence[float]) -> Polyhedron:
    """Return the polytope ``{x : A x <= c - A u}``, the region moved by ``-u``.

    Args:
        region: The acceptance polytope.
        shift: The shared error ``u``.

    Returns:
        The moved polytope.

    Raises:
        ValueError: If an offset is not finite.

    References:
        [EQ-MEAS-CONF-140].

    """
    offsets = tuple(
        b - math.fsum(a * s for a, s in zip(row, shift, strict=True))
        for row, b in zip(region.normals, region.offsets, strict=True)
    )
    return Polyhedron(region.normals, offsets)


@_equation("EQ-MEAS-CONF-131")
@_equation("EQ-MEAS-CONF-140")
@_equation("EQ-MEAS-CONF-141")
def _evaluate(
    groups: Sequence[PolytopeLotItem],
    nodes: Sequence[tuple[float, tuple[float, ...]]],
    lattice_points: int,
    lattice_copies: int,
) -> dict[str, float]:
    """Return the quadrature averages of the lot probabilities and errors.

    Args:
        groups: The groups of the lot.
        nodes: Weights and shared-error values of the quadrature rule.
        lattice_points: Lattice points per copy.
        lattice_copies: Number of shifted copies.

    Returns:
        The probabilities ``acc``, ``joint`` and ``conf`` and their lattice
        errors ``e_acc``, ``e_joint`` and ``e_conf``.

    References:
        [EQ-MEAS-CONF-140], [EQ-MEAS-CONF-141], [EQ-MEAS-CONF-131].

    """
    counts = [g.count for g in groups]
    acc = joint = e_acc = e_joint = 0.0
    conf = e_conf = 0.0
    for position, (weight, shift) in enumerate(nodes):
        singles = [
            polyhedron_global_risks(
                g.tolerance,
                _moved(g.acceptance, shift),
                g.prior_mean,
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
        p, e = _lot_probability([r.probability_accept for r in singles], counts, ea)
        acc += weight * p
        e_acc += weight * e
        p, e = _lot_probability([r.accept_and_conform for r in singles], counts, ej)
        joint += weight * p
        e_joint += weight * e
        if position == 0:
            ec = [
                math.sqrt(max(r.error_producer**2 - r.error_joint**2, 0.0))
                for r in singles
            ]
            conf, e_conf = _lot_probability(
                [r.probability_conform for r in singles], counts, ec
            )
    return {
        "acc": acc,
        "joint": joint,
        "conf": conf,
        "e_acc": e_acc,
        "e_joint": e_joint,
        "e_conf": e_conf,
    }


@_equation("EQ-MEAS-CONF-082")
@_equation("EQ-MEAS-CONF-131")
@_equation("EQ-MEAS-CONF-140")
@_equation("EQ-MEAS-CONF-141")
@_source(
    "REF-JCGM-106-2012",
    where="Section 9.5.2.2, Eqs. (17)-(18)",
    review="equation_read",
    relation="background",
    note=(
        "The source gives the global events; the common-error polytope model "
        "extends them."
    ),
)
@_scientific_method(
    "uncertis.polytope_lot_risks_shared_error",
    operation="engineering.risk.lot_conformance_risks",
)
def polytope_lot_risks_shared_error(
    items: Sequence[PolytopeLotItem],
    error_covariance_shared: Sequence[Sequence[float]],
    *,
    order: int = 5,
    lattice_points: int = 4093,
    lattice_copies: int = 8,
) -> SharedErrorPolytopeLotRisks:
    """Return a lot's risks when every reading carries the same normal error.

    Every reading is ``y_i = q_i + e_i + u`` with a shared error ``u ~ N(0,
    Sigma_u)``. Given ``u`` the items are independent and the acceptance
    polytope is moved by ``-u``; ``P(accept) = E_u[prod_j pa_j(u)^(n_j)]``,
    ``P(accept and conform) = E_u[prod_j pj_j(u)^(n_j)]`` and ``P(conform) =
    prod_j pc_j^(n_j)``, and the risks are differences [EQ-MEAS-CONF-140].
    The expectation is evaluated by a tensor Gauss-Hermite rule in the whitened
    shared error, each node by :func:`uncertis.engineering.risk.polyhedron_global_risks`
    for each group, and the rule is evaluated at ``order`` and ``order - 1``
    nodes per direction to report a difference between the two orders
    [EQ-MEAS-CONF-141]. For ``error_covariance_shared = 0`` the result is that
    of :func:`uncertis.engineering.risk.polytope_lot_risks`.

    Args:
        items: Groups of identical items
        (:class:`uncertis.engineering.risk.PolytopeLotItem`)
            of one dimension ``k``; the items of a group are independent of
            one another given the shared error.
        error_covariance_shared: Symmetric positive semidefinite ``k`` by
            ``k`` covariance ``Sigma_u`` of the shared error; its rank must
            be at most 3.
        order: Gauss-Hermite nodes per direction, 2 to 30; the lower order
            used for the quadrature error is ``order - 1``.
        lattice_points: Lattice points per copy, 4093 or 16381.
        lattice_copies: Number of shifted copies, at least 2.

    Returns:
        The lot risks, the probabilities they are built from, the lattice
        errors and the quadrature errors.

    Raises:
        ValueError: If ``items`` is empty or holds a wrong entry, the groups
            differ in dimension, ``error_covariance_shared`` is not a finite
            symmetric positive semidefinite ``k`` by ``k`` matrix of rank at
            most 3, ``order`` is out of range, the rule would need more than
            1000 single-item calls (groups times nodes), or a lattice
            parameter is out of range.

    References:
        [EQ-MEAS-CONF-140], [EQ-MEAS-CONF-141], [EQ-MEAS-CONF-131],
        [EQ-MEAS-CONF-082], [REF-JCGM-106-2012, Sections 9.5.2 to 9.5.4].

    """
    groups = _groups(items)
    size = groups[0].tolerance.dimension
    if any(g.tolerance.dimension != size for g in groups):
        raise ValueError("every group must have the dimension of the shared error")
    if isinstance(order, bool) or not isinstance(order, int):
        raise ValueError("order must be an integer")
    if not 2 <= order <= _MAX_ORDER:
        raise ValueError(f"order must lie between 2 and {_MAX_ORDER}")
    columns = _factor(error_covariance_shared, size)
    rank = len(columns)
    if rank > _MAX_RANK:
        raise ValueError(
            f"the shared error must have rank at most {_MAX_RANK}: a tensor rule "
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
        base = polytope_lot_risks(
            groups, lattice_points=lattice_points, lattice_copies=lattice_copies
        )
        return SharedErrorPolytopeLotRisks(
            base.consumer_risk,
            base.producer_risk,
            base.probability_accept,
            base.probability_all_conforming,
            base.accept_and_all_conforming,
            base.conditional_consumer_risk,
            base.error_accept,
            base.error_conform,
            base.error_joint,
            base.error_consumer,
            base.error_producer,
            0.0,
            0.0,
            0.0,
            0.0,
            0,
            0,
            1,
            base.items,
            base.groups,
        )
    high = _evaluate(groups, _nodes(columns, order), lattice_points, lattice_copies)
    low = _evaluate(groups, _nodes(columns, order - 1), lattice_points, lattice_copies)
    p_acc, p_joint, p_conf = high["acc"], high["joint"], high["conf"]
    consumer = p_acc - p_joint
    producer = p_conf - p_joint
    return SharedErrorPolytopeLotRisks(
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
        abs(p_joint - low["joint"]),
        abs(consumer - (low["acc"] - low["joint"])),
        abs(producer - (low["conf"] - low["joint"])),
        order,
        rank,
        order**rank,
        sum(g.count for g in groups),
        len(groups),
    )
