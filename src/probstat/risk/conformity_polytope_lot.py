"""Lot risks of polytope tolerance and acceptance regions of independent items.

A lot is a set of items. Item ``i`` has a true value ``q_i ~ N(mu_i, Sigma_q_i)``
in ``R^k`` and is read as ``y_i = q_i + e_i`` with ``e_i ~ N(0, Sigma_e_i)``
independent of ``q_i``; the components of one item may be correlated through
``Sigma_q_i`` and ``Sigma_e_i`` in any way. Item ``i`` conforms when ``q_i``
lies in its tolerance polytope ``T_i = {x : A x <= c}`` and is accepted when
``y_i`` lies in its acceptance polytope ``A_i`` (both
:class:`probstat.risk.Polyhedron`, any number of linear inequalities in any
number of components). The lot is accepted when every item is accepted and
conforms when every item conforms. The module extends the single-item risks of
:mod:`probstat.risk.conformity_polyhedron` to lots, the way
:mod:`probstat.risk.conformity_ellipsoid_lot` does for ellipsoids and
:mod:`probstat.risk.conformity_lot` for boxes (derived here).

*Correlation across items.* Only items that are independent of one another are
supported: the pairs ``(q_i, e_i)`` of different items are independent. A
process correlation between items (a shared batch effect) or a shared
calibration error across items is not supported and no function here detects
it; with such a dependence the products below are wrong.

*What is derived here.* With independent items the events ``{y_i in A_i}``,
``{q_i in T_i}`` and ``{y_i in A_i, q_i in T_i}`` are independent across ``i``,
so with ``pa_i = P(y_i in A_i)``, ``pc_i = P(q_i in T_i)`` and ``pj_i =
P(y_i in A_i and q_i in T_i)`` of the single item [EQ-MEAS-CONF-082],

``P(accept) = prod pa_i``, ``P(conform) = prod pc_i``,
``P(accept and conform) = prod pj_i``

and the lot's consumer's risk ``P(accept and not all conform) = P(accept) -
P(accept and conform)`` and producer's risk ``P(reject and all conform) =
P(conform) - P(accept and conform)`` follow [EQ-MEAS-CONF-130]. Inclusion and
exclusion is not needed for independent items. Items of one specification are
given once with a count, so a lot of ``n`` identical items costs one
single-item evaluation. The single-item probabilities are those of
:func:`probstat.risk.polyhedron_global_risks` (separation of variables along
the Cholesky factor, a shifted Korobov lattice over the first ``k - 1`` levels
and the last level exact, [EQ-MEAS-CONF-080]); nothing about them is new here.
That routine gives each probability with the standard error of its shifted
lattice copies, which is a statistical estimate and not a bound. Because
every probability is at most one, the error of a product is at most the sum
of the errors of its factors (telescoping), so ``sum n_j e_j`` over the groups
propagates the single-item standard errors to the lot probabilities, and the
two risks, which are differences, carry the sum of the two errors involved
[EQ-MEAS-CONF-131]. The result is a propagated standard error and not a
bound; the tests use a multiple of it to cover the measured difference to a
finer lattice. A risk below that error is not resolved.

*Regions.* The probability of a polytope under a normal law does not need
the polytope to be bounded, so an unbounded tolerance or acceptance region (a
half space, a slab, a wedge) is allowed and a half space is checked against its
closed form. What is refused is a region without an interior: every region is
checked by Fourier-Motzkin elimination of its inequalities (classical, not
read) and an empty set or a set with an empty interior, whose probability is
zero, is refused when the group is built. The elimination can multiply the
number of inequalities, so a region whose elimination exceeds
:data:`MAX_ELIMINATION_ROWS` inequalities is refused as too large to check.
A region is a convex polytope; a non-convex region is not provided.

*What the tests check.* ``tests/test_risk_conformity_polytope_lot.py`` compares
a lot of boxes with the lot of scalar items of
:func:`probstat.risk.lot_global_risks` (``n`` items of two components as ``2n``
scalar items, with and without a correlation between the two components), a
lot of one item with :func:`probstat.risk.polyhedron_global_risks`, the
independence products with the powers of single-item results, a half space
with its closed form, a two-dimensional triangle with a seeded simulation of
whole lots within four Monte Carlo standard errors, the propagated error with
the difference to a lattice of four times the points, the invariance of the
risks to the unit of length and the refusals. Nothing here is verified
against a published table.

References:
    [EQ-MEAS-CONF-130], [EQ-MEAS-CONF-131], [EQ-MEAS-CONF-082],
    [EQ-MEAS-CONF-080], [REF-JCGM-106-2012, Sections 9.5.2 to 9.5.4].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .conformity_ellipsoid import _spd, _vector
from .conformity_polyhedron import Polyhedron, polyhedron_global_risks

__all__ = [
    "MAX_ELIMINATION_ROWS",
    "PolytopeLotItem",
    "PolytopeLotRisks",
    "polytope_lot_risks",
]

Vec = tuple[float, ...]
Mat = tuple[tuple[float, ...], ...]

MAX_ELIMINATION_ROWS = 20_000
"""Largest number of inequalities the emptiness check may hold at once."""

_ZERO_ROW = 1e-12
_INTERIOR = 1e-12


def _has_interior(region: Polyhedron) -> bool:
    """Return whether a polytope has an interior, by Fourier-Motzkin elimination.

    The normals are scaled to unit length; the components are eliminated one
    at a time, every inequality with a positive coefficient of the component
    being added to every one with a negative coefficient after division by
    the absolute coefficients, so that the component cancels. What remains
    is a set of inequalities ``0 <= b``, which has a solution with all
    inequalities strict exactly when every ``b`` exceeds zero; a ``b`` not
    above ``1e-12 (1 + max |offset|)`` is counted as zero.

    Args:
        region: The polytope.

    Returns:
        ``True`` when the polytope has a non-empty interior.

    Raises:
        ValueError: If the elimination holds more than
            :data:`MAX_ELIMINATION_ROWS` inequalities.

    References:
        [EQ-MEAS-CONF-130]. No mathematical equation of the registry is
        evaluated beyond the elimination (classical, not read).

    """
    k = region.dimension
    rows: list[tuple[list[float], float]] = []
    for normal, b in zip(region.normals, region.offsets, strict=True):
        norm = math.sqrt(math.fsum(v * v for v in normal))
        rows.append(([v / norm for v in normal], b / norm))
    scale = 1.0 + max(abs(b) for _, b in rows)
    for j in range(k):
        plus = [r for r in rows if r[0][j] > _ZERO_ROW]
        minus = [r for r in rows if r[0][j] < -_ZERO_ROW]
        rest = [r for r in rows if abs(r[0][j]) <= _ZERO_ROW]
        if len(plus) * len(minus) + len(rest) > MAX_ELIMINATION_ROWS:
            raise ValueError(
                "too many inequalities to check that a region has an interior; "
                "remove redundant inequalities"
            )
        rows = rest
        for ap, bp in plus:
            for am, bm in minus:
                wp, wm = -am[j], ap[j]
                coef = [wp * x + wm * y for x, y in zip(ap, am, strict=True)]
                coef[j] = 0.0
                b = wp * bp + wm * bm
                norm = math.sqrt(math.fsum(v * v for v in coef))
                if norm > _ZERO_ROW:
                    coef = [v / norm for v in coef]
                    b /= norm
                rows.append((coef, b))
    return all(b > _INTERIOR * scale for _, b in rows)


@dataclass(frozen=True)
class PolytopeLotItem:
    """A group of identical, mutually independent items of a lot.

    Args:
        tolerance: Tolerance polytope ``T`` of the true value.
        acceptance: Acceptance polytope ``A`` of the reading, of the same
            dimension as ``tolerance``.
        prior_mean: Mean ``mu`` of the true values.
        prior_covariance: Covariance ``Sigma_q`` of a true value (between the
            components of one item).
        error_covariance: Covariance ``Sigma_e`` of a reading error (between
            the components of one item).
        count: Number of items of this specification, at least 1; the items
            are independent of one another.

    Raises:
        ValueError: If a region is not a :class:`probstat.risk.Polyhedron` or
            has no interior, a size disagrees, a covariance is not symmetric
            positive definite or ``count`` is not an integer of at least 1.

    References:
        [EQ-MEAS-CONF-130].

    """

    tolerance: Polyhedron
    acceptance: Polyhedron
    prior_mean: Vec
    prior_covariance: Mat
    error_covariance: Mat
    count: int = 1

    def __post_init__(self) -> None:
        """Validate and normalise the fields.

        Raises:
            ValueError: If a field is invalid.

        References:
            [EQ-MEAS-CONF-130]. No mathematical equation is evaluated.

        """
        if not isinstance(self.tolerance, Polyhedron) or not isinstance(
            self.acceptance, Polyhedron
        ):
            raise ValueError("tolerance and acceptance must be Polyhedron objects")
        k = self.tolerance.dimension
        if self.acceptance.dimension != k:
            raise ValueError("tolerance and acceptance must have one dimension")
        if not _has_interior(self.tolerance):
            raise ValueError("the tolerance polytope is empty or has no interior")
        if not _has_interior(self.acceptance):
            raise ValueError("the acceptance polytope is empty or has no interior")
        object.__setattr__(
            self, "prior_mean", _vector(self.prior_mean, "prior_mean", k)
        )
        object.__setattr__(
            self,
            "prior_covariance",
            _spd(self.prior_covariance, "prior_covariance", k),
        )
        object.__setattr__(
            self,
            "error_covariance",
            _spd(self.error_covariance, "error_covariance", k),
        )
        if (
            isinstance(self.count, bool)
            or not isinstance(self.count, int)
            or self.count < 1
        ):
            raise ValueError("count must be an integer of at least 1")


@dataclass(frozen=True)
class PolytopeLotRisks:
    """Global risks of accepting a lot only when every item is accepted.

    Args:
        consumer_risk: ``P(accept lot and not all items conform)``.
        producer_risk: ``P(reject lot and all items conform)``.
        probability_accept: ``P(every reading in its acceptance polytope)``.
        probability_all_conforming: ``P(every true value conforms)``.
        accept_and_all_conforming: ``P(accept lot and all conform)``.
        conditional_consumer_risk: ``consumer_risk / probability_accept``
            (``nan`` when the lot is never accepted).
        error_accept: ``sum n_j e_j`` of the standard errors of the
            single-item acceptance probabilities, propagated to
            ``probability_accept``.
        error_conform: The same for ``probability_all_conforming``.
        error_joint: The same for ``accept_and_all_conforming``.
        error_consumer: ``error_accept + error_joint``, propagated to
            ``consumer_risk``.
        error_producer: ``error_conform + error_joint``, propagated to
            ``producer_risk``.
        items: Number of items of the lot.
        groups: Number of groups.

    A propagated standard error is a statistical estimate and not a bound.
    The risks are not clamped at zero, so a risk below the error can be
    slightly negative.

    References:
        [EQ-MEAS-CONF-130], [EQ-MEAS-CONF-131].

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
    items: int
    groups: int


def _groups(items: Sequence[PolytopeLotItem]) -> tuple[PolytopeLotItem, ...]:
    """Validate the groups of a lot.

    Args:
        items: Candidate groups.

    Returns:
        The groups as a tuple.

    Raises:
        ValueError: If there is no group or an entry is not a group.

    References:
        [EQ-MEAS-CONF-130]. No mathematical equation is evaluated.

    """
    groups = tuple(items)
    if not groups:
        raise ValueError("a lot needs at least one item")
    if any(not isinstance(g, PolytopeLotItem) for g in groups):
        raise ValueError("every entry of items must be a PolytopeLotItem")
    return groups


def polytope_lot_risks(
    items: Sequence[PolytopeLotItem],
    *,
    lattice_points: int = 4093,
    lattice_copies: int = 8,
) -> PolytopeLotRisks:
    """Return the lot's consumer's and producer's risks for polytope regions.

    For each group the single-item probabilities ``pa``, ``pc`` and ``pj``
    come from :func:`probstat.risk.polyhedron_global_risks`; with independent
    items ``P(accept) = prod pa^n``, ``P(conform) = prod pc^n`` and
    ``P(accept and conform) = prod pj^n``, the consumer's risk is
    ``P(accept) - P(accept and conform)`` and the producer's ``P(conform) -
    P(accept and conform)`` [EQ-MEAS-CONF-130]. The standard errors of the
    single-item probabilities, recovered from the two errors that routine
    reports per risk (``e_accept = sqrt(e_consumer^2 - e_joint^2)``, the
    same for the conformance probability), are propagated by
    ``sum n_j e_j`` [EQ-MEAS-CONF-131]. A group of a single item gives
    the risks of the single-item routine unchanged.

    Args:
        items: Groups of identical independent items; the groups are
            independent of one another and may differ in dimension.
        lattice_points: Lattice points per copy, 4093 or 16381.
        lattice_copies: Number of shifted copies, at least 2.

    Returns:
        The lot risks, the probabilities they are built from and the
        propagated standard errors.

    Raises:
        ValueError: If ``items`` is empty or holds a wrong entry or a rule
            parameter is out of range.

    References:
        [EQ-MEAS-CONF-130], [EQ-MEAS-CONF-131], [EQ-MEAS-CONF-082],
        [REF-JCGM-106-2012, Sections 9.5.2 to 9.5.4].

    """
    groups = _groups(items)
    p_acc = p_conf = p_joint = 1.0
    e_acc = e_conf = e_joint = 0.0
    for g in groups:
        r = polyhedron_global_risks(
            g.tolerance,
            g.acceptance,
            g.prior_mean,
            g.prior_covariance,
            g.error_covariance,
            lattice_points=lattice_points,
            lattice_copies=lattice_copies,
        )
        p_acc *= r.probability_accept**g.count
        p_conf *= r.probability_conform**g.count
        p_joint *= r.accept_and_conform**g.count
        e_acc += g.count * math.sqrt(max(r.error_consumer**2 - r.error_joint**2, 0.0))
        e_conf += g.count * math.sqrt(max(r.error_producer**2 - r.error_joint**2, 0.0))
        e_joint += g.count * r.error_joint
    return PolytopeLotRisks(
        p_acc - p_joint,
        p_conf - p_joint,
        p_acc,
        p_conf,
        p_joint,
        (p_acc - p_joint) / p_acc if p_acc > 0.0 else math.nan,
        e_acc,
        e_conf,
        e_joint,
        e_acc + e_joint,
        e_conf + e_joint,
        sum(g.count for g in groups),
        len(groups),
    )
