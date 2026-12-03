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
lattice copies, which is a statistical estimate and not a bound. The lot
probability ``P = prod p_j^(n_j)`` has the first-order (delta-method) error
``sum_j n_j p_j^(n_j - 1) prod_(i != j) p_i^(n_i) e_j`` (derived here), the
derivative of ``P`` with respect to ``p_j`` times the single-item error
``e_j``; for a lot of many items this is far below ``sum n_j e_j``, which
ignores the factor ``P / p_j``. The two risks are differences of such
probabilities, and the error of a difference is taken as the sum of the two
errors involved (the lattice errors of ``P(accept)`` and ``P(accept and
conform)`` are not independent) [EQ-MEAS-CONF-131]. The result is a first-order
standard error and not a bound: it is a linearisation, valid while
``n_j e_j`` is small against ``p_j``, and the tests compare it with the
difference to a finer lattice. A risk well below its error is not resolved.

*Regions.* The probability of a polytope under a normal law does not need
the polytope to be bounded, so an unbounded tolerance or acceptance region (a
half space, a slab, a wedge) is allowed and a half space is checked against its
closed form. What is refused is a region without an interior, whose probability
is zero: when the group is built, every region is tested by the Chebyshev-ball
linear program (derived here): with unit normals ``u_i`` and offsets
``beta_i = c_i / |a_i|`` maximise ``t`` subject to ``u_i . x + t <= beta_i``,
``x`` free and ``t`` at most ``M``, ``M = 1 + max |beta_i|``; the region has a
non-empty interior exactly when the optimum exceeds ``1e-12 M`` (the radius of
the largest ball inside it; the threshold is relative to the largest length of
the problem, and a region whose inscribed radius is below it is treated as
empty). The program is solved by a dense simplex method with Bland's rule
(classical, not read) after the shift ``s = t + M``, which makes the origin
feasible, so no first phase is needed; the number of faces is not limited by
the method. A region is a convex polytope; a non-convex region is not
provided.

*What the tests check.* ``tests/test_risk_conformity_polytope_lot.py`` compares
a lot of boxes with the lot of scalar items of
:func:`probstat.risk.lot_global_risks` (``n`` items of two components as ``2n``
scalar items, with and without a correlation between the two components), a
lot of one item with :func:`probstat.risk.polyhedron_global_risks`, the
independence bookkeeping of unlike groups, a half space with its closed form,
rotated boxes in two and three components with exact products of
one-dimensional normal terms, a two-dimensional triangle with a seeded
simulation of whole lots within four Monte Carlo standard errors, the
propagated error with the difference to a lattice of four times the points and
with its first-order formula, the interior test against Fourier-Motzkin
elimination, polytopes with 20 and 12 faces and badly scaled normals, the
invariance of the risks to the unit of length and the refusals. Nothing here is verified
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
    "PolytopeLotItem",
    "PolytopeLotRisks",
    "polytope_lot_risks",
]

Vec = tuple[float, ...]
Mat = tuple[tuple[float, ...], ...]

_TOLERANCE = 1e-12
_PIVOT = 1e-12


def _chebyshev_radius(region: Polyhedron) -> float:
    """Return the radius of the largest ball inside a polytope, relative.

    Maximises ``t`` subject to ``u_i . x + t <= beta_i`` (unit normals
    ``u_i``, ``beta_i = c_i / |a_i|``), with ``t`` at most ``M = 1 + max
    |beta_i|``, by a dense simplex method with Bland's rule on the shifted
    variable ``s = t + M`` and ``x = x_plus - x_minus`` (all variables
    non-negative); every right-hand side ``beta_i + M`` is then at least one
    and the slack basis is feasible.

    Args:
        region: The polytope.

    Returns:
        ``t_star / M``: the inscribed radius relative to the largest length
        ``M`` of the problem (zero or negative for an empty set).

    Raises:
        ValueError: If a normal is too small to scale its offset or the
            simplex method does not finish.

    References:
        [EQ-MEAS-CONF-130]. No mathematical equation of the registry is
        evaluated beyond the linear program (classical, not read).

    """
    k = region.dimension
    units: list[list[float]] = []
    betas: list[float] = []
    for normal, b in zip(region.normals, region.offsets, strict=True):
        norm = math.hypot(*normal)
        beta = b / norm
        if not math.isfinite(beta):
            raise ValueError("a normal is too small to scale its offset")
        units.append([v / norm for v in normal])
        betas.append(beta)
    big = 1.0 + max(abs(x) for x in betas)
    cons = [[*u, *(-v for v in u), 1.0] for u in units]
    cons.append([0.0] * (2 * k) + [1.0])
    rhs = [x + big for x in betas] + [2.0 * big]
    m, nv = len(cons), 2 * k + 1
    tab = [
        row + [1.0 if j == i else 0.0 for j in range(m)] + [rhs[i]]
        for i, row in enumerate(cons)
    ]
    obj = [0.0] * (2 * k) + [-1.0] + [0.0] * (m + 1)
    basis = [nv + i for i in range(m)]
    for _ in range(50_000):
        enter = next((j for j in range(nv + m) if obj[j] < -_PIVOT), -1)
        if enter < 0:
            return (obj[-1] - big) / big
        leave = -1
        best = math.inf
        for i in range(m):
            if tab[i][enter] > _PIVOT:
                ratio = tab[i][-1] / tab[i][enter]
                if (
                    leave < 0
                    or ratio < best - 1e-15 * (1.0 + best)
                    or (
                        abs(ratio - best) <= 1e-15 * (1.0 + best)
                        and basis[i] < basis[leave]
                    )
                ):
                    best, leave = ratio, i
        if leave < 0:
            raise ValueError("the interior check found an unbounded program")
        piv = tab[leave][enter]
        tab[leave] = [v / piv for v in tab[leave]]
        for i in range(m):
            if i != leave and tab[i][enter] != 0.0:
                f = tab[i][enter]
                tab[i] = [v - f * w for v, w in zip(tab[i], tab[leave], strict=True)]
        f = obj[enter]
        obj = [v - f * w for v, w in zip(obj, tab[leave], strict=True)]
        basis[leave] = enter
    raise ValueError("the interior check did not finish")


def _has_interior(region: Polyhedron) -> bool:
    """Return whether a polytope has an interior, by a linear program.

    Args:
        region: The polytope.

    Returns:
        ``True`` when the inscribed radius exceeds ``1e-12`` times the largest
        length of the problem.

    Raises:
        ValueError: If the linear program cannot be formed or solved.

    References:
        [EQ-MEAS-CONF-130]. No mathematical equation of the registry is
        evaluated beyond the linear program (classical, not read).

    """
    return _chebyshev_radius(region) > _TOLERANCE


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
        error_accept: First-order error of ``probability_accept``,
            ``sum_j n_j p_j^(n_j - 1) prod_(i != j) p_i^(n_i) e_j`` with the
            standard errors ``e_j`` of the single-item acceptance
            probabilities.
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


def _lot_probability(
    probabilities: Sequence[float], counts: Sequence[int], errors: Sequence[float]
) -> tuple[float, float]:
    """Return a lot probability and its first-order error.

    Args:
        probabilities: Single-item probability of each group.
        counts: Number of items of each group.
        errors: Standard error of each single-item probability.

    Returns:
        ``P = prod p_j^n_j`` and ``sum_j n_j p_j^(n_j - 1) prod_(i != j)
        p_i^n_i e_j``, the derivative of ``P`` with respect to ``p_j`` times
        the error (no division by ``p_j``, so a zero probability is allowed).

    References:
        [EQ-MEAS-CONF-131].

    """
    total = 1.0
    for p, n in zip(probabilities, counts, strict=True):
        total *= p**n
    error = 0.0
    for j, (n, e) in enumerate(zip(counts, errors, strict=True)):
        weight = n * probabilities[j] ** (n - 1)
        for i, (p, m) in enumerate(zip(probabilities, counts, strict=True)):
            if i != j:
                weight *= p**m
        error += weight * e
    return total, error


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
    same for the conformance probability), are propagated to first order by
    ``sum_j n_j p_j^(n_j - 1) prod_(i != j) p_i^(n_i) e_j`` for each of the
    three probabilities, and the error of a risk is the sum of the errors of
    its two probabilities [EQ-MEAS-CONF-131]. A group of a single item gives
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
    singles = [
        polyhedron_global_risks(
            g.tolerance,
            g.acceptance,
            g.prior_mean,
            g.prior_covariance,
            g.error_covariance,
            lattice_points=lattice_points,
            lattice_copies=lattice_copies,
        )
        for g in groups
    ]
    counts = [g.count for g in groups]
    pa = [r.probability_accept for r in singles]
    pc = [r.probability_conform for r in singles]
    pj = [r.accept_and_conform for r in singles]
    ea = [math.sqrt(max(r.error_consumer**2 - r.error_joint**2, 0.0)) for r in singles]
    ec = [math.sqrt(max(r.error_producer**2 - r.error_joint**2, 0.0)) for r in singles]
    ej = [r.error_joint for r in singles]
    p_acc, e_acc = _lot_probability(pa, counts, ea)
    p_conf, e_conf = _lot_probability(pc, counts, ec)
    p_joint, e_joint = _lot_probability(pj, counts, ej)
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
