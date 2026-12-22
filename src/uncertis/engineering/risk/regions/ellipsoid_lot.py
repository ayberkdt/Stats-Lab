"""Lot risks and guard band of ellipsoidal tolerance and acceptance regions.

A lot is a set of items. Item ``i`` has a true value ``q_i ~ N(mu_i, Sigma_q_i)`` in
``R^k`` and is read as ``y_i = q_i + e_i`` with ``e_i ~ N(0, Sigma_e_i)`` independent of
``q_i``; the components of one item may be correlated through ``Sigma_q_i`` and
``Sigma_e_i`` in any way. Item ``i`` conforms when ``q_i`` lies in its tolerance
ellipsoid ``T_i`` and is accepted when ``y_i`` lies in its acceptance ellipsoid ``A_i``
(both :class:`uncertis.engineering.risk.Ellipsoid`). The lot is accepted when every item
is accepted and is conforming when every item conforms. The module extends the
single-item risks of
:mod:`uncertis.engineering.risk.regions.ellipsoid_global` to lots, the way
:mod:`uncertis.engineering.risk.lot.correlated` extends the box risks to lots (derived
here).

*Correlation across items.* Only items that are independent of one another are
supported: the pairs ``(q_i, e_i)`` of different items are independent. A
process correlation between items (a shared batch effect) or a shared
calibration error across items is not supported and no function here detects
it; with such a dependence the products below are wrong. The lot model of
:mod:`uncertis.engineering.risk.lot.correlated` handles an exchangeable correlation, but
only for boxes.

*What is derived here.* With independent items the events ``{y_i in A_i}``,
``{q_i in T_i}`` and ``{y_i in A_i, q_i in T_i}`` are independent across ``i``,
so with ``pa_i = P(y_i in A_i)``, ``pc_i = P(q_i in T_i)`` and ``pj_i =
P(y_i in A_i and q_i in T_i)`` of the single item
[EQ-MEAS-CONF-070],

``P(accept) = prod pa_i``, ``P(conform) = prod pc_i``,
``P(accept and conform) = prod pj_i``

and the lot's consumer's risk
``P(accept and not all conform) = P(accept) - P(accept and conform)`` and producer's
risk ``P(reject and all conform) = P(conform) - P(accept and conform)`` follow
[EQ-MEAS-CONF-110]. Items of one specification are given once with a count, so a lot of
``n`` identical items costs one single-item evaluation. The single-item quantities are
those of :func:`uncertis.engineering.risk.ellipsoid_global_risks`: the ellipsoid
probabilities are non-negative mixtures of chi-square distribution functions with a
bounded truncation error [EQ-MEAS-CONF-060] (classical, [REF-RUBEN-1962], not re-derived
here) and the joint probability is the polar cubature of [EQ-MEAS-CONF-070]; nothing
about them is new in this module. Because every probability is at most one, the error of
a product is at most the sum of the errors of its factors (telescoping), so the series
bounds of the items, weighted by their counts, bound the series error of both lot risks.

*Guard band.* The acceptance ellipsoids ``A_i(g)`` have their semi-axes
multiplied by a common factor ``g``. They grow with ``g``, so the event
"lot accepted and not all conform" grows with ``g`` and the consumer's risk
is non-decreasing in ``g``, from 0 at ``g -> 0`` to ``1 - P(conform)`` at
``g -> infinity``; the factor that meets a target is found by bracketing and
Brent's method [EQ-MEAS-CONF-111]. A target that is not below
``1 - P(conform)`` is refused before any search. A target close to that
ceiling needs regions much wider than the reading law, where a fixed-order
cubature is inaccurate and can overshoot the ceiling; the search then
evaluates the cubature indicator and refuses when it is large against the
target (it does not return a scale found on an inaccurate risk).

*What the tests check.* ``tests/test_risk_conformity_ellipsoid_lot.py``
compares the lot probabilities of circles and spheres with isotropic laws
against a noncentral chi-square law summed here as a Poisson mixture, the
lot risks with the powers of single-item results, with a seeded simulation of
whole lots for three configurations (one with correlated errors and one
with unlike items), with inscribed and circumscribed boxes evaluated by
:func:`uncertis.engineering.risk.lot_global_risks`, the monotone effect of shrinking the
acceptance ellipsoids, the guard band (after several halvings, for two groups
above one and for a target near the ceiling, where it must refuse) by
recomputing the risk at its scale with a finer cubature, the invariance of
the risks and of the scale to the unit of length and the refusals. Nothing
here is verified against a published table.

References:
    [EQ-MEAS-CONF-110], [EQ-MEAS-CONF-111], [EQ-MEAS-CONF-070],
    [EQ-MEAS-CONF-060], [REF-JCGM-106-2012, Sections 9.5.2 to 9.5.4],
    [REF-RUBEN-1962].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.engineering.risk.regions.ellipsoid import (
    Ellipsoid,
    _spd,
    _vector,
    ellipsoid_probability,
)
from uncertis.engineering.risk.regions.ellipsoid_global import (
    EllipsoidGlobalRisks,
    _check_orders,
    ellipsoid_global_risks,
    scale_ellipsoid,
)
from uncertis.numerics.optimize import brent_root

__all__ = [
    "EllipsoidLotGuardBand",
    "EllipsoidLotRisks",
    "LotEllipsoidItem",
    "ellipsoid_lot_guard_band",
    "ellipsoid_lot_risks",
]

Vec = tuple[float, ...]
Mat = tuple[tuple[float, ...], ...]
_MAX_DOUBLINGS = 40
_MAX_HALVINGS = 60
_ERROR_FRACTION = 0.1


@dataclass(frozen=True)
class LotEllipsoidItem:
    """A group of identical, mutually independent items of a lot.

    Args:
        tolerance: Tolerance ellipsoid ``T`` of the true value.
        acceptance: Acceptance ellipsoid ``A`` of the reading, of the same
            dimension as ``tolerance``.
        prior_mean: Mean ``mu`` of the true values.
        prior_covariance: Covariance ``Sigma_q`` of a true value (between the
            components of one item).
        error_covariance: Covariance ``Sigma_e`` of a reading error (between
            the components of one item).
        count: Number of items of this specification, at least 1; the items
            are independent of one another.

    Raises:
        ValueError: If a size disagrees, a covariance is not symmetric
            positive definite or ``count`` is not an integer of at least 1.

    References:
        [EQ-MEAS-CONF-110].

    """

    tolerance: Ellipsoid
    acceptance: Ellipsoid
    prior_mean: Vec
    prior_covariance: Mat
    error_covariance: Mat
    count: int = 1

    @_equation("EQ-MEAS-CONF-110")
    def __post_init__(self) -> None:
        """Validate and normalise the fields.

        Raises:
            ValueError: If a field is invalid.

        References:
            [EQ-MEAS-CONF-110]. No mathematical equation is evaluated.

        """
        if not isinstance(self.tolerance, Ellipsoid) or not isinstance(
            self.acceptance, Ellipsoid
        ):
            raise ValueError("tolerance and acceptance must be Ellipsoid objects")
        k = self.tolerance.dimension
        if self.acceptance.dimension != k:
            raise ValueError("tolerance and acceptance must have one dimension")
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
class EllipsoidLotRisks:
    """Global risks of accepting a lot only when every item is accepted.

    Args:
        consumer_risk: ``P(accept lot and not all items conform)``.
        producer_risk: ``P(reject lot and all items conform)``.
        probability_accept: ``P(every reading in its acceptance ellipsoid)``.
        probability_all_conforming: ``P(every true value conforms)``.
        accept_and_all_conforming: ``P(accept lot and all conform)``.
        conditional_consumer_risk: ``consumer_risk / probability_accept``
            (``nan`` when the lot is never accepted).
        cubature_error: With ``estimate_error``, the larger of the absolute
            differences of the two risks to those of the polar cubature with
            three quarters of the nodes per axis, an estimate and not a bound
            (``nan`` when not requested).
        series_error_bound: ``sum n_j b_j`` over the groups, with ``b_j`` the
            series bound of the single-item result and ``n_j`` its count; it
            bounds the truncation error of the mixtures in both risks.
        items: Number of items of the lot.
        nodes: Cubature nodes used, summed over the groups.
        converged: Whether every mixture of every group met its stopping rule.

    References:
        [EQ-MEAS-CONF-110].

    """

    consumer_risk: float
    producer_risk: float
    probability_accept: float
    probability_all_conforming: float
    accept_and_all_conforming: float
    conditional_consumer_risk: float
    cubature_error: float
    series_error_bound: float
    items: int
    nodes: int
    converged: bool


@_equation("EQ-MEAS-CONF-110")
def _groups(items: Sequence[LotEllipsoidItem]) -> tuple[LotEllipsoidItem, ...]:
    """Validate the groups of a lot.

    Args:
        items: Candidate groups.

    Returns:
        The groups as a tuple.

    Raises:
        ValueError: If there is no group or an entry is not a group.

    References:
        [EQ-MEAS-CONF-110]. No mathematical equation is evaluated.

    """
    groups = tuple(items)
    if not groups:
        raise ValueError("a lot needs at least one item")
    if any(not isinstance(g, LotEllipsoidItem) for g in groups):
        raise ValueError("every entry of items must be a LotEllipsoidItem")
    return groups


@_equation("EQ-MEAS-CONF-110")
def _combine(
    parts: Sequence[tuple[int, EllipsoidGlobalRisks]],
) -> tuple[float, float, float]:
    """Return ``(P(accept), P(conform), P(accept and conform))`` of the lot.

    Args:
        parts: ``(count, single-item risks)`` per group.

    Returns:
        The three products ``prod p^count`` over the groups.

    References:
        [EQ-MEAS-CONF-110].

    """
    p_acc = p_conf = p_joint = 1.0
    for count, risk in parts:
        p_acc *= risk.probability_accept**count
        p_conf *= risk.probability_conform**count
        p_joint *= risk.accept_and_conform**count
    return p_acc, p_conf, p_joint


@_equation("EQ-MEAS-CONF-070")
@_equation("EQ-MEAS-CONF-110")
@_source(
    "REF-JCGM-106-2012",
    where="Section 9.5.2.2, Eqs. (17)-(18)",
    review="equation_read",
    relation="background",
    note=(
        "Joint false-decision event probabilities generalize the single-item "
        "formula to a lot."
    ),
)
@_scientific_method(
    "uncertis.ellipsoid_lot_risks", operation="engineering.conformity.lot_risks"
)
def ellipsoid_lot_risks(
    items: Sequence[LotEllipsoidItem],
    *,
    radial_order: int = 16,
    angular_order: int = 10,
    series_tolerance: float = 1e-13,
    max_terms: int = 4000,
    estimate_error: bool = False,
) -> EllipsoidLotRisks:
    """Return the lot's consumer's and producer's risks for ellipsoidal regions.

    For each group the single-item probabilities ``pa``, ``pc`` and ``pj`` come from
    :func:`uncertis.engineering.risk.ellipsoid_global_risks`; with independent items
    ``P(accept) = prod pa^n``, ``P(conform) = prod pc^n`` and
    ``P(accept and conform) = prod pj^n``, the consumer's risk is
    ``P(accept) - P(accept and conform)`` and the producer's
    ``P(conform) - P(accept and conform)`` [EQ-MEAS-CONF-110]. The risks are differences
    of probabilities, so their accuracy is absolute and not relative; by the same
    telescoping as for the series bound the cubature error of a lot risk is at most the
    sum over the groups of ``count`` times the single-item cubature error (it can be
    several times that of one item), which the indicator ``cubature_error`` tracks. A
    risk far below it is not resolved.

    Args:
        items: Groups of identical independent items; the groups are
            independent of one another. Items may have different dimensions.
        radial_order: Gauss-Legendre nodes in the radius of the cubature.
        angular_order: Gauss-Legendre nodes in each colatitude.
        series_tolerance: Relative truncation tolerance of the mixtures.
        max_terms: Largest number of mixture terms.
        estimate_error: If true, repeat each cubature with a lower order
            (``min(order - 1, ceil(0.75 order))`` per axis, at least 2) and
            report the change of the two risks; it needs both orders to be at
            least 3, because at lower orders no coarser rule exists.

    Returns:
        The lot risks, the probabilities they are built from and indicators.

    Raises:
        ValueError: If ``items`` is empty or holds a wrong entry, an order
            is below 2, or ``estimate_error`` is set with an order below 3.

    References:
        [EQ-MEAS-CONF-110], [EQ-MEAS-CONF-070], [REF-JCGM-106-2012,
        Sections 9.5.2 to 9.5.4].

    """
    groups = _groups(items)
    _check_orders(radial_order, angular_order)
    if estimate_error and (radial_order < 3 or angular_order < 3):
        raise ValueError("estimate_error needs radial and angular orders of at least 3")

    def single(
        group: LotEllipsoidItem, radial: int, angular: int, error: bool
    ) -> EllipsoidGlobalRisks:
        """Return the single-item risks of a group.

        References:
            [EQ-MEAS-CONF-070].

        """
        return ellipsoid_global_risks(
            group.tolerance,
            group.acceptance,
            group.prior_mean,
            group.prior_covariance,
            group.error_covariance,
            radial_order=radial,
            angular_order=angular,
            series_tolerance=series_tolerance,
            max_terms=max_terms,
            estimate_error=error,
        )

    parts = [(g.count, single(g, radial_order, angular_order, False)) for g in groups]
    p_acc, p_conf, p_joint = _combine(parts)
    consumer = p_acc - p_joint
    producer = p_conf - p_joint
    cubature = math.nan
    if estimate_error:
        radial = max(2, min(radial_order - 1, math.ceil(0.75 * radial_order)))
        angular = max(2, min(angular_order - 1, math.ceil(0.75 * angular_order)))
        coarse = _combine(
            [(g.count, single(g, radial, angular, False)) for g in groups]
        )
        cubature = max(
            abs(consumer - (coarse[0] - coarse[2])),
            abs(producer - (coarse[1] - coarse[2])),
        )
    return EllipsoidLotRisks(
        consumer,
        producer,
        p_acc,
        p_conf,
        p_joint,
        consumer / p_acc if p_acc > 0.0 else math.nan,
        cubature,
        math.fsum(c * r.series_error_bound for c, r in parts),
        sum(g.count for g in groups),
        sum(r.nodes for _, r in parts),
        all(r.converged for _, r in parts),
    )


@dataclass(frozen=True)
class EllipsoidLotGuardBand:
    """The common scale of the acceptance ellipsoids that meets a target risk.

    Args:
        scale: Factor ``g`` applied to the semi-axes of every acceptance
            ellipsoid (below 1 for a guard band inside the given regions).
        items: The groups with their acceptance ellipsoids scaled by ``g``.
        risks: The lot risks of those regions, with the cubature error
            estimate.
        target: The target lot consumer's risk.
        evaluations: Number of evaluations of the lot's consumer's risk during
            the search.

    References:
        [EQ-MEAS-CONF-111].

    """

    scale: float
    items: tuple[LotEllipsoidItem, ...]
    risks: EllipsoidLotRisks
    target: float
    evaluations: int


@_equation("EQ-MEAS-CONF-110")
@_equation("EQ-MEAS-CONF-111")
@_source(
    "REF-JCGM-106-2012",
    where="Sections 8.3.2 and 9.5.4",
    review="locator_checked",
    relation="background",
    note=(
        "The target-risk guard-band principle is reused for multiple "
        "ellipsoidal acceptance regions."
    ),
)
@_scientific_method(
    "uncertis.ellipsoid_lot_guard_band", operation="engineering.risk.guard_band_scale"
)
def ellipsoid_lot_guard_band(
    items: Sequence[LotEllipsoidItem],
    target_consumer_risk: float,
    *,
    radial_order: int = 16,
    angular_order: int = 10,
    series_tolerance: float = 1e-13,
    max_terms: int = 4000,
    scale_tolerance: float = 1e-10,
) -> EllipsoidLotGuardBand:
    """Return the common scale of the acceptance ellipsoids for a target risk.

    Every acceptance ellipsoid is replaced by the one with its semi-axes
    multiplied by ``g``. The lot's consumer's risk ``R(g)`` is non-decreasing
    in ``g`` because the accepted set grows, tends to 0 as ``g`` tends to 0
    and to ``1 - P(conform)`` as ``g`` tends to infinity, so for a target in
    ``(0, 1 - P(conform))`` a bracket ``[g / 2, g]`` is found by doubling or
    halving from 1 and refined by Brent's method with a tolerance of
    ``scale_tolerance`` times the upper end of the bracket
    [EQ-MEAS-CONF-111]. ``g`` is a ratio, so the result does not depend on the
    unit of length. A target at or above ``1 - P(conform)`` is refused before
    any search.

    The search uses the computed risk, and a fixed-order cubature loses
    accuracy when the region is much wider than the reading law, which is what
    a target close to ``1 - P(conform)`` needs: the computed risk can then
    overshoot the ceiling and a root of it is not the root of the true risk.
    The cubature indicator is therefore evaluated at every doubling and at the
    result, and the search is refused when it exceeds 10 % of ``min(target,
    1 - P(conform) - target)``; raise the orders in that case. The indicator
    is an estimate and not a bound.

    Args:
        items: Groups of identical independent items with their base
            acceptance ellipsoids.
        target_consumer_risk: Target lot consumer's risk, positive.
        radial_order: Gauss-Legendre nodes in the radius of the cubature, at
            least 3.
        angular_order: Gauss-Legendre nodes in each colatitude, at least 3.
        series_tolerance: Relative truncation tolerance of the mixtures.
        max_terms: Largest number of mixture terms.
        scale_tolerance: Tolerance of the scale relative to the upper end of
            the final bracket.

    Returns:
        The scale, the scaled groups, the risks there (with the cubature error
        estimate) and the evaluation count.

    Raises:
        ValueError: If the target is not positive and finite or not below
            ``1 - P(conform)``, an input is invalid, an order is below 3, no
            bracket is found within 40 doublings or 60 halvings, the cubature
            indicator is too large for the target, or the root search does
            not converge.

    References:
        [EQ-MEAS-CONF-111], [EQ-MEAS-CONF-110], [REF-JCGM-106-2012, Sections 8.3.2 and
        9.5.4].

    """
    target = float(target_consumer_risk)
    if not math.isfinite(target) or target <= 0.0:
        raise ValueError("target_consumer_risk must be positive and finite")
    if not math.isfinite(float(scale_tolerance)) or scale_tolerance <= 0.0:
        raise ValueError("scale_tolerance must be positive and finite")
    groups = _groups(items)
    _check_orders(radial_order, angular_order)
    if radial_order < 3 or angular_order < 3:
        raise ValueError("the guard band needs radial and angular orders of at least 3")
    base = tuple(groups)
    count = 0
    options = {
        "radial_order": radial_order,
        "angular_order": angular_order,
        "series_tolerance": series_tolerance,
        "max_terms": max_terms,
    }

    def scaled_at(g: float) -> tuple[LotEllipsoidItem, ...]:
        """Return the groups with their acceptance ellipsoids scaled by ``g``.

        References:
            [EQ-MEAS-CONF-111]. No mathematical equation is evaluated beyond
            the scaling of the level.

        """
        return tuple(
            LotEllipsoidItem(
                s.tolerance,
                scale_ellipsoid(s.acceptance, g),
                s.prior_mean,
                s.prior_covariance,
                s.error_covariance,
                s.count,
            )
            for s in base
        )

    def consumer(g: float) -> float:
        """Return the lot consumer's risk at the scale ``g``.

        References:
            [EQ-MEAS-CONF-110].

        """
        nonlocal count
        count += 1
        return ellipsoid_lot_risks(scaled_at(g), **options).consumer_risk  # type: ignore[arg-type]

    p_conform = 1.0
    for s in base:
        p_conform *= (
            ellipsoid_probability(
                s.tolerance,
                s.prior_mean,
                s.prior_covariance,
                tolerance=series_tolerance,
                max_terms=max_terms,
            ).probability
            ** s.count
        )
    ceiling = 1.0 - p_conform
    if target >= ceiling:
        raise ValueError(
            "target_consumer_risk must be below the risk 1 - P(conform) of "
            "accepting everything"
        )
    limit = _ERROR_FRACTION * min(target, ceiling - target)

    def check(risks: EllipsoidLotRisks, g: float) -> None:
        """Refuse when the cubature indicator is large against the target.

        References:
            [EQ-MEAS-CONF-111].

        """
        if not risks.cubature_error <= limit:
            raise ValueError(
                f"the cubature error indicator {risks.cubature_error:.3g} at "
                f"scale {g:.4g} exceeds {limit:.3g}, 10 % of the distance of "
                "the target to 0 and to 1 - P(conform); raise the orders"
            )

    lo = hi = 1.0
    if consumer(1.0) > target:
        for _ in range(_MAX_HALVINGS):
            lo *= 0.5
            if consumer(lo) <= target:
                break
        else:
            raise ValueError("no scale below 1 meets the target")
        hi = 2.0 * lo
    else:
        for _ in range(_MAX_DOUBLINGS):
            hi *= 2.0
            probe = ellipsoid_lot_risks(
                scaled_at(hi),
                estimate_error=True,
                **options,  # type: ignore[arg-type]
            )
            count += 1
            check(probe, hi)
            if probe.consumer_risk >= target:
                break
        else:
            raise ValueError("no scale above 1 meets the target")
        lo = hi / 2.0
    root = brent_root(
        lambda g: consumer(g) - target, lo, hi, tolerance=scale_tolerance * hi
    )
    if not root.converged:
        raise ValueError("the root search for the scale did not converge")
    scaled = scaled_at(root.root)
    risks = ellipsoid_lot_risks(scaled, estimate_error=True, **options)  # type: ignore[arg-type]
    check(risks, root.root)
    return EllipsoidLotGuardBand(root.root, scaled, risks, target, count)
