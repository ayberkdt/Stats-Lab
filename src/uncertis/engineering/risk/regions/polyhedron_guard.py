"""Guard bands of a polyhedral acceptance region that meet a target risk.

The setting is that of :mod:`uncertis.engineering.risk.regions.polyhedron`: a true value
``q ~ N(mu, Sigma_q)`` in ``R^k``, a reading ``y = q + e`` with
``e ~ N(0, Sigma_e)``, a tolerance polyhedron ``T = {x : a_i' x <= b_i}`` and an
acceptance polyhedron ``A`` obtained from a base polyhedron ``B`` (``T`` by
default) by a one-parameter shrinking. Everything below is derived here; no
source was read for it.

*Two ways to shrink (derived here).* With a centre ``c`` of ``B`` the factor
guard band is ``A_f = c + f (B - c)``, whose offsets are ``a_i' c + f (b_i - a_i'
c)`` (``Polyhedron.scaled``). The distance guard band moves every face inward
by the same distance ``d``, ``A_d = {x : a_i' x <= b_i - d ||a_i||}``; since
``a'x + d ||a|| <= b`` holds exactly when the ball of radius ``d`` about ``x``
lies in the half space, ``A_d`` is the erosion of ``B`` by that ball, and a
a
negative ``d`` widens the faces as given (not the set: redundant faces that
touch ``B`` then start to cut it, and this is not the dilation)
[EQ-MEAS-CONF-100]. Both families are nested: ``A_f``
increases with ``f`` when ``c`` lies in ``B`` (the point ``c + (f/f') (u - c)``
of ``B`` maps into ``A_f`` and ``B`` is convex), and ``A_d`` decreases with
``d`` because every offset does.

*Global consumer's risk (derived here).* The consumer's risk of ``A`` is
``R_C(A) = P(y in A, q not in T)``; it does not decrease when ``A`` grows, and it
increases strictly while ``A`` grows by a set of positive measure, because given any
``y`` the probability that ``q`` lies outside ``T`` is positive. So the exact ``R_C`` is
a non-decreasing function of the factor and a non-increasing one of the distance, and
the guard band that meets a target is the root of ``R_C(parameter) - target``
[EQ-MEAS-CONF-101]. The root is found by bracketing and Brent's method on the value
``P(y in A) - P(y in A, q in T)`` computed by the deterministic shifted lattice rule of
:func:`uncertis.engineering.risk.polyhedron_global_risks` (fixed shifts, so the function
of the parameter is the same on every call; the rule is assumed close to the exact risk,
and its monotonicity and the uniqueness of its root are not shown, only that a sign
change brackets a root). The root is therefore that of the rule, not of the exact risk;
the result carries the standard error that the rule reports for the consumer's risk at
the root (the spread of the shifted copies, neither a bound nor reliable for a small
number of copies) and a parameter error, that standard error divided by a central
finite-difference slope of the risk at the root, a heuristic of this module and not a
bound. The producer's risk at the root is reported with it.

*Specific consumer's risk at the worst boundary point (derived here, the key
step classical and not read).* The posterior of ``q`` given ``y`` is
``N(m(y), S)`` with ``m`` affine in ``y`` ([EQ-MEAS-CONF-081]), so the
specific conformance probability is ``g(y) = P(m(y) + S^(1/2) z in T)``, the
Gaussian measure of the convex set ``T`` shifted by an affine function of
``y``. By the classical theorem that a convolution of log-concave functions is
log-concave (Prekopa, not read here), ``g`` is log-concave in ``y``; the
specific consumer's risk ``1 - g`` is largest where ``g`` is smallest, and a
concave function ``log g`` on a compact convex polytope attains its minimum at
a vertex. So the largest specific consumer's risk over a bounded acceptance
polyhedron, and hence over its boundary, is the largest over its vertices, which
:func:`polyhedron_vertices` enumerates (every ``k``-subset of faces, the
solution kept when it satisfies all the others) [EQ-MEAS-CONF-102]. Because ``A``
shrinks as a set, the largest risk over ``A`` is non-decreasing in the factor and
non-increasing in the distance, and the guard band with that largest risk equal to a
target is again a bracketed root. The risk at each vertex is a lattice probability of
the rule of :func:`uncertis.engineering.risk.polyhedron_specific_risk` and for ``k = 1``
exact. The claim is not proved for an unbounded acceptance polyhedron (the minimum of
``g`` may then lie at infinity), and such a region is refused.

*What the tests check.* ``FX-14-GLOBAL-RISK`` at ``k = 1`` (the stored consumer's
and producer's risks of the acceptance interval [8.5, 11.5]) fixes the root of both
global searches. For a box the root equals that of the same search on the lattice box
probabilities of ``uncertis.engineering.risk.normal_box_probability`` on the vector
``(y, q)`` in two components, and the risk from those probabilities at the root equals
the target in three components; ``uncertis.engineering.risk.lot_global_risks`` assembles
``(q, y)``, a different lattice, so its risk at the root is only within the rule error.
In the plane the root agrees with that of
``uncertis.engineering.risk.region_global_risks`` within the parameter error. The risks
are monotone in the parameter and a seeded simulation of both risks at the root agrees
within its standard error. The vertex claim is checked by the root of
``uncertis.engineering.risk.guard_banded_region`` in the plane, by the closed form of
the scalar case, and by seeded boundary and interior points that never exceed the vertex
maximum. For an interval the factor and the distance describe the same acceptance
region.

References:
    [EQ-MEAS-CONF-100], [EQ-MEAS-CONF-101], [EQ-MEAS-CONF-102],
    [REF-JCGM-106-2012, Sections 9.5.2 to 9.5.4].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, known_number, positive_real
from uncertis.engineering.risk.regions.ellipsoid import _spd, _vector
from uncertis.engineering.risk.regions.polyhedron import (
    Polyhedron,
    PolyhedronGlobalRisks,
    _check_rule,
    _probability,
    polyhedron_global_risks,
    polyhedron_specific_risk,
)
from uncertis.numerics.optimize import brent_root

__all__ = [
    "PolyhedronGuardBand",
    "PolyhedronSpecificGuardBand",
    "inset_polyhedron",
    "polyhedron_guard_band",
    "polyhedron_specific_guard_band",
    "polyhedron_vertices",
]

Vec = tuple[float, ...]
_MODES = ("factor", "distance")
_VERTEX_TOLERANCE = 1e-9


@_equation("EQ-MEAS-CONF-100")
@_scientific_method(
    "uncertis.inset_polyhedron", operation="engineering.risk.region_inset"
)
def inset_polyhedron(region: Polyhedron, distance: float) -> Polyhedron:
    """Return the polyhedron with every face moved inward by a distance.

    Args:
        region: The base polyhedron.
        distance: Distance moved along each unit inward normal; negative widens.

    Returns:
        ``{x : a_i' x <= b_i - distance ||a_i||}``, the erosion of ``region`` by
        a ball of that radius when ``distance`` is not negative (derived here);
        that is a function of the set, redundant faces included. For a negative
        distance the result is the inset of the faces as given, not of the
        set and not the dilation: a redundant face that touches the region
        starts to cut it, so the widened region depends on how the region is
        written.

    Raises:
        ValueError: If the distance is not finite.

    References:
        [EQ-MEAS-CONF-100]. No mathematical equation of the registry is
        evaluated beyond the shift of the offsets.

    """
    d = float(distance)
    if not math.isfinite(d):
        raise ValueError("distance must be finite")
    offsets = tuple(
        b - d * math.hypot(*row)
        for row, b in zip(region.normals, region.offsets, strict=True)
    )
    return Polyhedron(region.normals, offsets)


@_equation("EQ-MEAS-CONF-102")
def _unit(region: Polyhedron) -> tuple[list[Vec], Vec]:
    """Return the faces scaled to unit normals.

    Args:
        region: A polyhedron.

    Returns:
        The unit normals and the matching offsets.

    References:
        [EQ-MEAS-CONF-102]. No mathematical equation is evaluated.

    """
    rows: list[Vec] = []
    offs: list[float] = []
    for row, b in zip(region.normals, region.offsets, strict=True):
        n = math.hypot(*row)
        rows.append(tuple(v / n for v in row))
        offs.append(b / n)
    return rows, tuple(offs)


@_equation("EQ-MEAS-CONF-102")
def _rref(
    rows: Sequence[Sequence[float]], k: int
) -> tuple[list[list[float]], list[int]]:
    """Return the reduced row echelon form with its pivot columns.

    Args:
        rows: Rows of ``k`` numbers.
        k: Number of columns.

    Returns:
        The reduced rows (pivot rows first) and the pivot columns, with pivots
        of absolute value below ``1e-10`` treated as zero (the rows used are
        unit normals, so this is a relative test for them).

    References:
        [EQ-MEAS-CONF-102]. No mathematical equation is evaluated.

    """
    mat = [list(r) for r in rows]
    pivots: list[int] = []
    top = 0
    for col in range(k):
        best = max(range(top, len(mat)), key=lambda i: abs(mat[i][col]), default=None)
        if best is None or abs(mat[best][col]) < 1e-10:
            continue
        mat[top], mat[best] = mat[best], mat[top]
        piv = mat[top][col]
        mat[top] = [v / piv for v in mat[top]]
        for i in range(len(mat)):
            if i != top and mat[i][col] != 0.0:
                f = mat[i][col]
                mat[i] = [a - f * b for a, b in zip(mat[i], mat[top], strict=True)]
        pivots.append(col)
        top += 1
    return mat, pivots


@_equation("EQ-MEAS-CONF-102")
def _is_bounded(rows: Sequence[Vec], k: int, limit: int) -> bool:
    """Return whether the recession cone ``{d : A d <= 0}`` is ``{0}``.

    Args:
        rows: Unit normals of the polyhedron.
        k: Dimension.
        limit: Largest number of subsets of faces examined.

    Returns:
        ``True`` when the matrix has rank ``k`` and no direction ``n`` found as
        the null vector of ``k - 1`` independent faces has ``A n <= 0`` or
        ``A (-n) <= 0`` (a pointed cone that is not ``{0}`` has an extreme ray
        of this kind); the test does not depend on the offsets.

    Raises:
        ValueError: If more than ``limit`` subsets would be needed.

    References:
        [EQ-MEAS-CONF-102]. No mathematical equation is evaluated.

    """
    if len(_rref(rows, k)[1]) < k:
        return False
    if math.comb(len(rows), k - 1) > limit:
        raise ValueError("too many faces to test the polyhedron for boundedness")
    for subset in combinations(range(len(rows)), k - 1):
        reduced, pivots = _rref([rows[i] for i in subset], k)
        if len(pivots) != k - 1:
            continue
        free = next(c for c in range(k) if c not in pivots)
        n = [0.0] * k
        n[free] = 1.0
        for r, p in zip(reduced, pivots, strict=False):
            n[p] = -r[free]
        for sign in (1.0, -1.0):
            if all(
                math.fsum(a * sign * v for a, v in zip(row, n, strict=True)) <= 1e-9
                for row in rows
            ):
                return False
    return True


@_equation("EQ-MEAS-CONF-102")
@_scientific_method(
    "uncertis.polyhedron_vertices", operation="engineering.risk.region_vertices"
)
def polyhedron_vertices(
    region: Polyhedron, *, max_subsets: int = 200_000
) -> tuple[Vec, ...]:
    """Return the vertices of a bounded polyhedron.

    Every set of ``k`` faces whose normals are independent fixes a point; the
    point is a vertex when it satisfies all the inequalities (unit normals)
    up to ``1e-9`` times the extent of the region plus a rounding floor of
    ``1e-13 (1 + max |offset|)``, and points closer than ``1e-8`` times the
    extent (plus ten floors) are merged; the extent is the largest coordinate
    range of the candidate vertices found with tolerances of the size of the
    offsets (derived here, classical). An empty polyhedron has no vertex.

    Args:
        region: The polyhedron.
        max_subsets: Largest number of ``k``-subsets of faces examined.

    Returns:
        The vertices, in the order the subsets are found.

    Raises:
        ValueError: If the polyhedron is unbounded or the number of subsets
            exceeds ``max_subsets``.

    References:
        [EQ-MEAS-CONF-102]. No mathematical equation of the registry is
        evaluated beyond the solution of linear systems.

    """
    k = region.dimension
    rows, offs = _unit(region)
    if math.comb(len(rows), k) > max_subsets:
        raise ValueError("too many faces: the number of subsets exceeds max_subsets")
    if not _is_bounded(rows, k, max_subsets):
        raise ValueError("the polyhedron must be bounded")
    scale = 1.0 + max(abs(b) for b in offs)

    def collect(feasible: float, merge: float) -> list[Vec]:
        """Return the vertices with the given feasibility and merging tolerances.

        References:
            [EQ-MEAS-CONF-102]. No mathematical equation is evaluated.

        """
        found: list[Vec] = []
        for subset in combinations(range(len(rows)), k):
            aug = [[*rows[i], offs[i]] for i in subset]
            reduced, pivots = _rref(aug, k + 1)
            if pivots != list(range(k)):
                continue
            point = tuple(reduced[i][k] for i in range(k))
            if any(
                math.fsum(a * v for a, v in zip(row, point, strict=True)) > b + feasible
                for row, b in zip(rows, offs, strict=True)
            ):
                continue
            if all(
                max(abs(a - b) for a, b in zip(point, f, strict=True)) > merge
                for f in found
            ):
                found.append(point)
        return found

    # a first pass with tolerances of the size of the offsets gives the extent
    # of the region; the second pass uses tolerances relative to that extent
    # (plus a floor for the rounding of the coordinates themselves)
    first = collect(_VERTEX_TOLERANCE * scale, 1e-8 * scale)
    if not first:
        return ()
    extent = max(max(p[j] for p in first) - min(p[j] for p in first) for j in range(k))
    floor = 1e-13 * scale
    found = collect(_VERTEX_TOLERANCE * extent + floor, 1e-8 * extent + 10.0 * floor)
    return tuple(found)


@dataclass(frozen=True)
class PolyhedronGuardBand:
    """The guard band of a polyhedron that meets a target global consumer's risk.

    Args:
        parameter: The factor or the distance at the root of the rule.
        mode: ``"factor"`` or ``"distance"``.
        acceptance: The acceptance polyhedron at the root.
        risks: Its global risks by the lattice rule.
        target: The target consumer's risk.
        consumer_risk_error: Standard error that the rule reports for the
            consumer's risk at the root (not a bound).
        slope: Central finite-difference slope of the consumer's risk in the
            parameter at the root.
        parameter_error: ``consumer_risk_error / |slope|``, an order of
            magnitude of the spread of the root caused by the rule (``inf``
            for a zero slope). With 2 copies the standard error has one degree
            of freedom, and roots were found 3 to 6.3 of these errors from the
            root of another assembly or of an exact quadrature; with 8 copies
            0.95. It is not a bound.
        centre: Centre of the scaling for ``"factor"``, otherwise ``None``.
        evaluations: Number of evaluations of the consumer's risk.

    References:
        [EQ-MEAS-CONF-101].

    """

    parameter: float
    mode: str
    acceptance: Polyhedron
    risks: PolyhedronGlobalRisks
    target: float
    consumer_risk_error: float
    slope: float
    parameter_error: float
    centre: Vec | None
    evaluations: int

    @property
    @_equation("EQ-MEAS-CONF-101")
    def producer_risk(self) -> float:
        """Return the producer's risk at the root.

        References:
            [EQ-MEAS-CONF-101]. No mathematical equation is evaluated.

        """
        return self.risks.producer_risk


@_equation("EQ-MEAS-CONF-100")
def _shrunk(base: Polyhedron, mode: str, parameter: float, centre: Vec) -> Polyhedron:
    """Return the acceptance polyhedron at a parameter.

    Args:
        base: The base polyhedron.
        mode: ``"factor"`` or ``"distance"``.
        parameter: The factor or the distance.
        centre: Centre of the scaling (used for the factor only).

    Returns:
        ``base.scaled(parameter, centre)`` or ``inset_polyhedron``.

    References:
        [EQ-MEAS-CONF-100]. No mathematical equation of the registry is
        evaluated beyond the shift of the offsets.

    """
    if mode == "factor":
        return base.scaled(parameter, centre)
    return inset_polyhedron(base, parameter)


@_equation("EQ-MEAS-CONF-100")
def _strictly_inside(region: Polyhedron, point: Vec) -> bool:
    """Return whether a point lies strictly inside every face.

    Args:
        region: A polyhedron.
        point: A point.

    Returns:
        ``True`` when every face has a distance to the point above
        ``1e-9 (1 + |offset| / ||normal||)``.

    References:
        [EQ-MEAS-CONF-100]. No mathematical equation is evaluated.

    """
    for row, b in zip(region.normals, region.offsets, strict=True):
        n = math.hypot(*row)
        slack = (b - math.fsum(a * v for a, v in zip(row, point, strict=True))) / n
        if slack <= 1e-9 * (1.0 + abs(b) / n):
            return False
    return True


@_equation("EQ-MEAS-CONF-100")
def _check_mode(mode: str) -> None:
    """Validate the name of the shrinking.

    Args:
        mode: The name.

    Raises:
        ValueError: If it is not ``"factor"`` or ``"distance"``.

    References:
        [EQ-MEAS-CONF-100]. No mathematical equation is evaluated.

    """
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {_MODES}")


@_equation("EQ-MEAS-CONF-101")
def _unit_step(se: tuple[Vec, ...]) -> float:
    """Return the root mean square standard deviation of the reading error.

    Args:
        se: Error covariance.

    Returns:
        ``sqrt(trace(se) / k)``, the first distance tried when a guard band is
        searched.

    References:
        [EQ-MEAS-CONF-101]. No mathematical equation is evaluated.

    """
    return math.sqrt(math.fsum(se[i][i] for i in range(len(se))) / len(se))


@_equation("EQ-MEAS-CONF-101")
def _candidate(mode: str, neutral: float, unit: float, step: int, grow: bool) -> float:
    """Return the ``step``-th trial parameter of a bracketing search.

    Args:
        mode: ``"factor"`` or ``"distance"``.
        neutral: The factor 1 or the distance 0.
        unit: First distance moved.
        step: Number of the trial, from 1.
        grow: Whether the acceptance region should grow.

    Returns:
        The factor ``neutral 2^step`` or ``neutral 2^-step``, or the distance
        ``neutral -/+ unit 2^(step-1)``.

    References:
        [EQ-MEAS-CONF-101]. No mathematical equation is evaluated.

    """
    if mode == "factor":
        return neutral * (2.0**step if grow else 0.5**step)
    return neutral + (-1.0 if grow else 1.0) * unit * 2.0 ** (step - 1)


@_equation("EQ-MEAS-CONF-101")
def _spread(error: float, slope: float) -> float:
    """Return the root spread implied by a risk error and a slope.

    Args:
        error: Standard error of the risk.
        slope: Slope of the risk in the parameter (``nan`` when not estimated).

    Returns:
        ``error / |slope|``, ``inf`` for a zero slope and ``nan`` for no slope.

    References:
        [EQ-MEAS-CONF-101]. No mathematical equation is evaluated.

    """
    if math.isnan(slope):
        return math.nan
    return error / abs(slope) if slope != 0.0 else math.inf


@_equation("EQ-MEAS-CONF-082")
@_equation("EQ-MEAS-CONF-100")
@_equation("EQ-MEAS-CONF-101")
@_source(
    "REF-JCGM-106-2012",
    where="Sections 8.3.2 and 9.5.4",
    review="locator_checked",
    relation="background",
    note=(
        "Acceptance is adjusted to target a global consumer risk; the "
        "polyhedral solver is local."
    ),
)
@_scientific_method(
    "uncertis.polyhedron_guard_band", operation="engineering.risk.guard_band_scale"
)
def polyhedron_guard_band(
    tolerance: Polyhedron,
    prior_mean: Sequence[float],
    prior_covariance: Sequence[Sequence[float]],
    error_covariance: Sequence[Sequence[float]],
    target_consumer_risk: float,
    *,
    mode: str = "factor",
    centre: Sequence[float] | None = None,
    base_acceptance: Polyhedron | None = None,
    lattice_points: int = 4093,
    lattice_copies: int = 8,
    parameter_tolerance: float = 1e-10,
    estimate_parameter_error: bool = True,
) -> PolyhedronGuardBand:
    """Return the guard band whose global consumer's risk equals a target.

    The acceptance polyhedron is ``A_f = c + f (B - c)`` for ``mode="factor"``
    and ``A_d`` with every face of ``B`` moved inward by ``d`` for
    ``mode="distance"`` [EQ-MEAS-CONF-100], where ``B`` is ``base_acceptance``
    (the tolerance polyhedron by default). The global consumer's risk of the
    lattice rule of :func:`uncertis.engineering.risk.polyhedron_global_risks` is
    non-decreasing in ``f`` and non-increasing in ``d`` and is bracketed by
    doubling and halving, then solved by Brent's method
    [EQ-MEAS-CONF-101]. A target above the risk at ``f = 1`` (``d = 0``) gives
    an acceptance region wider than ``B``. The root is that of the rule; the
    risk error estimate of the rule at the root and the producer's risk are
    reported.

    Args:
        tolerance: Tolerance polyhedron ``T``.
        prior_mean: Mean of the true values.
        prior_covariance: Covariance of the true values.
        error_covariance: Covariance of the reading error.
        target_consumer_risk: Target in ``(0, 1 - P(conform))``.
        mode: ``"factor"`` or ``"distance"``.
        centre: Centre of the scaling, inside ``B``; defaults to the prior mean,
            which must then lie in ``B``. Unused for ``"distance"``.
        base_acceptance: The polyhedron shrunk; defaults to ``tolerance``.
        lattice_points: Lattice points per copy, 4093 or 16381.
        lattice_copies: Number of shifted copies, at least 2.
        parameter_tolerance: Tolerance of the root in the parameter: absolute
            for the factor, and in units of the root mean square standard
            deviation of the reading error for the distance (so that the
            result does not depend on the units of the coordinates).
        estimate_parameter_error: Whether to spend two more evaluations on the
            slope and the parameter error (both are ``nan`` otherwise).

    Returns:
        The parameter, the acceptance polyhedron, its risks and the error
        quantities.

    Raises:
        ValueError: If an input is invalid, the target is not attainable, the
            centre is outside ``B`` or no bracket is found.

    References:
        [EQ-MEAS-CONF-101], [EQ-MEAS-CONF-100], [EQ-MEAS-CONF-082],
        [REF-JCGM-106-2012, Sections 8.3.2 and 9.5.4].

    """
    positive_real(parameter_tolerance, "parameter_tolerance")
    _check_mode(mode)
    _check_rule(lattice_points, lattice_copies)
    target = float(target_consumer_risk)
    if not math.isfinite(target) or target <= 0.0:
        raise ValueError("target_consumer_risk must be positive and finite")
    base = tolerance if base_acceptance is None else base_acceptance
    k = tolerance.dimension
    if base.dimension != k:
        raise ValueError("tolerance and base_acceptance must have one dimension")
    mu = _vector(prior_mean, "prior_mean", k)
    sq = _spd(prior_covariance, "prior_covariance", k)
    se = _spd(error_covariance, "error_covariance", k)
    middle = mu if centre is None else _vector(centre, "centre", k)
    if mode == "factor" and not _strictly_inside(base, middle):
        raise ValueError(
            "centre must lie strictly inside the base acceptance polyhedron"
        )
    sy = tuple(tuple(sq[i][j] + se[i][j] for j in range(k)) for i in range(k))
    p_conf = _probability(
        mu, sq, tolerance.normals, tolerance.offsets, lattice_points, lattice_copies
    ).value
    if target >= 1.0 - p_conf:
        raise ValueError(
            "target_consumer_risk must be below the risk 1 - P(conform) of "
            "accepting everything"
        )
    zeros = (0.0,) * k
    count = 0

    def consumer(parameter: float) -> float:
        """Return the global consumer's risk of the lattice rule at a parameter.

        References:
            [EQ-MEAS-CONF-101], [EQ-MEAS-CONF-082].

        """
        nonlocal count
        count += 1
        region = _shrunk(base, mode, parameter, middle)
        p_acc = _probability(
            mu, sy, region.normals, region.offsets, lattice_points, lattice_copies
        ).value
        rows = tuple(a + zeros for a in region.normals) + tuple(
            zeros + a for a in tolerance.normals
        )
        cov = tuple(sy[i] + sq[i] for i in range(k)) + tuple(
            sq[i] + sq[i] for i in range(k)
        )
        both = _probability(
            mu + mu,
            cov,
            rows,
            region.offsets + tolerance.offsets,
            lattice_points,
            lattice_copies,
        ).value
        return p_acc - both

    unit = _unit_step(se)
    neutral = 1.0 if mode == "factor" else 0.0
    grow = consumer(neutral) <= target
    prev, hit = neutral, None
    for j in range(1, 81):
        cand = _candidate(mode, neutral, unit, j, grow)
        # growing the region raises the risk: a factor up or a distance down
        if (consumer(cand) >= target) if grow else (consumer(cand) <= target):
            hit = cand
            break
        prev = cand
    if hit is None:
        raise ValueError("no parameter meets the target")
    found = brent_root(
        lambda t: consumer(t) - target,
        min(prev, hit),
        max(prev, hit),
        tolerance=parameter_tolerance * (1.0 if mode == "factor" else unit),
    )
    if not found.converged:
        raise ValueError("the root search did not converge")
    root = found.root
    region = _shrunk(base, mode, root, middle)
    risks = polyhedron_global_risks(
        tolerance,
        region,
        mu,
        sq,
        se,
        lattice_points=lattice_points,
        lattice_copies=lattice_copies,
    )
    slope = math.nan
    if estimate_parameter_error:
        step = 1e-3 * (abs(root) if mode == "factor" else max(abs(root), unit))
        slope = (consumer(root + step) - consumer(root - step)) / (2.0 * step)
    err = risks.error_consumer
    return PolyhedronGuardBand(
        root,
        mode,
        region,
        risks,
        target,
        err,
        slope,
        _spread(err, slope),
        middle if mode == "factor" else None,
        count,
    )


@dataclass(frozen=True)
class PolyhedronSpecificGuardBand:
    """The guard band whose largest specific consumer's risk meets a target.

    Args:
        parameter: The factor or the distance at the root (the neutral value 1
            or 0 when the base region already meets the target).
        mode: ``"factor"`` or ``"distance"``.
        acceptance: The acceptance polyhedron.
        boundary_risk: The largest specific consumer's risk over its vertices,
            which is its largest over the whole region (derived here).
        worst_vertex: The vertex where it is attained.
        vertices: The vertices of the acceptance polyhedron.
        target: The target.
        binding: ``False`` when the base region itself meets the target.
        error_estimate: Standard error of the conformance probability at the
            worst vertex (zero for ``k = 1``; not a bound).
        centre: Centre of the scaling for ``"factor"``, otherwise ``None``.
        evaluations: Number of acceptance polyhedra examined.

    References:
        [EQ-MEAS-CONF-102].

    """

    parameter: float
    mode: str
    acceptance: Polyhedron
    boundary_risk: float
    worst_vertex: Vec
    vertices: tuple[Vec, ...]
    target: float
    binding: bool
    error_estimate: float
    centre: Vec | None
    evaluations: int


@_equation("EQ-MEAS-CONF-081")
@_equation("EQ-MEAS-CONF-100")
@_equation("EQ-MEAS-CONF-102")
@_source(
    "REF-JCGM-106-2012",
    where="Sections 7.1.1, 8.3.2 and 9.3.2",
    review="locator_checked",
    relation="background",
    note=(
        "Uses the conformance-probability definition and guarded acceptance; "
        "the worst-boundary search is local."
    ),
)
@_scientific_method(
    "uncertis.polyhedron_specific_guard_band", operation="engineering.risk.guard_band"
)
def polyhedron_specific_guard_band(
    tolerance: Polyhedron,
    error_covariance: Sequence[Sequence[float]],
    target_consumer_risk: float,
    *,
    prior_mean: Sequence[float] | None = None,
    prior_covariance: Sequence[Sequence[float]] | None = None,
    mode: str = "factor",
    centre: Sequence[float] | None = None,
    base_acceptance: Polyhedron | None = None,
    lattice_points: int = 4093,
    lattice_copies: int = 8,
    parameter_tolerance: float = 1e-9,
    max_subsets: int = 200_000,
) -> PolyhedronSpecificGuardBand:
    """Return the largest acceptance polyhedron meeting a worst specific risk.

    The specific consumer's risk of a reading ``y`` is ``1 - P(q in T | y)``
    [EQ-MEAS-CONF-081]. Its maximum over a bounded acceptance polyhedron is
    attained at a vertex, because the conformance probability is log-concave in
    ``y`` (classical, not read, [EQ-MEAS-CONF-102]), so the risk at the worst
    boundary point is the largest risk over the vertices. The acceptance
    polyhedron is the base polyhedron shrunk by a factor about a centre or by a
    distance as in :func:`polyhedron_guard_band`; its largest risk is
    non-decreasing in the factor and non-increasing in the distance, and the
    parameter at which it equals the target is found by bracketing and Brent's
    method on the lattice rule. A base region that already meets the target is
    returned unchanged (``binding`` false); a wider region is never returned.

    Args:
        tolerance: Tolerance polyhedron ``T``.
        error_covariance: Covariance of the reading error.
        target_consumer_risk: Target specific consumer's risk, positive.
        prior_mean: Prior mean of the true value, or ``None`` for a flat prior.
        prior_covariance: Prior covariance, or ``None`` for a flat prior.
        mode: ``"factor"`` or ``"distance"``.
        centre: Centre of the scaling, inside the base region; defaults to the
            mean of its vertices. Unused for ``"distance"``.
        base_acceptance: The polyhedron shrunk (bounded); defaults to
            ``tolerance``.
        lattice_points: Lattice points per copy, 4093 or 16381.
        lattice_copies: Number of shifted copies, at least 2.
        parameter_tolerance: Tolerance of the root in the parameter: absolute
            for the factor, and in units of the root mean square standard
            deviation of the reading error for the distance.
        max_subsets: Largest number of ``k``-subsets of faces examined for the
            vertices of one region.

    Returns:
        The parameter, the region, its vertices and the worst risk.

    Raises:
        ValueError: If an input is invalid, the base region is unbounded, the
            centre is outside it, or the target cannot be met by a non-empty
            region.

    References:
        [EQ-MEAS-CONF-102], [EQ-MEAS-CONF-081], [EQ-MEAS-CONF-100],
        [REF-JCGM-106-2012, Sections 7.1.1, 8.3.2 and 9.3.2].

    """
    integer_at_least(max_subsets, "max_subsets", 0)
    known_number(parameter_tolerance, "parameter_tolerance")
    _check_mode(mode)
    _check_rule(lattice_points, lattice_copies)
    target = float(target_consumer_risk)
    if not math.isfinite(target) or target <= 0.0:
        raise ValueError("target_consumer_risk must be positive and finite")
    base = tolerance if base_acceptance is None else base_acceptance
    k = tolerance.dimension
    if base.dimension != k:
        raise ValueError("tolerance and base_acceptance must have one dimension")
    base_vertices = polyhedron_vertices(base, max_subsets=max_subsets)
    if not base_vertices:
        raise ValueError("the base acceptance polyhedron is empty")
    middle = (
        tuple(
            math.fsum(v[j] for v in base_vertices) / len(base_vertices)
            for j in range(k)
        )
        if centre is None
        else _vector(centre, "centre", k)
    )
    if mode == "factor" and not _strictly_inside(base, middle):
        raise ValueError(
            "centre must lie strictly inside the base acceptance polyhedron"
        )
    count = 0

    def worst(region: Polyhedron) -> tuple[float, Vec, tuple[Vec, ...], float] | None:
        """Return the largest vertex risk, its vertex, all vertices and error.

        References:
            [EQ-MEAS-CONF-102], [EQ-MEAS-CONF-081].

        """
        nonlocal count
        count += 1
        verts = polyhedron_vertices(region, max_subsets=max_subsets)
        if not verts:
            return None
        best = None
        for v in verts:
            r = polyhedron_specific_risk(
                v,
                tolerance,
                error_covariance,
                prior_mean=prior_mean,
                prior_covariance=prior_covariance,
                lattice_points=lattice_points,
                lattice_copies=lattice_copies,
            )
            if best is None or r.consumer_risk > best[0]:
                best = (r.consumer_risk, v, r.error_estimate)
        assert best is not None
        return best[0], best[1], verts, best[2]

    def gap(parameter: float) -> float:
        """Return the largest vertex risk minus the target (the empty set: ``-target``).

        References:
            [EQ-MEAS-CONF-102].

        """
        found = worst(_shrunk(base, mode, parameter, middle))
        return -target if found is None else found[0] - target

    neutral = 1.0 if mode == "factor" else 0.0
    start = worst(base)
    assert start is not None
    if start[0] <= target:
        return PolyhedronSpecificGuardBand(
            neutral,
            mode,
            base,
            start[0],
            start[1],
            start[2],
            target,
            False,
            start[3],
            middle if mode == "factor" else None,
            count,
        )
    unit = _unit_step(_spd(error_covariance, "error_covariance", k))
    if mode == "factor":
        # the regions shrink to the centre, so one evaluation there decides
        at_centre = polyhedron_specific_risk(
            middle,
            tolerance,
            error_covariance,
            prior_mean=prior_mean,
            prior_covariance=prior_covariance,
            lattice_points=lattice_points,
            lattice_copies=lattice_copies,
        ).consumer_risk
        if at_centre > target:
            raise ValueError(
                "the target cannot be met: the specific risk at the centre of "
                "the region is above it"
            )
    prev, hit = neutral, None
    for j in range(1, 61):
        cand = _candidate(mode, neutral, unit, j, False)
        if gap(cand) <= 0.0:
            hit = cand
            break
        prev = cand
    if hit is None:
        raise ValueError("the target cannot be met by any smaller acceptance region")
    found = brent_root(
        gap,
        min(prev, hit),
        max(prev, hit),
        tolerance=parameter_tolerance * (1.0 if mode == "factor" else unit),
    )
    if not found.converged:
        raise ValueError("the root search did not converge")
    root = found.root
    region = _shrunk(base, mode, root, middle)
    final = worst(region)
    if final is None or abs(final[0] - target) > 1e-6:
        raise ValueError("the target cannot be met by any non-empty acceptance region")
    return PolyhedronSpecificGuardBand(
        root,
        mode,
        region,
        final[0],
        final[1],
        final[2],
        target,
        True,
        final[3],
        middle if mode == "factor" else None,
        count,
    )
