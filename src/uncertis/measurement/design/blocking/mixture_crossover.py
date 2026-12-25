"""Bounded mixtures, Graeco-Latin squares of composite order and crossover trials.

Three groups of exact, standard-library tools complete work package 07 of the
measurement roadmap:

* Scheffe polynomials on a mixture region with lower and upper bounds on the
  components. The lower bounds are removed by the pseudo-components
  ``x'_i = (x_i - L_i) / (1 - L)``, ``L = sum_i L_i`` [EQ-MEAS-DOE-060]; the
  Scheffe fit in pseudo-components equals the fit in the original components
  through an exact linear map of the coefficients [EQ-MEAS-DOE-061]; the
  candidate set (extreme vertices, facet centroids and overall centroid) is
  checked against a brute-force enumeration of all vertices from every choice
  of ``q - 1`` active bound constraints [EQ-MEAS-DOE-062];
* a Graeco-Latin square of any order whose prime-power factors are all at
  least three and are built by :func:`uncertis.measurement.design.mols`, through the
  direct product of orthogonal pairs, in particular order 12 = 3 x 4
  [EQ-MEAS-DOE-063]. Orders that are 2 modulo 4 (6, 10, 14, ...) are refused
  with the reason: the direct product needs a pair for every factor and order
  2 has none (a square of order 10 found by a search is returned by
  :func:`uncertis.measurement.design.graeco_latin_square_search`);
* a crossover analysis with random subject effects by the REML mixed model of
  :mod:`uncertis.stats.inference.regression.mixed_models`, compared with the
  fixed-subject least-squares estimates of
  :mod:`uncertis.measurement.design.blocking.kenward_roger`. The two agree exactly, for
  every variance ratio, when every subject has the same mean of every coded effect
  column [EQ-MEAS-DOE-064].

Assumptions:
    Mixtures: proportions summing to one with ``0 <= L_i <= U_i <= 1``, exact rational
    bounds (a float is read as its shortest decimal), and at most six components for the
    exact coefficient map and eight for the brute-force vertex enumeration. Crossover:
    the additive model of :mod:`uncertis.measurement.design.blocking.crossover` with
    sum-to-zero period, direct and (optionally) first-order carryover effects, and one
    random intercept per subject, independent of independent normal errors.

Common pitfalls:
    - With first-order carryover in the model the subject mean of the coded
      carryover columns depends on the last treatment of the sequence, so the
      subjects carry between-subject information on carryover and the
      random-subject estimates differ from the fixed-subject ones, also in a
      Williams design. The identity needs a model without carryover, in which
      every subject receives every treatment equally often.
    - The fit in the original components is numerically poorer than the fit
      in pseudo-components when the bounds are narrow; the coefficient map
      then gives the original-scale coefficients from the better-conditioned
      fit.
    - Order 6 has no Graeco-Latin square, and orders 10, 14, ... are refused
      here because the direct product does not apply, not because none
      exists; order 10 is returned by the search of
      :mod:`uncertis.measurement.design.blocking.orthogonal_mate_search`.

References:
    [EQ-MEAS-DOE-060], [EQ-MEAS-DOE-061], [EQ-MEAS-DOE-062],
    [EQ-MEAS-DOE-063], [EQ-MEAS-DOE-064], [REF-SCHEFFE-1958],
    [REF-CORNELL-2002], [REF-BATES-ETAL-2015].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import known_number
from uncertis.measurement.design.blocking.crossover import (
    CrossoverDesign,
    _effect_row,
    _invert,
    graeco_latin_pair,
)
from uncertis.measurement.design.blocking.incomplete_blocks import (
    _bounds,
    _exact,
    constrained_mixture_design,
    is_graeco_latin_square,
)
from uncertis.measurement.design.blocking.kenward_roger import (
    analyze_crossover_carryover,
)
from uncertis.measurement.design.factorial.mixtures import (
    ScheffeFit,
    _compositions,
    check_mixture,
    fit_scheffe,
    pseudo_components,
    scheffe_matrix,
    scheffe_terms,
)
from uncertis.numerics.linalg import householder_qr
from uncertis.stats.inference import (
    ContrastTest,
    LinearMixedModelResult,
    fit_linear_mixed_model,
    random_effect,
)

__all__ = [
    "BoundedMixtureCandidates",
    "BoundedScheffeFit",
    "FixedSubjectComparison",
    "GraecoLatinCount",
    "PseudoCoefficientMap",
    "RandomSubjectCrossoverFit",
    "analyze_crossover_random_subjects",
    "bounded_mixture_candidates",
    "compare_with_fixed_subject_ls",
    "count_graeco_latin_pairs",
    "enumerate_vertices_bruteforce",
    "fit_scheffe_bounded",
    "from_pseudo_components",
    "graeco_latin_direct_product",
    "graeco_latin_square",
    "prime_power_factors",
    "pseudo_coefficient_map",
    "subject_mean_spread",
    "to_pseudo_components",
]

Row = tuple[float, ...]
Square = tuple[tuple[int, ...], ...]
Matrix = tuple[tuple[Fraction, ...], ...]

_MAX_MAP_COMPONENTS = 6
_MAX_BRUTE_FORCE_COMPONENTS = 8

# ======================================================================
# Pseudo-components
# ======================================================================


@_equation("EQ-MEAS-DOE-060")
def _exact_lower(lower: Sequence[float | int | Fraction]) -> list[Fraction]:
    """Convert lower bounds to exact fractions and check their sum.

    Args:
        lower: Lower bounds of the components.

    Returns:
        The bounds as fractions.

    Raises:
        ValueError: If fewer than two components are given, a bound is
            negative, or the bounds sum to one or more.

    References:
        [EQ-MEAS-DOE-060]. No other equation is evaluated.

    """
    if len(lower) < 2:
        raise ValueError("a mixture needs at least two components")
    bounds = [_exact(v, "lower bound") for v in lower]
    if min(bounds) < 0 or sum(bounds, Fraction(0)) >= 1:
        raise ValueError("lower bounds must be non-negative with a sum below one")
    return bounds


@_equation("EQ-MEAS-DOE-060")
@_source("REF-CORNELL-2002", where=None, relation="background")
@_scientific_method(
    "uncertis.to_pseudo_components",
    operation="measurement.design.mixture_pseudo_components",
)
def to_pseudo_components(
    rows: Sequence[Sequence[float]],
    lower: Sequence[float],
    *,
    tolerance: float = 1e-12,
) -> tuple[Row, ...]:
    """Map actual proportions to lower pseudo-components.

    With ``L = sum_i L_i < 1`` the pseudo-component of ``x`` is
    ``x'_i = (x_i - L_i) / (1 - L)``; the inverse is
    :func:`from_pseudo_components` (derived here, [EQ-MEAS-DOE-060]).

    Args:
        rows: Proportion rows, each summing to one with ``x_i >= L_i``.
        lower: Lower bound of every component.
        tolerance: Allowed violation of ``x_i >= L_i``.

    Returns:
        Rows of pseudo-components, each summing to one.

    Raises:
        ValueError: If a row is not a mixture, a bound is invalid, the widths
            differ, or a row lies below a lower bound.

    References:
        [EQ-MEAS-DOE-060], [REF-CORNELL-2002].

    """
    known_number(tolerance, "tolerance")
    check_mixture(rows)
    bounds = _exact_lower(lower)
    if len(bounds) != len(rows[0]):
        raise ValueError("one lower bound per component is required")
    low = [float(b) for b in bounds]
    span = 1.0 - math.fsum(low)
    out: list[Row] = []
    for index, row in enumerate(rows):
        shifted = [float(v) - b for v, b in zip(row, low, strict=True)]
        if min(shifted) < -tolerance:
            raise ValueError(f"row {index} lies below a lower bound")
        out.append(tuple(max(v, 0.0) / span for v in shifted))
    return tuple(out)


@_equation("EQ-MEAS-DOE-060")
@_source("REF-CORNELL-2002", where=None, relation="background")
@_scientific_method(
    "uncertis.from_pseudo_components",
    operation="measurement.design.pseudo_component_mapping",
)
def from_pseudo_components(
    rows: Sequence[Sequence[float]], lower: Sequence[float]
) -> tuple[Row, ...]:
    """Map lower pseudo-components back to actual proportions.

    The inverse of :func:`to_pseudo_components`,
    ``x_i = L_i + (1 - L) x'_i`` [EQ-MEAS-DOE-060].

    Args:
        rows: Rows of pseudo-components (each on the simplex).
        lower: Lower bound of every component.

    Returns:
        Rows of actual proportions.

    Raises:
        ValueError: As for :func:`uncertis.measurement.design.pseudo_components`.

    References:
        [EQ-MEAS-DOE-060], [REF-CORNELL-2002].

    """
    return pseudo_components(rows, lower)


# ======================================================================
# Exact coefficient map
# ======================================================================


@_equation("EQ-MEAS-DOE-009")
@_equation("EQ-MEAS-DOE-061")
def _terms_exact(point: Sequence[Fraction], model: str) -> list[Fraction]:
    """Evaluate the Scheffe terms of a point in exact arithmetic.

    Args:
        point: Exact proportions.
        model: Scheffe model name.

    Returns:
        The term values in the order of :func:`scheffe_terms`.

    References:
        [EQ-MEAS-DOE-009], [EQ-MEAS-DOE-061].

    """
    q = len(point)
    values = list(point)
    if model == "linear":
        return values
    pairs = list(itertools.combinations(range(q), 2))
    values += [point[i] * point[j] for i, j in pairs]
    if model == "special_cubic":
        values += [
            point[i] * point[j] * point[k]
            for i, j, k in itertools.combinations(range(q), 3)
        ]
    elif model == "cubic":
        values += [point[i] * point[j] * (point[i] - point[j]) for i, j in pairs]
    return values


@_equation("EQ-MEAS-DOE-061")
def _matmul_exact(
    left: Sequence[Sequence[Fraction]], right: Sequence[Sequence[Fraction]]
) -> list[list[Fraction]]:
    """Multiply two exact matrices.

    Args:
        left: ``a x b`` matrix.
        right: ``b x c`` matrix.

    Returns:
        The ``a x c`` product.

    References:
        [EQ-MEAS-DOE-061]. No other equation is evaluated.

    """
    cols = list(zip(*right, strict=True))
    return [
        [
            sum((a * b for a, b in zip(row, col, strict=True)), Fraction(0))
            for col in cols
        ]
        for row in left
    ]


@dataclass(frozen=True)
class PseudoCoefficientMap:
    """Exact linear map between Scheffe coefficients in two coordinate systems.

    With ``f(x)`` the term vector of a Scheffe model in the actual
    components and ``f(x')`` in the pseudo-components, ``f(x'(x)) = A f(x)``
    for an exact matrix ``A`` and the coefficients satisfy
    ``beta = forward @ beta'`` (derived here, [EQ-MEAS-DOE-061]).

    Args:
        model: Scheffe model name.
        lower: Exact lower bounds.
        terms: Term names.
        forward: Matrix ``M`` with ``beta_actual = M beta_pseudo``.
        inverse: Exact inverse of ``forward``.

    References:
        [EQ-MEAS-DOE-061].

    """

    model: str
    lower: tuple[Fraction, ...]
    terms: tuple[str, ...]
    forward: Matrix
    inverse: Matrix

    @_equation("EQ-MEAS-DOE-061")
    def to_actual(self, coefficients: Sequence[float]) -> tuple[float, ...]:
        """Map pseudo-component coefficients to actual-component ones.

        Args:
            coefficients: Coefficients of the model in pseudo-components.

        Returns:
            ``M beta'``, one value per term.

        Raises:
            ValueError: If the length is wrong.

        References:
            [EQ-MEAS-DOE-061].

        """
        return _apply(self.forward, coefficients)

    @_equation("EQ-MEAS-DOE-061")
    def to_pseudo(self, coefficients: Sequence[float]) -> tuple[float, ...]:
        """Map actual-component coefficients to pseudo-component ones.

        Args:
            coefficients: Coefficients of the model in actual components.

        Returns:
            ``M^-1 beta``, one value per term.

        Raises:
            ValueError: If the length is wrong.

        References:
            [EQ-MEAS-DOE-061].

        """
        return _apply(self.inverse, coefficients)


@_equation("EQ-MEAS-DOE-061")
def _apply(matrix: Matrix, vector: Sequence[float]) -> tuple[float, ...]:
    """Apply an exact matrix to a float vector.

    Args:
        matrix: ``p x p`` exact matrix.
        vector: ``p`` finite values.

    Returns:
        The product as floats.

    Raises:
        ValueError: If the length differs from ``p``.

    References:
        [EQ-MEAS-DOE-061]. No other equation is evaluated.

    """
    if len(vector) != len(matrix):
        raise ValueError("one coefficient per term is required")
    values = [require_finite_real(v, name="coefficient") for v in vector]
    return tuple(
        math.fsum(float(m) * v for m, v in zip(row, values, strict=True))
        for row in matrix
    )


@_equation("EQ-MEAS-DOE-061")
@_source("REF-CORNELL-2002", where=None, relation="background")
@_source("REF-SCHEFFE-1958", where=None, relation="background")
@_scientific_method(
    "uncertis.pseudo_coefficient_map",
    operation="measurement.design.mixture_pseudo_component_coefficient_map",
)
def pseudo_coefficient_map(
    lower: Sequence[float | int | Fraction], model: str = "quadratic"
) -> PseudoCoefficientMap:
    """Build the exact coefficient map between pseudo and actual components.

    Every term of a Scheffe model in the pseudo-components is a polynomial in
    the actual components whose highest-degree part is the matching term of
    the actual-component model, so the two models span the same functions on
    the simplex and the term vectors are related by an exact matrix. The
    matrix is found by solving the exact normal equations on the points of
    the ``{q, 3}`` simplex lattice (which supports every model here) and the
    solution is verified to reproduce all lattice values exactly (derived
    here, [EQ-MEAS-DOE-061]).

    Args:
        lower: Lower bound of every component (sum below one).
        model: ``"linear"``, ``"quadratic"``, ``"special_cubic"`` or
            ``"cubic"``.

    Returns:
        The map and its exact inverse.

    Raises:
        ValueError: If the bounds are invalid, the model is unknown or needs
            more components, or there are more than six components.
        RuntimeError: If the exact solution fails verification (never for a
            valid model).

    References:
        [EQ-MEAS-DOE-061], [REF-SCHEFFE-1958], [REF-CORNELL-2002].

    """
    bounds = _exact_lower(lower)
    q = len(bounds)
    if q > _MAX_MAP_COMPONENTS:
        raise ValueError(
            f"the exact coefficient map supports at most {_MAX_MAP_COMPONENTS} "
            "components"
        )
    names = scheffe_terms(q, model)
    span = 1 - sum(bounds, Fraction(0))
    pseudo_points = [[Fraction(c, 3) for c in comp] for comp in _compositions(3, q)]
    actual_points = [
        [b + span * v for b, v in zip(bounds, point, strict=True)]
        for point in pseudo_points
    ]
    f_actual = [_terms_exact(p, model) for p in actual_points]
    f_pseudo = [_terms_exact(p, model) for p in pseudo_points]
    p = len(names)
    gram = [
        [sum((r[a] * r[b] for r in f_actual), Fraction(0)) for b in range(p)]
        for a in range(p)
    ]
    gram_inverse = _invert(gram)
    if gram_inverse is None:
        raise RuntimeError("the lattice does not support the model")
    cross = _matmul_exact(list(zip(*f_actual, strict=True)), f_pseudo)
    forward = _matmul_exact(gram_inverse, cross)
    if _matmul_exact(f_actual, forward) != f_pseudo:
        raise RuntimeError("the coefficient map does not reproduce the terms")
    inverse = _invert([row[:] for row in forward])
    if inverse is None:
        raise RuntimeError("the coefficient map is singular")
    return PseudoCoefficientMap(
        model,
        tuple(bounds),
        names,
        tuple(tuple(row) for row in forward),
        tuple(tuple(row) for row in inverse),
    )


@dataclass(frozen=True)
class BoundedScheffeFit:
    """Scheffe fit on a bounded mixture region in both coordinate systems.

    Args:
        model: Scheffe model name.
        lower: Lower bounds.
        upper: Upper bounds, or ``None`` when none were given.
        pseudo_fit: Fit in the pseudo-components.
        actual_fit: Fit in the actual components, or ``None`` when that
            model matrix is numerically rank deficient.
        coefficient_map: The exact map of the coefficients.
        mapped_coefficients: ``M beta'``: the actual-component coefficients
            obtained from the pseudo-component fit.
        coefficient_discrepancy: Largest absolute difference between the
            mapped and the directly fitted coefficients (``nan`` when
            ``actual_fit`` is ``None``).
        fitted_discrepancy: Largest absolute difference between the fitted
            responses of the two fits (``nan`` when ``actual_fit`` is
            ``None``).

    References:
        [EQ-MEAS-DOE-061].

    """

    model: str
    lower: tuple[float, ...]
    upper: tuple[float, ...] | None
    pseudo_fit: ScheffeFit
    actual_fit: ScheffeFit | None
    coefficient_map: PseudoCoefficientMap
    mapped_coefficients: tuple[float, ...]
    coefficient_discrepancy: float
    fitted_discrepancy: float

    @_equation("EQ-MEAS-DOE-061")
    def predict(self, point: Sequence[float]) -> float:
        """Return the fitted response at an actual-component point.

        Args:
            point: Actual proportions summing to one.

        Returns:
            The prediction of the pseudo-component fit.

        References:
            [EQ-MEAS-DOE-061].

        """
        return self.pseudo_fit.predict(to_pseudo_components([point], self.lower)[0])


@_equation("EQ-MEAS-DOE-060")
@_equation("EQ-MEAS-DOE-061")
@_source("REF-SCHEFFE-1958", where=None, relation="background")
@_scientific_method(
    "uncertis.fit_scheffe_bounded", operation="measurement.design.bounded_scheffe_fit"
)
def fit_scheffe_bounded(
    rows: Sequence[Sequence[float]],
    response: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float] | None = None,
    model: str = "quadratic",
) -> BoundedScheffeFit:
    """Fit a Scheffe polynomial on a bounded mixture region.

    The fit is made in the pseudo-components and, for comparison, directly in
    the actual components; the exact coefficient map of
    :func:`pseudo_coefficient_map` turns the first into the second
    [EQ-MEAS-DOE-061].

    Args:
        rows: Design rows in actual proportions.
        response: One response per row.
        lower: Lower bound of every component.
        upper: Optional upper bounds; rows outside ``[L, U]`` are refused.
        model: Scheffe model name.

    Returns:
        The two fits, the map and the discrepancies.

    Raises:
        ValueError: If a row is outside the bounds, the model is not
            supported by the design (rank deficiency in the pseudo-components),
            or an argument is invalid.

    References:
        [EQ-MEAS-DOE-060], [EQ-MEAS-DOE-061], [REF-SCHEFFE-1958].

    """
    pseudo_rows = to_pseudo_components(rows, lower)
    if upper is not None:
        if len(upper) != len(lower):
            raise ValueError("upper and lower must have the same length")
        for index, row in enumerate(rows):
            for v, lo, hi in zip(row, lower, upper, strict=True):
                if not float(lo) - 1e-12 <= float(v) <= float(hi) + 1e-12:
                    raise ValueError(f"row {index} lies outside the stated bounds")
    pseudo_fit = fit_scheffe(pseudo_rows, response, model)
    cmap = pseudo_coefficient_map(lower, model)
    mapped = cmap.to_actual(pseudo_fit.coefficients)
    actual_fit: ScheffeFit | None
    try:
        actual_fit = fit_scheffe(rows, response, model)
    except ValueError:
        actual_fit = None
    if actual_fit is None:
        coefficient_gap = math.nan
        fitted_gap = math.nan
    else:
        coefficient_gap = max(
            abs(a - b) for a, b in zip(mapped, actual_fit.coefficients, strict=True)
        )
        fitted_gap = max(
            abs(a - b)
            for a, b in zip(pseudo_fit.fitted, actual_fit.fitted, strict=True)
        )
    return BoundedScheffeFit(
        model,
        tuple(float(v) for v in lower),
        None if upper is None else tuple(float(v) for v in upper),
        pseudo_fit,
        actual_fit,
        cmap,
        mapped,
        coefficient_gap,
        fitted_gap,
    )


# ======================================================================
# Vertices of a bounded region
# ======================================================================


@_equation("EQ-MEAS-DOE-062")
@_source("REF-CORNELL-2002", where=None, relation="background")
@_scientific_method(
    "uncertis.enumerate_vertices_bruteforce",
    operation="measurement.design.bounded_mixture_vertex_enumeration",
)
def enumerate_vertices_bruteforce(
    lower: Sequence[float | int | Fraction], upper: Sequence[float | int | Fraction]
) -> tuple[tuple[Fraction, ...], ...]:
    """List every vertex of ``{L <= x <= U, sum x = 1}`` by active constraints.

    A vertex of the region (a polytope in the hyperplane ``sum x = 1``) has
    ``q - 1`` linearly independent active bound constraints. Every choice of
    ``q - 1`` of the ``2 q`` constraints ``x_i = L_i`` and ``x_i = U_i`` is
    solved together with ``sum x = 1`` in exact arithmetic and the solution
    is kept when it satisfies all bounds. This does not use the shortcut of
    :func:`uncertis.measurement.design.extreme_vertices` (derived here,
    [EQ-MEAS-DOE-062]).

    Args:
        lower: Lower bounds.
        upper: Upper bounds.

    Returns:
        Distinct vertices as exact fractions in lexicographic order; empty
        when the region is empty.

    Raises:
        ValueError: If the bounds are malformed or there are more than eight
            components.

    References:
        [EQ-MEAS-DOE-062], [REF-CORNELL-2002].

    """
    lo, hi = _bounds(lower, upper)
    q = len(lo)
    if q > _MAX_BRUTE_FORCE_COMPONENTS:
        raise ValueError(
            f"the brute-force enumeration supports at most "
            f"{_MAX_BRUTE_FORCE_COMPONENTS} components"
        )
    constraints = [(i, side) for i in range(q) for side in (0, 1)]
    found: set[tuple[Fraction, ...]] = set()
    for chosen in itertools.combinations(constraints, q - 1):
        matrix = [[Fraction(int(c == i)) for c in range(q)] for i, _ in chosen] + [
            [Fraction(1)] * q
        ]
        inverse = _invert(matrix)
        if inverse is None:
            continue
        rhs = [hi[i] if side else lo[i] for i, side in chosen] + [Fraction(1)]
        point = tuple(
            sum((a * b for a, b in zip(row, rhs, strict=True)), Fraction(0))
            for row in inverse
        )
        if all(a <= v <= b for v, a, b in zip(point, lo, hi, strict=True)):
            found.add(point)
    return tuple(sorted(found))


@dataclass(frozen=True)
class BoundedMixtureCandidates:
    """Candidate points of a bounded mixture region and their checks.

    Args:
        lower: Lower bounds.
        upper: Upper bounds.
        model: Scheffe model the candidate set is checked against.
        vertices: Extreme vertices from
            :func:`uncertis.measurement.design.constrained_mixture_design`.
        brute_force_vertices: Vertices from
            :func:`enumerate_vertices_bruteforce`, exact.
        vertices_agree: Whether the two vertex sets are equal exactly.
        pseudo_vertices: The vertices in pseudo-components.
        pseudo_upper: Upper bounds of the pseudo-component region,
            ``(U_i - L_i) / (1 - L)``.
        candidate_points: Vertices, facet centroids and the overall centroid.
        n_terms: Number of terms of the model.
        supports_model: Whether the candidate points give a full-rank model
            matrix for the Scheffe model.

    References:
        [EQ-MEAS-DOE-062].

    """

    lower: tuple[float, ...]
    upper: tuple[float, ...]
    model: str
    vertices: tuple[Row, ...]
    brute_force_vertices: tuple[tuple[Fraction, ...], ...]
    vertices_agree: bool
    pseudo_vertices: tuple[Row, ...]
    pseudo_upper: tuple[float, ...]
    candidate_points: tuple[Row, ...]
    n_terms: int
    supports_model: bool


@_equation("EQ-MEAS-DOE-062")
@_source("REF-CORNELL-2002", where=None, relation="background")
@_scientific_method(
    "uncertis.bounded_mixture_candidates",
    operation="measurement.design.bounded_mixture_candidate_set",
)
def bounded_mixture_candidates(
    lower: Sequence[float | int | Fraction],
    upper: Sequence[float | int | Fraction],
    model: str = "quadratic",
) -> BoundedMixtureCandidates:
    """Build the candidate set of a bounded mixture region and check it.

    The candidate set is the extreme vertices, the facet centroids and the
    overall centroid of :func:`uncertis.measurement.design.constrained_mixture_design`.
    The vertices are compared with the brute-force enumeration, mapped to
    pseudo-components, and the set is checked to support the Scheffe model
    by the rank of its model matrix [EQ-MEAS-DOE-062].

    Args:
        lower: Lower bounds (sum below one).
        upper: Upper bounds.
        model: Scheffe model name.

    Returns:
        The vertices, the checks and the candidate set.

    Raises:
        ValueError: If the bounds are malformed, infeasible, sum to one or
            more on the lower side, or the model is unknown.

    References:
        [EQ-MEAS-DOE-062], [REF-CORNELL-2002].

    """
    design = constrained_mixture_design(lower, upper)
    bounds_lo, bounds_hi = _bounds(lower, upper)
    if sum(bounds_lo, Fraction(0)) >= 1:
        raise ValueError("the lower bounds sum to one: no pseudo-components exist")
    brute = enumerate_vertices_bruteforce(lower, upper)
    agree = tuple(sorted(design.vertices_exact)) == brute
    span = 1 - sum(bounds_lo, Fraction(0))
    pseudo = tuple(
        tuple(float((v - b) / span) for v, b in zip(vertex, bounds_lo, strict=True))
        for vertex in design.vertices_exact
    )
    pseudo_upper = tuple(
        float((h - b) / span) for h, b in zip(bounds_hi, bounds_lo, strict=True)
    )
    points = design.design_points()
    terms = scheffe_terms(len(bounds_lo), model)
    supports = False
    if len(points) >= len(terms):
        supports = householder_qr(scheffe_matrix(points, model)).full_rank
    return BoundedMixtureCandidates(
        design.lower,
        design.upper,
        model,
        design.vertices,
        brute,
        agree,
        pseudo,
        pseudo_upper,
        points,
        len(terms),
        bool(supports),
    )


# ======================================================================
# Graeco-Latin squares by the direct product
# ======================================================================


@_equation("EQ-MEAS-DOE-063")
@_scientific_method(
    "uncertis.prime_power_factors",
    operation="measurement.design.prime_power_factorization",
)
def prime_power_factors(order: int) -> tuple[int, ...]:
    """Split an order into its prime-power factors.

    Args:
        order: An integer at least two.

    Returns:
        The factors ``p^k`` with ``p^k`` exactly dividing the order, by
        increasing prime; their product is the order.

    Raises:
        TypeError: If ``order`` is not an integer.
        ValueError: If ``order < 2``.

    References:
        [EQ-MEAS-DOE-063]. No other equation is evaluated.

    """
    if isinstance(order, bool) or not isinstance(order, int):
        raise TypeError("order must be an integer")
    if order < 2:
        raise ValueError("order must be at least two")
    rest, p = order, 2
    factors: list[int] = []
    while p * p <= rest:
        if rest % p == 0:
            power = 1
            while rest % p == 0:
                rest //= p
                power *= p
            factors.append(power)
        p += 1
    if rest > 1:
        factors.append(rest)
    return tuple(factors)


@_equation("EQ-MEAS-DOE-018")
@_equation("EQ-MEAS-DOE-063")
@_scientific_method(
    "uncertis.graeco_latin_direct_product",
    operation="measurement.design.graeco_latin_composite_order_construction",
)
def graeco_latin_direct_product(
    first: tuple[Square, Square], second: tuple[Square, Square]
) -> tuple[Square, Square]:
    """Return the direct product of two orthogonal pairs of Latin squares.

    For pairs ``(A1, A2)`` of order ``m`` and ``(B1, B2)`` of order ``k``,
    index the rows and columns of the product by pairs ``(i1, i2)`` and
    ``(j1, j2)`` as ``i1 k + i2`` and ``j1 k + j2`` and put
    ``L_c((i1, i2), (j1, j2)) = A_c(i1, j1) k + B_c(i2, j2)`` for
    ``c = 1, 2``. Each ``L_c`` is Latin because both coordinates are
    permutations along every row and column, and the pair is orthogonal
    because the ``m^2`` pairs of ``A`` and the ``k^2`` pairs of ``B`` combine
    into ``(m k)^2`` distinct pairs (derived here, [EQ-MEAS-DOE-063]). The
    result is counted before it is returned.

    Args:
        first: An orthogonal pair of order ``m``.
        second: An orthogonal pair of order ``k``.

    Returns:
        Two orthogonal Latin squares of order ``m k`` with symbols
        ``0 .. m k - 1``.

    Raises:
        ValueError: If an input is not an orthogonal pair.
        RuntimeError: If the product fails the pair count (never for valid
            inputs).

    References:
        [EQ-MEAS-DOE-063], [EQ-MEAS-DOE-018].

    """
    if not is_graeco_latin_square(*first) or not is_graeco_latin_square(*second):
        raise ValueError("each factor must be an orthogonal pair of Latin squares")
    m, k = len(first[0]), len(second[0])
    n = m * k

    def product(a: Square, b: Square) -> Square:
        """Combine two squares into the product square.

        Args:
            a: Square of order ``m``.
            b: Square of order ``k``.

        Returns:
            The square of order ``m k`` with entry ``a k + b`` at the paired
            cell.

        References:
            [EQ-MEAS-DOE-063]. No other equation is evaluated.

        """
        return tuple(
            tuple(a[r // k][c // k] * k + b[r % k][c % k] for c in range(n))
            for r in range(n)
        )

    result = (product(first[0], second[0]), product(first[1], second[1]))
    if not is_graeco_latin_square(*result):
        raise RuntimeError("the direct product is not a Graeco-Latin square")
    return result


@_equation("EQ-MEAS-DOE-032")
@_equation("EQ-MEAS-DOE-063")
@_scientific_method(
    "uncertis.graeco_latin_square",
    operation="measurement.design.graeco_latin_construction",
)
def graeco_latin_square(order: int) -> tuple[Square, Square]:
    """Return a Graeco-Latin square of an order built from prime-power factors.

    A prime power at least 3 is built by :func:`uncertis.measurement.design.mols`
    (orders 3, 4, 5, 7, 8, 9 and the primes); a composite order is the direct
    product of the pairs of its prime-power factors (12 = 3 x 4, 15 = 3 x 5,
    20 = 4 x 5, ...) [EQ-MEAS-DOE-063].

    Args:
        order: The order.

    Returns:
        Two orthogonal Latin squares with symbols ``0 .. order - 1``.

    Raises:
        TypeError: If ``order`` is not an integer.
        ValueError: If the order is below three, is 2 modulo 4 (the factor 2
            has no orthogonal pair, so the direct product does not apply and
            no other construction is implemented; for order 6 no Graeco-Latin
            square exists, a result quoted and not re-derived here), or a
            prime-power factor is not constructed.

    References:
        [EQ-MEAS-DOE-063], [EQ-MEAS-DOE-032].

    """
    factors = prime_power_factors(order)
    if order < 3:
        raise ValueError(f"order {order} has no pair of orthogonal Latin squares")
    if order % 4 == 2:
        extra = (
            "; no Graeco-Latin square of order 6 exists (Tarry's result, "
            "quoted and not re-derived here)"
            if order == 6
            else ""
        )
        raise ValueError(
            f"order {order} is not constructed here: it has the prime-power "
            "factor 2, which has no orthogonal pair, so the direct product "
            f"does not apply and no other construction is implemented{extra}; "
            "graeco_latin_square_search searches the orders 2 modulo 4 above 6"
        )
    pairs = [graeco_latin_pair(f) for f in sorted(factors)]
    result = pairs[0]
    for pair in pairs[1:]:
        result = graeco_latin_direct_product(result, pair)
    return result


@dataclass(frozen=True)
class GraecoLatinCount:
    """Count of the symbol pairs of two squares.

    Args:
        order: Order ``n``.
        cells: Number of cells ``n^2``.
        distinct_pairs: Number of distinct (Latin, Greek) symbol pairs.
        min_multiplicity: Smallest number of cells carrying one pair.
        max_multiplicity: Largest number of cells carrying one pair.
        latin_rows: Whether every row of both squares holds each symbol once.
        latin_columns: Whether every column of both squares holds each symbol
            once.
        exactly_once: Whether every one of the ``n^2`` possible pairs occurs
            exactly once.

    References:
        [EQ-MEAS-DOE-063].

    """

    order: int
    cells: int
    distinct_pairs: int
    min_multiplicity: int
    max_multiplicity: int
    latin_rows: bool
    latin_columns: bool
    exactly_once: bool


@_equation("EQ-MEAS-DOE-063")
@_scientific_method(
    "uncertis.count_graeco_latin_pairs",
    operation="measurement.design.graeco_latin_pair_count",
)
def count_graeco_latin_pairs(
    latin: Sequence[Sequence[int]], greek: Sequence[Sequence[int]]
) -> GraecoLatinCount:
    """Count how often each (Latin, Greek) symbol pair occurs.

    Args:
        latin: Square with symbols ``0 .. n - 1``.
        greek: Square of the same order with symbols ``0 .. n - 1``.

    Returns:
        The counts. A Graeco-Latin square has every pair exactly once.

    Raises:
        ValueError: If the squares are not ``n x n`` of the same order.

    References:
        [EQ-MEAS-DOE-063].

    """
    n = len(latin)
    if n == 0 or len(greek) != n:
        raise ValueError("both squares must be non-empty and of the same order")
    for square in (latin, greek):
        if any(len(row) != n for row in square):
            raise ValueError("both squares must be n x n")
    counts: dict[tuple[int, int], int] = {}
    for i in range(n):
        for j in range(n):
            key = (latin[i][j], greek[i][j])
            counts[key] = counts.get(key, 0) + 1
    symbols = set(range(n))

    def rows_ok(square: Sequence[Sequence[int]]) -> bool:
        """Check that every row holds each symbol once.

        Args:
            square: An ``n x n`` square.

        Returns:
            ``True`` when every row is a permutation of the symbols.

        References:
            [EQ-MEAS-DOE-063]. No other equation is evaluated.

        """
        return all(set(row) == symbols and len(set(row)) == n for row in square)

    def columns_ok(square: Sequence[Sequence[int]]) -> bool:
        """Check that every column holds each symbol once.

        Args:
            square: An ``n x n`` square.

        Returns:
            ``True`` when every column is a permutation of the symbols.

        References:
            [EQ-MEAS-DOE-063]. No other equation is evaluated.

        """
        return all({square[i][j] for i in range(n)} == symbols for j in range(n))

    return GraecoLatinCount(
        n,
        n * n,
        len(counts),
        min(counts.values()),
        max(counts.values()),
        rows_ok(latin) and rows_ok(greek),
        columns_ok(latin) and columns_ok(greek),
        len(counts) == n * n and max(counts.values()) == 1,
    )


# ======================================================================
# Crossover trials with random subject effects
# ======================================================================


@_equation("EQ-MEAS-DOE-064")
def _coded_rows(design: CrossoverDesign, carryover: bool) -> list[list[list[int]]]:
    """Return the coded effect columns of every observation, by subject.

    Args:
        design: The sequences.
        carryover: Whether first-order carryover columns are included.

    Returns:
        For each subject, one coded row per period holding the period,
        direct and (optionally) carryover sum-to-zero columns.

    References:
        [EQ-MEAS-DOE-064]. No other equation is evaluated.

    """
    t, periods = design.treatments, design.periods
    out: list[list[list[int]]] = []
    for seq in design.sequences:
        rows: list[list[int]] = []
        for j, treatment in enumerate(seq):
            row = _effect_row(j, periods) + _effect_row(treatment, t)
            if carryover:
                row += _effect_row(seq[j - 1] if j > 0 else None, t)
            rows.append(row)
        out.append(rows)
    return out


@_equation("EQ-MEAS-DOE-064")
@_scientific_method(
    "uncertis.subject_mean_spread",
    operation="measurement.design.crossover_subject_balance",
)
def subject_mean_spread(
    design: CrossoverDesign, *, carryover: bool = False
) -> Fraction:
    """Return the spread of the subject means of the coded effect columns.

    For every period, direct and (optionally) first-order carryover column
    in the sum-to-zero coding, the mean over the periods of each subject is
    computed exactly; the result is the largest difference between the
    subject means of one column. It is zero exactly when every subject has
    the same mean of every column, the condition of the identity
    [EQ-MEAS-DOE-064].

    Args:
        design: The sequences.
        carryover: Whether carryover columns are included.

    Returns:
        The spread as an exact fraction.

    References:
        [EQ-MEAS-DOE-064].

    """
    coded = _coded_rows(design, carryover)
    periods = design.periods
    width = len(coded[0][0])
    spread = Fraction(0)
    for c in range(width):
        means = [Fraction(sum(row[c] for row in rows), periods) for rows in coded]
        spread = max(spread, max(means) - min(means))
    return spread


@_equation("EQ-MEAS-DOE-064")
def _complete(free: Sequence[float]) -> tuple[float, ...]:
    """Complete a sum-to-zero vector from its free coordinates.

    Args:
        free: The first ``m - 1`` coordinates.

    Returns:
        All ``m`` coordinates, summing to zero.

    References:
        [EQ-MEAS-DOE-064]. No other equation is evaluated.

    """
    return (*free, -math.fsum(free))


@_equation("EQ-MEAS-DOE-064")
def _completed_factor(
    covariance: Sequence[Sequence[float]], offset: int, levels: int, scale: float
) -> tuple[tuple[float, ...], ...]:
    """Return ``T C T' / scale`` for a sum-to-zero effect block.

    Args:
        covariance: Covariance of the fixed effects.
        offset: Column of the first free coordinate.
        levels: Number of levels ``m`` (``m - 1`` free coordinates).
        scale: Residual variance to divide by.

    Returns:
        The ``m x m`` covariance factor of the completed effect vector.

    References:
        [EQ-MEAS-DOE-064]. No other equation is evaluated.

    """
    m = levels
    comp = [[float(i == j) for j in range(m - 1)] for i in range(m - 1)]
    comp.append([-1.0] * (m - 1))
    block = [
        [covariance[offset + a][offset + b] for b in range(m - 1)] for a in range(m - 1)
    ]
    return tuple(
        tuple(
            math.fsum(
                comp[i][a] * block[a][b] * comp[j][b]
                for a in range(m - 1)
                for b in range(m - 1)
            )
            / scale
            for j in range(m)
        )
        for i in range(m)
    )


@dataclass(frozen=True)
class RandomSubjectCrossoverFit:
    """Crossover fit with a random intercept for every subject.

    The model is ``y = mu + p_j + tau_d(i,j) [+ lambda_d(i,j-1)] + s_i + e``
    with sum-to-zero period, direct and carryover effects, ``s_i`` independent
    ``N(0, sigma_s^2)`` and errors ``N(0, sigma^2)``, fitted by REML or ML
    [EQ-MEAS-DOE-064].

    Args:
        method: ``"REML"`` or ``"ML"``.
        carryover_in_model: Whether first-order carryover is modelled.
        mu: Overall mean.
        period: Period effects (sum zero).
        direct: Direct effects (sum zero).
        carryover: Carryover effects (empty when not modelled).
        direct_factor: ``Cov(direct) / sigma^2`` (``t x t``).
        carryover_factor: ``Cov(carryover) / sigma^2`` (empty when not
            modelled).
        residual_variance: ``sigma^2``.
        subject_variance: ``sigma_s^2``.
        subject_spread: Exact :func:`subject_mean_spread` of the design.
        subject_balanced: Whether the spread is zero, the condition under
            which the estimates equal the fixed-subject least-squares ones.
        singular: Whether the subject variance is on the boundary.
        converged: Whether the optimizer converged.
        mixed: The underlying :class:`LinearMixedModelResult`.

    References:
        [EQ-MEAS-DOE-064].

    """

    method: str
    carryover_in_model: bool
    mu: float
    period: tuple[float, ...]
    direct: tuple[float, ...]
    carryover: tuple[float, ...]
    direct_factor: tuple[tuple[float, ...], ...]
    carryover_factor: tuple[tuple[float, ...], ...]
    residual_variance: float
    subject_variance: float
    subject_spread: Fraction
    subject_balanced: bool
    singular: bool
    converged: bool
    mixed: LinearMixedModelResult

    @_equation("EQ-MEAS-DOE-064")
    def _difference(self, offset: int, levels: int, a: int, b: int) -> ContrastTest:
        """Test a difference of two sum-to-zero effects.

        Args:
            offset: Column of the first free coordinate of the effect.
            levels: Number of levels.
            a: First level.
            b: Second level.

        Returns:
            The t test of ``effect_a - effect_b`` on the Satterthwaite df.

        Raises:
            ValueError: If an index is out of range or ``a == b``.

        References:
            [EQ-MEAS-DOE-064].

        """
        if not (0 <= a < levels and 0 <= b < levels) or a == b:
            raise ValueError("two different treatment indices in range are required")
        weights = [0.0] * len(self.mixed.coefficients)
        row_a, row_b = _effect_row(a, levels), _effect_row(b, levels)
        for k in range(levels - 1):
            weights[offset + k] = float(row_a[k] - row_b[k])
        return self.mixed.test_contrast(weights)

    @_equation("EQ-MEAS-DOE-064")
    def direct_difference(self, a: int, b: int) -> ContrastTest:
        """Test the difference of two direct effects.

        Args:
            a: First treatment.
            b: Second treatment.

        Returns:
            The estimate of ``tau_a - tau_b`` with its standard error,
            Satterthwaite degrees of freedom and p-value.

        Raises:
            ValueError: If an index is out of range or ``a == b``.

        References:
            [EQ-MEAS-DOE-064].

        """
        levels = len(self.direct)
        offset = 1 + (len(self.period) - 1)
        return self._difference(offset, levels, a, b)

    @_equation("EQ-MEAS-DOE-064")
    def carryover_difference(self, a: int, b: int) -> ContrastTest:
        """Test the difference of two carryover effects.

        Args:
            a: First treatment.
            b: Second treatment.

        Returns:
            The estimate of ``lambda_a - lambda_b`` with its test.

        Raises:
            ValueError: If carryover is not modelled or an index is invalid.

        References:
            [EQ-MEAS-DOE-064].

        """
        if not self.carryover_in_model:
            raise ValueError("carryover is not in this model")
        levels = len(self.direct)
        offset = 1 + (len(self.period) - 1) + (levels - 1)
        return self._difference(offset, levels, a, b)


@_equation("EQ-MEAS-DOE-064")
@_source(
    "REF-BATES-ETAL-2015",
    where="arXiv:1406.5823, Section 1.1, Eq. (2)",
    review="equation_read",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_scientific_method(
    "uncertis.analyze_crossover_random_subjects",
    operation="measurement.design.crossover_random_subject_analysis",
)
def analyze_crossover_random_subjects(
    design: CrossoverDesign,
    responses: Sequence[Sequence[float]],
    *,
    carryover: bool = False,
    method: str = "REML",
    tolerance: float = 1e-9,
) -> RandomSubjectCrossoverFit:
    """Fit a crossover model with a random intercept per subject.

    The fixed effects are coded as in
    :func:`uncertis.measurement.design.analyze_crossover` (sum to zero) and the model is
    fitted by
    :func:`uncertis.stats.inference.fit_linear_mixed_model` with one random
    intercept per subject [EQ-MEAS-DOE-064]. Derived identity: let ``Q``
    project out the subject means and ``X_e`` hold the coded effect
    columns. With a random subject intercept the generalized least-squares
    estimate of the effects solves ``(X_e' Q X_e + r X_e' P X_e) b = X_e' Q y
    + r X_e' P y`` for a weight ``r`` that depends on the variance ratio,
    where ``P`` is centred subject averaging. When every subject has the same
    mean of every column of ``X_e``, ``P X_e = 0`` and the estimate is the
    within-subject one for every ``r``, so it equals the fixed-subject least
    squares estimate; this holds for a model without carryover in which every
    subject receives each treatment equally often, and fails in general when
    carryover is modelled (see :func:`subject_mean_spread`).

    Args:
        design: Sequences of the subjects.
        responses: One row of responses per subject, one value per period.
        carryover: Whether to include first-order carryover effects.
        method: ``"REML"`` (default) or ``"ML"``.
        tolerance: Optimizer tolerance of the mixed-model fit.

    Returns:
        The fit with the balance condition recorded.

    Raises:
        ValueError: If the responses do not match the design or are not
            finite, or the fixed effects are not estimable (rank deficient
            design).

    References:
        [EQ-MEAS-DOE-064], [REF-BATES-ETAL-2015, arXiv:1406.5823, Section 1.1, Eq. (2)].

    """
    t, subjects, periods = design.treatments, design.subjects, design.periods
    if len(responses) != subjects or any(len(r) != periods for r in responses):
        raise ValueError("responses must have one row per subject and period")
    coded = _coded_rows(design, carryover)
    x: list[list[float]] = []
    y: list[float] = []
    groups: list[int] = []
    for i in range(subjects):
        for j in range(periods):
            value = float(responses[i][j])
            if not math.isfinite(value):
                raise ValueError("responses must be finite")
            x.append([1.0, *(float(v) for v in coded[i][j])])
            y.append(value)
            groups.append(i)
    names = (
        ["(Intercept)"]
        + [f"period{k + 1}" for k in range(periods - 1)]
        + [f"direct{k + 1}" for k in range(t - 1)]
        + ([f"carryover{k + 1}" for k in range(t - 1)] if carryover else [])
    )
    result = fit_linear_mixed_model(
        x,
        y,
        random_effect(groups, name="subject"),
        method=method,
        column_names=names,
        tolerance=tolerance,
    )
    beta = result.coefficients
    o_d = 1 + (periods - 1)
    o_c = o_d + (t - 1)
    sigma2 = result.residual_variance
    spread = subject_mean_spread(design, carryover=carryover)
    return RandomSubjectCrossoverFit(
        method=method,
        carryover_in_model=carryover,
        mu=beta[0],
        period=_complete(beta[1:o_d]),
        direct=_complete(beta[o_d:o_c]),
        carryover=_complete(beta[o_c : o_c + t - 1]) if carryover else (),
        direct_factor=_completed_factor(result.covariance, o_d, t, sigma2),
        carryover_factor=(
            _completed_factor(result.covariance, o_c, t, sigma2) if carryover else ()
        ),
        residual_variance=sigma2,
        subject_variance=result.variance_components[0].covariance[0][0],
        subject_spread=spread,
        subject_balanced=spread == 0,
        singular=result.singular,
        converged=result.converged,
        mixed=result,
    )


@dataclass(frozen=True)
class FixedSubjectComparison:
    """Differences between random-subject and fixed-subject estimates.

    Args:
        max_direct_difference: Largest absolute difference of the direct
            effects.
        max_period_difference: Largest absolute difference of the period
            effects.
        max_carryover_difference: Largest absolute difference of the
            carryover effects (zero when not modelled).
        mu_difference: Absolute difference of the overall means.
        max_factor_difference: Largest absolute difference of the direct
            covariance factors.
        sigma2_difference: Absolute difference of the residual variance
            estimates, or ``None`` when the fixed-subject fit has no
            residual degrees of freedom.

    References:
        [EQ-MEAS-DOE-064].

    """

    max_direct_difference: float
    max_period_difference: float
    max_carryover_difference: float
    mu_difference: float
    max_factor_difference: float
    sigma2_difference: float | None


@_equation("EQ-MEAS-DOE-052")
@_equation("EQ-MEAS-DOE-064")
@_scientific_method(
    "uncertis.compare_with_fixed_subject_ls",
    operation="measurement.design.random_subject_comparison",
)
def compare_with_fixed_subject_ls(
    design: CrossoverDesign,
    responses: Sequence[Sequence[float]],
    fit: RandomSubjectCrossoverFit,
) -> FixedSubjectComparison:
    """Compare a random-subject fit with exact fixed-subject least squares.

    The reference is :func:`uncertis.measurement.design.analyze_crossover_carryover`
    with ``max_order`` 1 when the fit models carryover and 0 otherwise, an
    exact rational least-squares solution with subject effects as fixed
    effects [EQ-MEAS-DOE-064].

    Args:
        design: Sequences of the subjects.
        responses: The responses used for ``fit``.
        fit: The random-subject fit.

    Returns:
        The largest differences.

    Raises:
        ValueError: If the fixed-subject effects are not estimable.

    References:
        [EQ-MEAS-DOE-064], [EQ-MEAS-DOE-052].

    """
    ls = analyze_crossover_carryover(
        design, responses, max_order=1 if fit.carryover_in_model else 0
    )

    def gap(a: Sequence[float], b: Sequence[float]) -> float:
        """Return the largest absolute difference of two vectors.

        Args:
            a: First vector.
            b: Second vector.

        Returns:
            ``max |a - b|``, zero for empty vectors.

        References:
            [EQ-MEAS-DOE-064]. No other equation is evaluated.

        """
        return max((abs(u - v) for u, v in zip(a, b, strict=True)), default=0.0)

    t = design.treatments
    factor_gap = max(
        abs(fit.direct_factor[a][b] - float(ls.direct_factor[a][b]))
        for a in range(t)
        for b in range(t)
    )
    return FixedSubjectComparison(
        gap(fit.direct, ls.direct),
        gap(fit.period, ls.period),
        gap(fit.carryover, ls.carryover1),
        abs(fit.mu - ls.mu),
        factor_gap,
        None if ls.sigma2 is None else abs(fit.residual_variance - ls.sigma2),
    )
