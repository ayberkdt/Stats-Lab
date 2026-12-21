"""B-spline bases, P-splines, and cubic smoothing splines.

- :func:`bspline_basis` evaluates every B-spline of a knot vector at one
  point by the de Boor-Cox recursion (EQ-SMOOTH-001).
- :func:`fit_pspline` fits a penalized regression spline: a rich B-spline
  basis on equally spaced knots with a difference penalty on adjacent
  coefficients (Eilers and Marx 1996; EQ-SMOOTH-002).
- :func:`fit_smoothing_spline` fits the natural cubic spline that minimizes
  ``sum w_i (y_i - g(x_i))^2 + lambda int g''(x)^2 dx`` in ``O(n)`` by the
  Reinsch algorithm (EQ-SMOOTH-007), with traces and leverages from the
  Hutchinson-de Hoog band inverse (EQ-SMOOTH-008).

In both, ``lambda`` is fixed by the caller or chosen by minimizing GCV
(EQ-SMOOTH-004) or REML (EQ-SMOOTH-005); the fit reports its effective
degrees of freedom (EQ-SMOOTH-003) and Bayesian pointwise confidence bands
(EQ-SMOOTH-006).

References:
    [REF-DE-BOOR-1972], [REF-EILERS-MARX-1996], [REF-WOOD-2017],
    [REF-REINSCH-1967], [REF-GREEN-SILVERMAN-1994],
    [REF-HUTCHINSON-DEHOOG-1985], [REF-CRAVEN-WAHBA-1979], [REF-WOOD-2011],
    [REF-WAHBA-1983], [REF-NYCHKA-1988].

"""

from __future__ import annotations

import bisect
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import coerce_finite_sample
from uncertis.core.validation import (
    require_finite_real,
    require_non_negative_integer,
)
from uncertis.numerics.linalg import Matrix, Vector, dot, matvec
from uncertis.stats.inference.smoothing._penalized import (
    PenalizedProblem,
    check_method,
    minimize_log_scalar,
    select_smoothing,
)

__all__ = [
    "PSplineFit",
    "SmoothBand",
    "SmoothingSplineFit",
    "bspline_basis",
    "bspline_design_matrix",
    "difference_penalty",
    "fit_pspline",
    "fit_smoothing_spline",
    "uniform_knots",
]


# ---------------------------------------------------------------------------
# B-spline basis
# ---------------------------------------------------------------------------


@_source("REF-DE-BOOR-1972", where=None, relation="background")
def _check_knots(
    knots: Iterable[object], degree: object
) -> tuple[tuple[float, ...], int]:
    """Validate a knot vector and a degree.

    References:
        [REF-DE-BOOR-1972]. No equation is evaluated.

    """
    p = require_non_negative_integer(degree, name="degree")
    t = coerce_finite_sample(knots, name="knots")
    if any(b < a for a, b in zip(t, t[1:], strict=False)):
        raise ValueError("knots must be non-decreasing")
    if len(t) < 2 * p + 2:
        raise ValueError("a degree-p spline needs at least 2p + 2 knots")
    if not t[p] < t[len(t) - p - 1]:
        raise ValueError("the knot domain [t_p, t_(m-p-1)] must have positive length")
    if any(t[i + p + 1] <= t[i] for i in range(len(t) - p - 1)):
        raise ValueError("no knot may be repeated more than degree + 1 times")
    return t, p


@_equation("EQ-SMOOTH-001")
@_source("REF-DE-BOOR-1972", where=None, relation="background")
def _basis_values(x: float, t: Sequence[float], p: int) -> tuple[int, list[float]]:
    """Return the first nonzero index and the ``p + 1`` nonzero B-spline values.

    References:
        [REF-DE-BOOR-1972]. Equation [EQ-SMOOTH-001].

    """
    count = len(t) - p - 1
    if not t[p] <= x <= t[count]:
        raise ValueError(
            f"x = {x!r} lies outside the spline domain [{t[p]!r}, {t[count]!r}]; "
            "B-splines do not extrapolate"
        )
    span = min(max(bisect.bisect_right(t, x) - 1, p), count - 1)
    values = [1.0] + [0.0] * p
    left = [0.0] * (p + 1)
    right = [0.0] * (p + 1)
    for j in range(1, p + 1):
        left[j] = x - t[span + 1 - j]
        right[j] = t[span + j] - x
        saved = 0.0
        for r in range(j):
            temp = values[r] / (right[r + 1] + left[j - r])
            values[r] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        values[j] = saved
    return span - p, values


@_equation("EQ-SMOOTH-001")
@_source("REF-DE-BOOR-1972", where=None, relation="background")
@_scientific_method(
    "uncertis.bspline_basis", operation="stats.smoothing.bspline_basis_evaluation"
)
def bspline_basis(x: float, knots: Iterable[float], degree: int = 3) -> Vector:
    """Evaluate every B-spline ``B_{i,p}`` of a knot vector at one point.

    The Cox-de Boor recursion
    ``B_{i,p}(x) = (x - t_i)/(t_{i+p} - t_i) B_{i,p-1}(x)
    + (t_{i+p+1} - x)/(t_{i+p+1} - t_{i+1}) B_{i+1,p-1}(x)`` (with
    ``0/0 = 0``) is run in de Boor's triangular form, which touches only the
    ``p + 1`` functions that do not vanish at ``x``. Intervals are
    half-open except the last, which includes the right end of the domain.

    Args:
        x: Point in the domain ``[t_p, t_(m-p-1)]``.
        knots: Non-decreasing knots ``t_0, ..., t_(m-1)``.
        degree: Polynomial degree ``p`` (``3`` for cubic).

    Returns:
        The ``m - p - 1`` basis values; they are non-negative and sum to one.

    Raises:
        ValueError: For an invalid knot vector or ``x`` outside the domain.

    Equation:
        [EQ-SMOOTH-001].

    References:
        [REF-DE-BOOR-1972].

    """
    t, p = _check_knots(knots, degree)
    point = require_finite_real(x, name="x")
    first, values = _basis_values(point, t, p)
    row = [0.0] * (len(t) - p - 1)
    row[first : first + p + 1] = values
    return tuple(row)


@_equation("EQ-SMOOTH-001")
@_source("REF-DE-BOOR-1972", where=None, relation="background")
@_source("REF-EILERS-MARX-1996", where=None, relation="background")
@_scientific_method(
    "uncertis.bspline_design_matrix",
    operation="stats.smoothing.bspline_basis_evaluation",
)
def bspline_design_matrix(
    points: Iterable[float], knots: Iterable[float], degree: int = 3
) -> Matrix:
    """Return the B-spline design matrix ``B_ij = B_{j,p}(x_i)``.

    Args:
        points: Evaluation points inside the knot domain.
        knots: Non-decreasing knots.
        degree: Polynomial degree.

    Returns:
        Matrix with one row per point and one column per basis function.

    Raises:
        ValueError: For an invalid knot vector or a point outside the domain.

    Equation:
        [EQ-SMOOTH-001].

    References:
        [REF-DE-BOOR-1972], [REF-EILERS-MARX-1996].

    """
    t, p = _check_knots(knots, degree)
    count = len(t) - p - 1
    rows: list[Vector] = []
    for x in coerce_finite_sample(points, name="points"):
        first, values = _basis_values(x, t, p)
        row = [0.0] * count
        row[first : first + p + 1] = values
        rows.append(tuple(row))
    return tuple(rows)


@_equation("EQ-SMOOTH-002")
@_source("REF-EILERS-MARX-1996", where=None, relation="background")
@_scientific_method(
    "uncertis.uniform_knots", operation="stats.inference.spline_knot_placement"
)
def uniform_knots(
    lower: float, upper: float, segments: int = 20, degree: int = 3
) -> tuple[float, ...]:
    """Return equally spaced knots whose domain is ``[lower, upper]``.

    The interval is cut into ``segments`` equal pieces and ``degree`` knots
    are added beyond each end at the same spacing, as Eilers and Marx
    recommend, giving ``segments + degree`` basis functions.

    Args:
        lower: Left end of the domain.
        upper: Right end, ``> lower``.
        segments: Number of equal intervals (at least one).
        degree: Polynomial degree.

    Returns:
        ``segments + 2 degree + 1`` knots.

    Raises:
        ValueError: If ``upper <= lower`` or ``segments < 1``.

    Equation:
        [EQ-SMOOTH-002].

    References:
        [REF-EILERS-MARX-1996].

    """
    a = require_finite_real(lower, name="lower")
    b = require_finite_real(upper, name="upper")
    pieces = require_non_negative_integer(segments, name="segments")
    p = require_non_negative_integer(degree, name="degree")
    if not b > a:
        raise ValueError("upper must exceed lower")
    if pieces < 1:
        raise ValueError("segments must be at least 1")
    width = (b - a) / pieces
    knots = [a + width * index for index in range(-p, pieces + p + 1)]
    knots[p] = a
    knots[p + pieces] = b
    return tuple(knots)


@_equation("EQ-SMOOTH-002")
@_source("REF-EILERS-MARX-1996", where=None, relation="background")
@_scientific_method(
    "uncertis.difference_penalty", operation="stats.inference.penalty_matrix"
)
def difference_penalty(size: int, order: int = 2) -> Matrix:
    """Return the difference penalty ``D_d' D_d`` on ``size`` coefficients.

    ``D_d`` is the ``(size - d) x size`` matrix of ``d``-th differences, so
    ``beta' D_d' D_d beta = sum_k (Delta^d beta_k)^2``. Its null space is
    the coefficient sequences that are polynomials of degree below ``d``;
    for a B-spline basis those coefficients give polynomials of degree
    below ``d``, which the penalty therefore leaves unshrunk.

    Args:
        size: Number of coefficients.
        order: Difference order ``0 <= d < size``.

    Returns:
        Symmetric positive-semidefinite ``size x size`` matrix of rank
        ``size - d``.

    Raises:
        ValueError: If ``order >= size``.

    Equation:
        [EQ-SMOOTH-002].

    References:
        [REF-EILERS-MARX-1996].

    """
    k = require_non_negative_integer(size, name="size")
    d = require_non_negative_integer(order, name="order")
    if d >= k:
        raise ValueError("order must be smaller than size")
    row = [1.0]
    for _ in range(d):
        row = [b - a for a, b in zip([0.0, *row], [*row, 0.0], strict=True)]
    differences = [[0.0] * k for _ in range(k - d)]
    for i in range(k - d):
        for j, value in enumerate(row):
            differences[i][i + j] = value
    return tuple(
        tuple(
            math.fsum(differences[r][i] * differences[r][j] for r in range(k - d))
            for j in range(k)
        )
        for i in range(k)
    )


# ---------------------------------------------------------------------------
# Shared result types
# ---------------------------------------------------------------------------


@_equation("EQ-SMOOTH-006")
@_source("REF-NYCHKA-1988", where=None, relation="background")
def _critical_value(level: object) -> float:
    """Return the two-sided normal critical value of a confidence level.

    References:
        [EQ-SMOOTH-006], [REF-NYCHKA-1988]. No further equation is evaluated.

    """
    value = require_finite_real(level, name="level")
    if not 0.0 < value < 1.0:
        raise ValueError("level must lie in (0, 1)")
    return NormalDist().inv_cdf(0.5 + 0.5 * value)


@dataclass(frozen=True, slots=True)
class SmoothBand:
    """Pointwise Bayesian confidence band of a smooth.

    Args:
        points: Evaluation points.
        estimate: Fitted smooth at each point.
        standard_error: Posterior standard deviation at each point.
        lower: ``estimate - z standard_error``.
        upper: ``estimate + z standard_error``.
        level: Nominal pointwise coverage.

    References:
        [EQ-SMOOTH-006], [REF-WAHBA-1983], [REF-NYCHKA-1988].

    """

    points: Vector
    estimate: Vector
    standard_error: Vector
    lower: Vector
    upper: Vector
    level: float


@_equation("EQ-SMOOTH-006")
@_source("REF-NYCHKA-1988", where=None, relation="background")
def _band(points: Vector, estimate: Vector, errors: Vector, level: float) -> SmoothBand:
    """Assemble a band from estimates and standard errors.

    References:
        [EQ-SMOOTH-006], [REF-NYCHKA-1988].

    """
    z = _critical_value(level)
    return SmoothBand(
        points=points,
        estimate=estimate,
        standard_error=errors,
        lower=tuple(m - z * s for m, s in zip(estimate, errors, strict=True)),
        upper=tuple(m + z * s for m, s in zip(estimate, errors, strict=True)),
        level=float(level),
    )


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _xy_weights(
    x: Iterable[float], y: Iterable[float], weights: Iterable[float] | None
) -> tuple[Vector, Vector, Vector]:
    """Validate predictor, response, and positive weights of equal length.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    xs = coerce_finite_sample(x, name="x")
    ys = coerce_finite_sample(y, name="y")
    if len(xs) != len(ys):
        raise ValueError("x and y must have the same length")
    if weights is None:
        ws: Vector = (1.0,) * len(xs)
    else:
        ws = coerce_finite_sample(weights, name="weights")
        if len(ws) != len(xs):
            raise ValueError("weights must have the same length as x")
        if any(w <= 0.0 for w in ws):
            raise ValueError("weights must be positive")
    return xs, ys, ws


# ---------------------------------------------------------------------------
# P-splines
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PSplineFit:
    """A penalized B-spline regression fit (Eilers-Marx P-spline).

    Args:
        knots: Knot vector.
        degree: B-spline degree.
        penalty_order: Difference order of the penalty.
        coefficients: B-spline coefficients ``beta``.
        smoothing: Smoothing parameter ``lambda``; ``math.inf`` for the
            straight-line limit (see :func:`fit_smoothing_spline`).
        method: ``"gcv"``, ``"reml"``, or ``"fixed"``.
        criterion: GCV score or REML criterion at ``lambda`` (GCV for a
            fixed ``lambda``); ``0`` (GCV) or ``-inf`` (REML) in the
            straight-line limit, where the residual variance is zero.
        edf: Effective degrees of freedom ``tr(H)``.
        scale: Residual variance ``phi = RSS / (n - edf)``.
        fitted: Fitted values at the data.
        residuals: ``y - fitted``, formed on the centred responses so that they
            do not carry the rounding of the fitted values at a large offset.
        covariance: Bayesian posterior covariance ``phi A^-1`` of ``beta``.
        profile: Grid profile ``(log lambda, criterion)`` of the search.

    References:
        [EQ-SMOOTH-002], [EQ-SMOOTH-003], [EQ-SMOOTH-006],
        [REF-EILERS-MARX-1996], [REF-WOOD-2017, Chapter 5].

    """

    knots: tuple[float, ...]
    degree: int
    penalty_order: int
    coefficients: Vector
    smoothing: float
    method: str
    criterion: float
    edf: float
    scale: float
    fitted: Vector
    residuals: Vector
    covariance: Matrix
    profile: tuple[tuple[float, float], ...]

    @_equation("EQ-SMOOTH-001")
    @_equation("EQ-SMOOTH-002")
    def predict(self, points: Iterable[float]) -> Vector:
        """Evaluate the fitted spline ``sum_j beta_j B_j(x)``.

        Args:
            points: Points inside the knot domain.

        Returns:
            Fitted values.

        Raises:
            ValueError: For a point outside the knot domain.

        References:
            [EQ-SMOOTH-001], [EQ-SMOOTH-002].

        """
        design = bspline_design_matrix(points, self.knots, self.degree)
        return matvec(design, self.coefficients)

    @_equation("EQ-SMOOTH-006")
    @_source("REF-NYCHKA-1988", where=None, relation="background")
    @_source("REF-WAHBA-1983", where=None, relation="background")
    def band(self, points: Iterable[float], level: float = 0.95) -> SmoothBand:
        """Return the pointwise Bayesian confidence band at ``points``.

        Args:
            points: Points inside the knot domain.
            level: Nominal pointwise coverage in ``(0, 1)``.

        Returns:
            Band with ``f(x) +/- z sqrt(b(x)' V b(x))``.

        Raises:
            ValueError: For a point outside the domain or an invalid level.

        References:
            [EQ-SMOOTH-006], [REF-WAHBA-1983], [REF-NYCHKA-1988].

        """
        xs = coerce_finite_sample(points, name="points")
        design = bspline_design_matrix(xs, self.knots, self.degree)
        estimate = matvec(design, self.coefficients)
        errors = tuple(
            math.sqrt(max(dot(row, matvec(self.covariance, row)), 0.0))
            for row in design
        )
        return _band(xs, estimate, errors, level)


@_equation("EQ-SMOOTH-006")
def _scaled_off_diagonal(value: float, exponent: int) -> float:
    """Return ``value * 2**exponent`` for a covariance entry off the diagonal.

    An entry that underflows to zero is negligible next to the variances and
    is kept as zero; one that overflows is refused.

    Raises:
        ValueError: If the entry overflows the float range.

    References:
        [EQ-SMOOTH-006]. No further equation is evaluated.

    """
    try:
        return math.ldexp(value, exponent)
    except OverflowError:
        raise ValueError(
            "a coefficient covariance is not representable in the units of the "
            "data (it overflows the floating-point range)"
        ) from None


@_equation("EQ-SMOOTH-001")
@_source("REF-DE-BOOR-1972", where=None, relation="background")
def _origin_free_design(
    xs: Vector,
    lower: float,
    upper: float,
    knots: tuple[float, ...],
    segments: int,
    degree: int,
    p: int,
) -> Matrix:
    """Return the B-spline design matrix of ``xs``, formed on centred coordinates.

    When the domain is farther from zero than it is wide, the points and the
    knots are shifted by the middle of the domain before the basis is
    evaluated, so that ``x - t`` carries the digits of the data and not of
    the offset; the basis is translation invariant, so the matrix is the one
    of the original coordinates to rounding of the data themselves. A point
    outside ``[lower, upper]`` is reported in the original coordinates.

    Raises:
        ValueError: For a point outside the knot domain.

    References:
        [EQ-SMOOTH-001], [REF-DE-BOOR-1972]. No further equation is evaluated.

    """
    centre = _origin_centre((lower, upper))
    if centre == 0.0:
        return bspline_design_matrix(xs, knots, p)
    if not all(lower <= v <= upper for v in xs):
        return bspline_design_matrix(xs, knots, p)
    shifted_knots = uniform_knots(lower - centre, upper - centre, segments, degree)
    return bspline_design_matrix([v - centre for v in xs], shifted_knots, p)


@_equation("EQ-SMOOTH-001")
@_equation("EQ-SMOOTH-002")
@_equation("EQ-SMOOTH-003")
@_equation("EQ-SMOOTH-004")
@_equation("EQ-SMOOTH-005")
@_equation("EQ-SMOOTH-006")
@_source("REF-EILERS-MARX-1996", where=None, relation="background")
@_source(
    "REF-WOOD-2011",
    where="Section 5.1",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (purehost.bath.ac.uk).",
)
@_source("REF-WOOD-2017", where="Chapters 5 and 6", relation="background")
@_scientific_method("uncertis.fit_pspline", operation="stats.smoothing.pspline_fit")
def fit_pspline(
    x: Iterable[float],
    y: Iterable[float],
    *,
    segments: int = 20,
    degree: int = 3,
    penalty_order: int = 2,
    smoothing: float | None = None,
    method: str = "reml",
    weights: Iterable[float] | None = None,
    lower: float | None = None,
    upper: float | None = None,
) -> PSplineFit:
    """Fit a P-spline: B-spline regression with a difference penalty.

    Minimizes ``sum w_i (y_i - sum_j beta_j B_j(x_i))^2 + lambda
    sum_k (Delta^d beta_k)^2`` (EQ-SMOOTH-002). With ``smoothing=None``,
    ``lambda`` minimizes the REML criterion (default) or the GCV score over
    ``log lambda`` (a 37-point grid of 36 natural-log units centred on the
    scale ``tr(B'WB)/tr(D'D)``, then golden-section refinement).

    The basis is evaluated on coordinates centred on the middle of the domain
    when the domain is farther from zero than it is wide, and the responses
    are centred on their mean under the same condition (a constant added to
    every coefficient leaves the penalty unchanged because the basis sums to
    one) and scaled by a power of two when their magnitude lies outside
    ``2**-100`` to ``2**100``. The fitted values, the effective degrees of
    freedom and the selected ``lambda`` therefore do not depend on the origin
    of ``x`` or ``y`` beyond the rounding of the data and the tolerance
    ``1e-7`` in ``log lambda`` of the search, nor on the unit of ``y``
    (``lambda`` is unit-free).

    Args:
        x: Predictor values.
        y: Responses.
        segments: Number of equal knot intervals on ``[lower, upper]``.
        degree: B-spline degree.
        penalty_order: Difference order ``d`` (polynomials of degree below
            ``d`` are not penalized).
        smoothing: Fixed ``lambda >= 0``, or ``None`` to select it.
        method: ``"reml"`` or ``"gcv"`` when ``lambda`` is selected.
        weights: Positive prior weights (variance ``phi / w_i``).
        lower: Left end of the domain (default ``min x``).
        upper: Right end of the domain (default ``max x``).

    Returns:
        The fitted P-spline.

    Raises:
        ValueError: For mismatched lengths, invalid options, data outside
            ``[lower, upper]``, or too few observations for ``edf``; also when
            the criterion, the residual variance or a coefficient variance is
            not representable in the units of the data (squares of responses
            beyond ``1.8e308``).

    Equation:
        [EQ-SMOOTH-001], [EQ-SMOOTH-002], [EQ-SMOOTH-003], [EQ-SMOOTH-004],
        [EQ-SMOOTH-005], [EQ-SMOOTH-006].

    References:
        [REF-EILERS-MARX-1996], [REF-WOOD-2017, Chapters 5 and 6],
        [REF-WOOD-2011, Section 5.1].

    """
    xs, ys, ws = _xy_weights(x, y, weights)
    chosen = check_method(method)
    a = min(xs) if lower is None else require_finite_real(lower, name="lower")
    b = max(xs) if upper is None else require_finite_real(upper, name="upper")
    knots = uniform_knots(a, b, segments, degree)
    p = require_non_negative_integer(degree, name="degree")
    count = len(knots) - p - 1
    penalty = difference_penalty(count, penalty_order)
    design = _origin_free_design(xs, a, b, knots, segments, degree, p)
    centre, exponent, work = _working_response(ys)
    problem = PenalizedProblem(
        design=design,
        response=work,
        weights=ws,
        penalties=(penalty,),
        ranks=(count - int(penalty_order),),
        blocks=(tuple(range(count)),),
    )
    if smoothing is None:
        lambdas, value, profile = select_smoothing(problem, chosen, (None,))
        label = chosen
    else:
        lam = require_finite_real(smoothing, name="smoothing")
        if lam < 0.0:
            raise ValueError("smoothing must be non-negative")
        lambdas, profile, label = (lam,), (), "fixed"
        value = math.nan
    solution = problem.solve(lambdas)
    if label == "fixed":
        value = problem.criterion("gcv", lambdas, solution)
    n = len(ys)
    if not n - solution.edf > 0.0:
        raise ValueError("the fit interpolates the data; increase smoothing or data")
    scale = solution.rss / (n - solution.edf)
    covariance = tuple(tuple(scale * v for v in row) for row in solution.inverse)
    coefficients: Vector = solution.coefficients
    fitted: Vector = solution.fitted
    residuals = tuple(w - m for w, m in zip(work, fitted, strict=True))
    if exponent:
        null_dimension = int(penalty_order)

        def in_data_units(criterion: float) -> float:
            """Return the criterion of the rescaled fit in the units of the data.

            References:
                [EQ-SMOOTH-004], [EQ-SMOOTH-005]. No further equation is evaluated.

            """
            if not math.isfinite(criterion):
                return criterion
            if label == "reml":
                return criterion + (n - null_dimension) * exponent * math.log(2.0)
            return _scaled_back(criterion, 2 * exponent, "the criterion")

        value = in_data_units(value)
        profile = tuple((r, in_data_units(c)) for r, c in profile)
        scale = _scaled_back(scale, 2 * exponent, "the residual variance")
        covariance = tuple(
            tuple(
                _scaled_back(v, 2 * exponent, "a coefficient variance")
                if i == j
                else _scaled_off_diagonal(v, 2 * exponent)
                for j, v in enumerate(row)
            )
            for i, row in enumerate(covariance)
        )
        coefficients = tuple(
            _scaled_back(v, exponent, "a coefficient") for v in coefficients
        )
        fitted = tuple(_scaled_back(v, exponent, "a fitted value") for v in fitted)
        residuals = tuple(_scaled_back(v, exponent, "a residual") for v in residuals)
    if centre:
        coefficients = tuple(v + centre for v in coefficients)
        fitted = tuple(v + centre for v in fitted)
    return PSplineFit(
        knots=knots,
        degree=p,
        penalty_order=int(penalty_order),
        coefficients=coefficients,
        smoothing=lambdas[0],
        method=label,
        criterion=value,
        edf=solution.edf,
        scale=scale,
        fitted=fitted,
        residuals=residuals,
        covariance=covariance,
        profile=profile,
    )


# ---------------------------------------------------------------------------
# Banded symmetric algebra for the Reinsch algorithm
# ---------------------------------------------------------------------------


class _Band:
    """Symmetric band matrix ``M`` with ``upper[k][i] = M[i][i + k]``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 4.3], [REF-HUTCHINSON-DEHOOG-1985].

    """

    @_source("REF-GOLUB-VANLOAN-2013", where="Section 4.3", relation="background")
    def __init__(self, size: int, width: int) -> None:
        """Create a zero band matrix.

        References:
            [REF-GOLUB-VANLOAN-2013, Section 4.3]. No equation is evaluated.

        """
        self.size = size
        self.width = width
        self.upper = [[0.0] * size for _ in range(width + 1)]

    @_source("REF-GOLUB-VANLOAN-2013", where="Section 4.3", relation="background")
    def get(self, i: int, j: int) -> float:
        """Return ``M[i][j]`` (zero outside the band).

        References:
            [REF-GOLUB-VANLOAN-2013, Section 4.3]. No equation is evaluated.

        """
        if i > j:
            i, j = j, i
        k = j - i
        return self.upper[k][i] if k <= self.width else 0.0

    @_equation("EQ-SMOOTH-008")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 4.3", relation="background")
    def factor(self) -> tuple[list[float], list[list[float]]]:
        """Return ``d`` and ``u`` of ``M = U' D U`` (``u[k][i] = U[i][i+k]``).

        Raises:
            ValueError: If ``M`` is not positive definite.

        References:
            [REF-GOLUB-VANLOAN-2013, Section 4.3]. Equation [EQ-SMOOTH-008].

        """
        n, b = self.size, self.width
        d = [0.0] * n
        u = [[0.0] * n for _ in range(b + 1)]
        for i in range(n):
            pivot = self.upper[0][i] - math.fsum(
                u[k][i - k] ** 2 * d[i - k] for k in range(1, b + 1) if i - k >= 0
            )
            if not pivot > 0.0:
                raise ValueError("band matrix is not positive definite")
            d[i] = pivot
            for k in range(1, b + 1):
                if i + k >= n:
                    break
                total = self.upper[k][i] - math.fsum(
                    u[m][i - m] * u[m + k][i - m] * d[i - m]
                    for m in range(1, b - k + 1)
                    if i - m >= 0
                )
                u[k][i] = total / pivot
        return d, u

    @staticmethod
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 4.3", relation="background")
    def solve(
        d: list[float], u: list[list[float]], rhs: Sequence[float]
    ) -> list[float]:
        """Solve ``U' D U x = rhs`` from the factor.

        References:
            [REF-GOLUB-VANLOAN-2013, Section 4.3]. No named equation is needed.

        """
        n, b = len(d), len(u) - 1
        z = list(rhs)
        for i in range(n):
            z[i] -= math.fsum(
                u[k][i - k] * z[i - k] for k in range(1, b + 1) if i - k >= 0
            )
        z = [value / pivot for value, pivot in zip(z, d, strict=True)]
        for i in range(n - 1, -1, -1):
            z[i] -= math.fsum(u[k][i] * z[i + k] for k in range(1, b + 1) if i + k < n)
        return z

    @staticmethod
    @_equation("EQ-SMOOTH-008")
    @_source("REF-HUTCHINSON-DEHOOG-1985", where=None, relation="background")
    def inverse_band(d: list[float], u: list[list[float]]) -> list[list[float]]:
        """Return the band ``s[k][i] = (M^-1)[i][i+k]`` by Hutchinson-de Hoog.

        For ``j >= i``: ``Sigma_ij = delta_ij / d_i - sum_k U_{i,i+k}
        Sigma_{i+k,j}``, run from the last row upward.

        References:
            [REF-HUTCHINSON-DEHOOG-1985]. Equation [EQ-SMOOTH-008].

        """
        n, b = len(d), len(u) - 1
        s = [[0.0] * n for _ in range(b + 1)]

        def sigma(i: int, j: int) -> float:
            """Return a computed band entry of the inverse.

            References:
                [REF-HUTCHINSON-DEHOOG-1985]. No further equation is evaluated.

            """
            if i > j:
                i, j = j, i
            return s[j - i][i]

        for i in range(n - 1, -1, -1):
            for offset in range(min(b, n - 1 - i), -1, -1):
                j = i + offset
                total = (1.0 / d[i]) if offset == 0 else 0.0
                total -= math.fsum(
                    u[k][i] * sigma(i + k, j) for k in range(1, b + 1) if i + k < n
                )
                s[offset][i] = total
        return s


# ---------------------------------------------------------------------------
# Cubic smoothing spline
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Reinsch:
    """Reinsch quantities of one smoothing parameter.

    References:
        [EQ-SMOOTH-007], [EQ-SMOOTH-008], [REF-GREEN-SILVERMAN-1994].

    """

    values: Vector
    second_derivatives: Vector
    rss: float
    penalty: float
    edf: float
    leverage: Vector
    log_det: float


class _ReinschSystem:
    """Knots, weights, and the ``Q`` and ``R`` matrices of Green and Silverman.

    References:
        [EQ-SMOOTH-007], [REF-REINSCH-1967], [REF-GREEN-SILVERMAN-1994].

    """

    @_equation("EQ-SMOOTH-007")
    @_source("REF-GREEN-SILVERMAN-1994", where=None, relation="background")
    def __init__(self, x: Vector, y: Vector, w: Vector) -> None:
        """Precompute ``Q``, ``R``, ``Q'W^-1Q``, ``Q'y``, and ``log det R``.

        References:
            [EQ-SMOOTH-007], [REF-GREEN-SILVERMAN-1994].

        """
        self.x, self.y, self.w = x, y, w
        n = len(x)
        h = [x[i + 1] - x[i] for i in range(n - 1)]
        self.h = h
        m = n - 2
        # Column j of Q has entries at rows j, j + 1, j + 2.
        self.q = [
            (1.0 / h[j], -1.0 / h[j] - 1.0 / h[j + 1], 1.0 / h[j + 1]) for j in range(m)
        ]
        r = _Band(m, 2)
        for j in range(m):
            r.upper[0][j] = (h[j] + h[j + 1]) / 3.0
            if j + 1 < m:
                r.upper[1][j] = h[j + 1] / 6.0
        self.r = r
        qwq = _Band(m, 2)
        for j in range(m):
            for k in range(j, min(j + 3, m)):
                total = 0.0
                for row in range(k, j + 3):
                    total += self.q[j][row - j] * self.q[k][row - k] / w[row]
                qwq.upper[k - j][j] = total
        self.qwq = qwq
        self.qty = [
            math.fsum(self.q[j][t] * y[j + t] for t in range(3)) for j in range(m)
        ]
        d_r, _ = r.factor()
        self.log_det_r = math.fsum(math.log(v) for v in d_r)

    @_equation("EQ-SMOOTH-008")
    @_source("REF-WOOD-2017", where="Chapter 6", relation="background")
    def scale(self) -> float:
        """Return ``tr(W)/tr(K)``, the unit-free centre of the ``lambda`` search.

        References:
            [REF-WOOD-2017, Chapter 6]. Equation [EQ-SMOOTH-008].

        """
        m = len(self.qty)
        d, u = self.r.factor()
        inverse = _Band.inverse_band(d, u)
        trace_k = 0.0
        for j in range(m):
            for k in range(max(0, j - 2), min(m, j + 3)):
                lo, hi = min(j, k), max(j, k)
                rinv = inverse[hi - lo][lo]
                # (Q'Q)_{kj}
                qq = 0.0
                for row in range(max(j, k), min(j, k) + 3):
                    qq += self.q[j][row - j] * self.q[k][row - k]
                trace_k += rinv * qq
        return math.fsum(self.w) / trace_k if trace_k > 0.0 else 1.0

    @_equation("EQ-SMOOTH-007")
    @_equation("EQ-SMOOTH-008")
    @_source("REF-HUTCHINSON-DEHOOG-1985", where=None, relation="background")
    @_source("REF-REINSCH-1967", where=None, relation="background")
    def solve(self, lam: float) -> _Reinsch:
        """Return the fit at ``lambda`` in ``O(n)`` operations.

        References:
            [EQ-SMOOTH-007], [EQ-SMOOTH-008], [REF-REINSCH-1967],
            [REF-HUTCHINSON-DEHOOG-1985].

        """
        n, m = len(self.x), len(self.qty)
        system = _Band(m, 2)
        for k in range(3):
            for j in range(m):
                system.upper[k][j] = self.r.upper[k][j] + lam * self.qwq.upper[k][j]
        d, u = system.factor()
        gamma = _Band.solve(d, u, self.qty)
        correction = [0.0] * n
        for j in range(m):
            for t in range(3):
                correction[j + t] += self.q[j][t] * gamma[j]
        values = tuple(
            yv - lam * c / w
            for yv, c, w in zip(self.y, correction, self.w, strict=True)
        )
        rss = math.fsum(
            w * (yv - g) ** 2 for w, yv, g in zip(self.w, self.y, values, strict=True)
        )
        r_gamma = [
            math.fsum(
                self.r.get(j, k) * gamma[k] for k in range(max(0, j - 1), min(m, j + 2))
            )
            for j in range(m)
        ]
        penalty = lam * math.fsum(g * rg for g, rg in zip(gamma, r_gamma, strict=True))
        inverse = _Band.inverse_band(d, u)

        def sigma(j: int, k: int) -> float:
            """Return ``(M^-1)_jk`` inside the band.

            References:
                [REF-HUTCHINSON-DEHOOG-1985]. No further equation is evaluated.

            """
            lo, hi = min(j, k), max(j, k)
            return inverse[hi - lo][lo] if hi - lo <= 2 else 0.0

        trace = 0.0
        for j in range(m):
            for k in range(max(0, j - 2), min(m, j + 3)):
                trace += sigma(j, k) * self.qwq.get(k, j)
        leverage = []
        for i in range(n):
            columns = [j for j in range(max(0, i - 2), min(m, i + 1))]
            quad = 0.0
            for j in columns:
                for k in columns:
                    quad += self.q[j][i - j] * sigma(j, k) * self.q[k][i - k]
            leverage.append(1.0 - lam * quad / self.w[i])
        log_det = (
            math.fsum(math.log(w) for w in self.w)
            + math.fsum(math.log(v) for v in d)
            - self.log_det_r
        )
        return _Reinsch(
            values=values,
            second_derivatives=(0.0, *gamma, 0.0),
            rss=rss,
            penalty=penalty,
            edf=n - lam * trace,
            leverage=tuple(leverage),
            log_det=log_det,
        )

    @_equation("EQ-SMOOTH-004")
    @_equation("EQ-SMOOTH-005")
    @_source("REF-CRAVEN-WAHBA-1979", where=None, relation="background")
    @_source("REF-WOOD-2011", where=None, relation="background")
    def criterion(self, method: str, lam: float, fit: _Reinsch) -> float:
        """Return GCV or REML of a smoothing-spline fit.

        References:
            [EQ-SMOOTH-004], [EQ-SMOOTH-005], [REF-CRAVEN-WAHBA-1979],
            [REF-WOOD-2011].

        """
        n = len(self.x)
        if method == "gcv":
            denominator = n - fit.edf
            return n * fit.rss / denominator**2 if denominator > 0.0 else math.inf
        residual_df = n - 2
        total = fit.rss + fit.penalty
        if total <= 0.0 or lam <= 0.0:
            return math.inf
        phi = total / residual_df
        return (
            0.5 * residual_df * (1.0 + math.log(2.0 * math.pi * phi))
            + 0.5 * fit.log_det
            - 0.5 * residual_df * math.log(lam)
        )


@dataclass(frozen=True, slots=True)
class SmoothingSplineFit:
    """A cubic smoothing spline: the natural cubic spline through ``(x_i, g_i)``.

    Args:
        knots: Sorted distinct predictor values (the knots).
        values: Fitted values ``g_i`` at the knots.
        second_derivatives: ``g''`` at the knots (zero at both ends).
        smoothing: Smoothing parameter ``lambda``.
        method: ``"gcv"``, ``"reml"``, or ``"fixed"``.
        criterion: GCV score or REML criterion at ``lambda`` (GCV for a
            fixed ``lambda``).
        edf: Effective degrees of freedom ``tr(H)``.
        scale: Residual variance ``phi = RSS / (n - edf)``.
        leverage: Diagonal ``H_ii`` of the smoother matrix.
        weights: Prior weights, in knot order.
        profile: Grid profile ``(log lambda, criterion)`` of the search.

    References:
        [EQ-SMOOTH-007], [REF-GREEN-SILVERMAN-1994], [REF-REINSCH-1967].

    """

    knots: Vector
    values: Vector
    second_derivatives: Vector
    smoothing: float
    method: str
    criterion: float
    edf: float
    scale: float
    leverage: Vector
    weights: Vector
    profile: tuple[tuple[float, float], ...]

    @_equation("EQ-SMOOTH-007")
    @_source("REF-GREEN-SILVERMAN-1994", where=None, relation="background")
    def predict(self, points: Iterable[float]) -> Vector:
        """Evaluate the natural cubic spline; it is linear beyond the end knots.

        Inside ``[t_i, t_(i+1)]`` with ``h = t_(i+1) - t_i``:
        ``g(x) = ((x - t_i) g_(i+1) + (t_(i+1) - x) g_i)/h
        - (x - t_i)(t_(i+1) - x)((1 + (x - t_i)/h) gamma_(i+1)
        + (1 + (t_(i+1) - x)/h) gamma_i)/6``.

        Args:
            points: Evaluation points.

        Returns:
            Spline values.

        References:
            [EQ-SMOOTH-007], [REF-GREEN-SILVERMAN-1994].

        """
        t, g, c = self.knots, self.values, self.second_derivatives
        n = len(t)
        out: list[float] = []
        for x in coerce_finite_sample(points, name="points"):
            if x < t[0]:
                h = t[1] - t[0]
                slope = (g[1] - g[0]) / h - h * c[1] / 6.0
                out.append(g[0] + slope * (x - t[0]))
                continue
            if x > t[-1]:
                h = t[-1] - t[-2]
                slope = (g[-1] - g[-2]) / h + h * c[-2] / 6.0
                out.append(g[-1] + slope * (x - t[-1]))
                continue
            i = min(bisect.bisect_right(t, x) - 1, n - 2)
            h = t[i + 1] - t[i]
            a, b = x - t[i], t[i + 1] - x
            out.append(
                (a * g[i + 1] + b * g[i]) / h
                - a * b * ((1.0 + a / h) * c[i + 1] + (1.0 + b / h) * c[i]) / 6.0
            )
        return tuple(out)

    @_equation("EQ-SMOOTH-006")
    @_source("REF-NYCHKA-1988", where=None, relation="background")
    @_source("REF-WAHBA-1983", where=None, relation="background")
    def band(self, level: float = 0.95) -> SmoothBand:
        """Return the Bayesian pointwise band at the knots.

        The posterior variance of ``g_i`` is ``phi (W + lambda K)^-1_ii =
        phi H_ii / w_i``; between knots no band is computed.

        Args:
            level: Nominal pointwise coverage in ``(0, 1)``.

        Returns:
            Band at the knots.

        References:
            [EQ-SMOOTH-006], [REF-WAHBA-1983], [REF-NYCHKA-1988].

        """
        errors = tuple(
            math.sqrt(max(self.scale * h / w, 0.0))
            for h, w in zip(self.leverage, self.weights, strict=True)
        )
        return _band(self.knots, self.values, errors, level)


# Tolerance of the straight-line test, in units of eps^2: the residual sum of
# squares of the weighted least-squares line must not exceed this multiple of
# eps^2 times the weighted sum of squares of y about zero (the size of the
# rounding of the stored responses).
_LINE_TOLERANCE = 4.0


@_equation("EQ-SMOOTH-007")
@_equation("EQ-SMOOTH-008")
@_source("REF-GREEN-SILVERMAN-1994", where=None, relation="background")
def _straight_line_fit(
    xs: Vector, ys: Vector, ws: Vector, method: str
) -> SmoothingSplineFit | None:
    """Return the straight-line fit when the data lie on a line to rounding.

    Let ``y0`` be the middle of the range of ``y``, ``x0`` the middle of the
    range of ``x``, and put ``u_i = (y_i - y0)/s_y``, ``v_i = (x_i - x0)/s_x``
    with ``s_y`` and ``s_x`` the largest absolute values, so that both lie in
    ``[-1, 1]``. The data are on a line when the weighted least-squares line
    ``u = a + b v`` has ``sum w_i (u_i - a - b v_i)^2 <= 4 eps^2 sum w_i
    (u_i + y0/s_y)^2``; the right side is ``4 eps^2`` times the weighted sum
    of squares of ``y/s_y`` about zero, the size of the rounding with which
    the responses are stored, so a common offset of ``y`` raises the
    tolerance exactly as far as it raises the representation error. The test
    is unchanged by scaling ``x`` or ``y`` and by shifting ``x``, and the
    centring and scaling keep every square in range; exactly constant data
    give ``u = 0`` and pass. Then ``RSS = 0`` for every ``lambda`` to
    rounding, GCV and REML have no minimizer, and the smoothest fit is the
    line, the limit ``lambda -> infinity``: second derivatives zero, effective
    degrees of freedom 2, and leverage ``w_i (1/W + (v_i - vbar)^2/S_vv)``.

    Returns:
        The fit with ``smoothing = inf`` and zero scale, or ``None`` when the
        data are not on a line (the caller then minimizes the criterion).

    References:
        [EQ-SMOOTH-007], [EQ-SMOOTH-008], [REF-GREEN-SILVERMAN-1994].

    """
    y_lo, y_hi = min(ys), max(ys)
    y0 = 0.5 * y_lo + 0.5 * y_hi
    x0 = 0.5 * xs[0] + 0.5 * xs[-1]
    s_y = max(y_hi - y0, y0 - y_lo)
    s_x = max(xs[-1] - x0, x0 - xs[0])
    if not (s_x > 0.0 and math.isfinite(s_x)):
        return None
    if not math.isfinite(s_y):
        return None
    n = len(xs)
    u = [(y - y0) / s_y if s_y > 0.0 else 0.0 for y in ys]
    v = [(x - x0) / s_x for x in xs]
    total = math.fsum(ws)
    v_bar = math.fsum(w * t for w, t in zip(ws, v, strict=True)) / total
    u_bar = math.fsum(w * t for w, t in zip(ws, u, strict=True)) / total
    s_vv = math.fsum(w * (t - v_bar) ** 2 for w, t in zip(ws, v, strict=True))
    if not s_vv > 0.0:
        return None
    s_uv = math.fsum(
        w * (t - v_bar) * (q - u_bar) for w, t, q in zip(ws, v, u, strict=True)
    )
    slope = s_uv / s_vv
    intercept = u_bar - slope * v_bar
    rss = math.fsum(
        w * (q - intercept - slope * t) ** 2 for w, t, q in zip(ws, v, u, strict=True)
    )
    offset = y0 / s_y if s_y > 0.0 else 0.0
    s_uu = math.fsum(w * (q + offset) ** 2 for w, q in zip(ws, u, strict=True))
    eps = 2.220446049250313e-16
    if not (math.isfinite(s_uu) and rss <= _LINE_TOLERANCE * eps * eps * s_uu):
        return None
    values = tuple(y0 + s_y * (intercept + slope * t) for t in v)
    leverage = tuple(
        w * (1.0 / total + (t - v_bar) ** 2 / s_vv) for w, t in zip(ws, v, strict=True)
    )
    return SmoothingSplineFit(
        knots=xs,
        values=values,
        second_derivatives=(0.0,) * n,
        smoothing=math.inf,
        method=method,
        criterion=0.0 if method == "gcv" else -math.inf,
        edf=2.0,
        scale=0.0,
        leverage=leverage,
        weights=ws,
        profile=(),
    )


# Powers of two outside which ``x`` and ``y`` are rescaled before the fit.
_SCALE_WINDOW = 100


@_equation("EQ-SMOOTH-007")
def _origin_centre(values: Sequence[float]) -> float:
    """Return a centre to subtract from values far from zero, or ``0.0``.

    The centre is the mean when its magnitude exceeds the range of the
    values, that is when the origin is farther from the data than the data
    are wide; then every difference ``value - centre`` is exact (Sterbenz) and
    a fit on the differences does not see the offset. Otherwise ``0.0``, and
    data near zero are used as given. The mean is formed from terms
    ``value / n`` so that it cannot overflow.

    References:
        [EQ-SMOOTH-007]. No further equation is evaluated.

    """
    count = len(values)
    mean = math.fsum(value / count for value in values)
    return mean if abs(mean) > max(values) - min(values) else 0.0


@_equation("EQ-SMOOTH-007")
def _power_of_two_exponent(size: float) -> int:
    """Return the exponent ``e`` that brings ``size`` into ``[1/2, 1)``, or ``0``.

    ``0`` is returned when ``size`` is zero or already within
    ``[2**-100, 2**100]``, so ordinary data are not rescaled.

    References:
        [EQ-SMOOTH-007]. No further equation is evaluated.

    """
    if not size > 0.0:
        return 0
    exponent = math.frexp(size)[1]
    return exponent if abs(exponent) > _SCALE_WINDOW else 0


@_equation("EQ-SMOOTH-007")
def _scaled_back(value: float, exponent: int, what: str) -> float:
    """Return ``value * 2**exponent``, refusing results the float range lacks.

    References:
        [EQ-SMOOTH-007]. No further equation is evaluated.

    """
    try:
        result = math.ldexp(value, exponent)
    except OverflowError:
        result = math.inf
    if value != 0.0 and (result == 0.0 or not math.isfinite(result)):
        raise ValueError(
            f"{what} is not representable in the units of the data "
            "(it overflows or underflows the floating-point range)"
        )
    return result


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _centred(values: Sequence[float], centre: float) -> Vector:
    """Return ``values - centre`` (the values themselves when ``centre`` is zero).

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if centre == 0.0:
        return tuple(values)
    return tuple(value - centre for value in values)


@_equation("EQ-SMOOTH-007")
def _working_response(ys: Sequence[float]) -> tuple[float, int, Vector]:
    """Return the centre, the binary exponent and the centred, scaled responses.

    The responses are centred when the origin is farther from them than they
    are wide (see :func:`_origin_centre`) and then scaled by an exact power of
    two when their peak lies outside ``[2**-100, 2**100]``; ordinary data are
    returned unchanged with centre ``0.0`` and exponent ``0``.

    References:
        [EQ-SMOOTH-007]. No further equation is evaluated.

    """
    centre = _origin_centre(ys)
    work = _centred(ys, centre)
    exponent = _power_of_two_exponent(max(abs(value) for value in work))
    if exponent:
        work = tuple(math.ldexp(value, -exponent) for value in work)
    return centre, exponent, work


@_equation("EQ-SMOOTH-003")
@_equation("EQ-SMOOTH-004")
@_equation("EQ-SMOOTH-005")
@_equation("EQ-SMOOTH-007")
@_equation("EQ-SMOOTH-008")
@_source("REF-CRAVEN-WAHBA-1979", where=None, relation="background")
@_source("REF-GREEN-SILVERMAN-1994", where=None, relation="background")
@_source("REF-HUTCHINSON-DEHOOG-1985", where=None, relation="background")
@_source("REF-REINSCH-1967", where=None, relation="background")
@_source("REF-WOOD-2011", where=None, relation="background")
@_scientific_method(
    "uncertis.fit_smoothing_spline", operation="stats.inference.nonparametric_smoothing"
)
def fit_smoothing_spline(
    x: Iterable[float],
    y: Iterable[float],
    *,
    smoothing: float | None = None,
    method: str = "reml",
    weights: Iterable[float] | None = None,
) -> SmoothingSplineFit:
    """Fit the cubic smoothing spline by the Reinsch algorithm.

    The minimizer of ``sum w_i (y_i - g(x_i))^2 + lambda int g''^2`` over
    twice-differentiable ``g`` is the natural cubic spline with knots at the
    ``x_i`` whose values solve ``(W + lambda Q R^-1 Q') g = W y``. The
    pentadiagonal system ``(R + lambda Q'W^-1 Q) gamma = Q'y`` gives the
    second derivatives ``gamma`` and ``g = y - lambda W^-1 Q gamma``
    (EQ-SMOOTH-007); the trace and the leverages come from the central band
    of the inverse (EQ-SMOOTH-008), so every evaluation is ``O(n)``.
    ``lambda`` is on the scale of the objective above, the convention of
    ``scipy.interpolate.make_smoothing_spline``.

    When ``lambda`` is selected and the weighted least-squares straight line
    reproduces the data to rounding (including exactly constant data), every
    ``lambda`` fits the data exactly, both criteria are degenerate, and the
    smoothest fit is returned: the straight line, with ``smoothing = inf``,
    ``edf = 2``, ``scale = 0``, zero second derivatives, and a zero-width
    band. The test is invariant to scaling ``x`` and ``y`` and to shifting
    ``x``; a shift of ``y`` changes it only through the rounding of the stored
    responses (see ``_straight_line_fit``).

    Otherwise the fit is computed on responses centred on their mean when the
    origin is farther from them than they are wide (the spline reproduces a
    constant and the penalty annihilates it), so the fitted values, the
    effective degrees of freedom and the selected ``lambda`` do not depend on
    an offset of ``y`` beyond the rounding of the fitted values.

    Args:
        x: Distinct predictor values (any order).
        y: Responses.
        smoothing: Fixed ``lambda > 0``, or ``None`` to select it.
        method: ``"reml"`` (default) or ``"gcv"`` when ``lambda`` is selected.
        weights: Positive prior weights.

    Returns:
        The fitted smoothing spline, with knots in ascending order.

    Raises:
        ValueError: For fewer than three points, repeated ``x`` values,
            mismatched lengths, or invalid options.

    Equation:
        [EQ-SMOOTH-003], [EQ-SMOOTH-004], [EQ-SMOOTH-005], [EQ-SMOOTH-007],
        [EQ-SMOOTH-008].

    References:
        [REF-REINSCH-1967], [REF-GREEN-SILVERMAN-1994],
        [REF-HUTCHINSON-DEHOOG-1985], [REF-CRAVEN-WAHBA-1979],
        [REF-WOOD-2011].

    """
    xs, ys, ws = _xy_weights(x, y, weights)
    chosen = check_method(method)
    if len(xs) < 3:
        raise ValueError("a smoothing spline needs at least three points")
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    xs = tuple(xs[i] for i in order)
    ys = tuple(ys[i] for i in order)
    ws = tuple(ws[i] for i in order)
    if any(b <= a for a, b in zip(xs, xs[1:], strict=False)):
        raise ValueError("x values must be distinct; average tied responses first")
    if smoothing is None:
        line = _straight_line_fit(xs, ys, ws, chosen)
        if line is not None:
            return line
    # Exact power-of-two rescaling for extreme magnitudes.  With x -> c x and
    # y -> t y the same fit has lambda -> c^3 lambda (the integral of g''^2
    # scales by c^-3), values by t, second derivatives by t c^2, the residual
    # variance and GCV by t^2, and log det(R + lambda Q'W^-1 Q) - log det R
    # unchanged; both factors are powers of two, so the rescaling is exact and
    # is the identity (exponent 0) for ordinary data.
    ex = _power_of_two_exponent(0.5 * xs[-1] - 0.5 * xs[0])
    centre, ey, work = _working_response(ys)
    if ex:
        sx = [math.ldexp(v, -ex) for v in xs]
        if any(b <= a for a, b in zip(sx, sx[1:], strict=False)):
            raise ValueError(
                "the knot spacing is too small for the extent of x to be rescaled"
            )
        system = _ReinschSystem(tuple(sx), work, ws)
    else:
        system = _ReinschSystem(xs, work, ws)
    profile: tuple[tuple[float, float], ...] = ()
    if smoothing is None:

        def objective(rho: float) -> float:
            """Return the criterion at ``lambda = exp(rho)``.

            References:
                [EQ-SMOOTH-004], [EQ-SMOOTH-005]. No further equation is evaluated.

            """
            lam = math.exp(rho)
            try:
                return system.criterion(chosen, lam, system.solve(lam))
            except ValueError:
                return math.inf

        rho, _, profile = minimize_log_scalar(objective, math.log(system.scale()))
        lam = math.exp(rho)
        label = chosen
    else:
        lam = require_finite_real(smoothing, name="smoothing")
        if not lam > 0.0:
            raise ValueError("smoothing must be positive")
        label = "fixed"
        if ex:
            lam = _scaled_back(lam, -3 * ex, "the smoothing in rescaled units")
    fit = system.solve(lam)
    value = system.criterion("gcv" if label == "fixed" else label, lam, fit)
    n = len(xs)
    if not n - fit.edf > 0.0:
        raise ValueError("the fit interpolates the data; increase smoothing")
    scale = fit.rss / (n - fit.edf)
    values, second = fit.values, fit.second_derivatives
    if ex or ey:
        ln2 = math.log(2.0)

        def shift(criterion: float) -> float:
            """Return the criterion of the rescaled fit in the units of the data.

            References:
                [EQ-SMOOTH-004], [EQ-SMOOTH-005]. No further equation is evaluated.

            """
            if label == "reml":
                return criterion + (n - 2) * ln2 * (ey - 1.5 * ex)
            return _scaled_back(criterion, 2 * ey, "the criterion")

        value = shift(value)
        profile = tuple((r + 3.0 * ex * ln2, shift(c)) for r, c in profile)
        scale = _scaled_back(scale, 2 * ey, "the residual variance")
        values = tuple(_scaled_back(v, ey, "a fitted value") for v in values)
        second = tuple(
            _scaled_back(v, ey - 2 * ex, "a second derivative") for v in second
        )
        if smoothing is None:
            lam = _scaled_back(lam, 3 * ex, "the smoothing")
        else:
            lam = require_finite_real(smoothing, name="smoothing")
    if centre:
        values = tuple(v + centre for v in values)
    return SmoothingSplineFit(
        knots=xs,
        values=values,
        second_derivatives=second,
        smoothing=lam,
        method=label,
        criterion=value,
        edf=fit.edf,
        scale=scale,
        leverage=fit.leverage,
        weights=ws,
        profile=profile,
    )
