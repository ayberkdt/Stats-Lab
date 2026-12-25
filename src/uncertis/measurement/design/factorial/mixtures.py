"""Mixture designs and Scheffe models.

The components of a mixture are proportions ``x_i >= 0`` with
``sum_i x_i = 1``, so the design space is the simplex and the usual
intercept is collinear with the components. The compositional basis is the
Scheffe polynomial without an intercept: linear ``sum b_i x_i``, quadratic
with ``b_ij x_i x_j``, special cubic with ``b_ijk x_i x_j x_k`` and full cubic
with ``d_ij x_i x_j (x_i - x_j)`` [EQ-MEAS-DOE-009].

Two classical designs are generated exactly: the ``{q, m}`` simplex lattice,
whose points have proportions in ``{0, 1/m, ..., 1}``, and the simplex
centroid, which has the centroid of every non-empty subset of components
[EQ-MEAS-DOE-008]. Lower bounds on the components are handled through
pseudo-components, a linear map of the simplex onto itself.

References:
    [REF-SCHEFFE-1958], [REF-CORNELL-2002].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import known_number
from uncertis.numerics.linalg import householder_qr

Row = tuple[float, ...]

MODELS = ("linear", "quadratic", "special_cubic", "cubic")
"""Scheffe model names in order of increasing terms."""


@_source("REF-SCHEFFE-1958", where=None, relation="background")
def _check_components(q: int) -> None:
    """Validate the number of mixture components.

    Args:
        q: Number of components.

    Raises:
        TypeError: If ``q`` is not an integer.
        ValueError: If ``q < 2``.

    References:
        [REF-SCHEFFE-1958]. No mathematical equation is evaluated.

    """
    if isinstance(q, bool) or not isinstance(q, int):
        raise TypeError("the number of components must be an integer")
    if q < 2:
        raise ValueError("a mixture needs at least two components")


@_equation("EQ-MEAS-DOE-008")
def _compositions(total: int, parts: int) -> list[tuple[int, ...]]:
    """List the non-negative integer compositions of ``total`` into ``parts``.

    Args:
        total: Sum of the parts.
        parts: Number of parts.

    Returns:
        Compositions in lexicographic order, the first part largest first.

    References:
        [EQ-MEAS-DOE-008]. No other equation is evaluated.

    """
    if parts == 1:
        return [(total,)]
    out: list[tuple[int, ...]] = []
    for first in range(total, -1, -1):
        out.extend((first, *rest) for rest in _compositions(total - first, parts - 1))
    return out


@_equation("EQ-MEAS-DOE-008")
@_source("REF-SCHEFFE-1958", where=None, relation="background")
@_scientific_method(
    "uncertis.simplex_lattice", operation="measurement.design.mixture_design"
)
def simplex_lattice(components: int, degree: int) -> tuple[Row, ...]:
    """Return the ``{q, m}`` simplex-lattice design.

    The points are all proportion vectors with entries in
    ``{0, 1/m, ..., 1}`` that sum to one; there are ``C(q + m - 1, m)`` of
    them [EQ-MEAS-DOE-008].

    Args:
        components: Number of components ``q >= 2``.
        degree: Lattice degree ``m >= 1``.

    Returns:
        Proportion rows, vertices included.

    Raises:
        ValueError: If ``components < 2`` or ``degree < 1``.

    References:
        [EQ-MEAS-DOE-008], [REF-SCHEFFE-1958].

    """
    _check_components(components)
    if isinstance(degree, bool) or not isinstance(degree, int):
        raise TypeError("the lattice degree must be an integer")
    if degree < 1:
        raise ValueError("the lattice degree must be at least one")
    return tuple(
        tuple(c / degree for c in comp) for comp in _compositions(degree, components)
    )


@_equation("EQ-MEAS-DOE-008")
@_source("REF-CORNELL-2002", where=None, relation="background")
@_source("REF-SCHEFFE-1958", where=None, relation="background")
@_scientific_method(
    "uncertis.simplex_centroid", operation="measurement.design.mixture_design_points"
)
def simplex_centroid(components: int) -> tuple[Row, ...]:
    """Return the simplex-centroid design.

    One point per non-empty subset ``S`` of the components, with proportion
    ``1/|S|`` on ``S`` and zero elsewhere: ``2^q - 1`` points
    [EQ-MEAS-DOE-008].

    Args:
        components: Number of components ``q >= 2``.

    Returns:
        Proportion rows, ordered by subset size and then lexicographically.

    References:
        [EQ-MEAS-DOE-008], [REF-SCHEFFE-1958], [REF-CORNELL-2002].

    """
    _check_components(components)
    rows: list[Row] = []
    for size in range(1, components + 1):
        for subset in itertools.combinations(range(components), size):
            rows.append(
                tuple(1.0 / size if j in subset else 0.0 for j in range(components))
            )
    return tuple(rows)


@_equation("EQ-MEAS-DOE-008")
@_source("REF-SCHEFFE-1958", where=None, relation="background")
@_scientific_method(
    "uncertis.check_mixture", operation="measurement.design.mixture_simplex_validation"
)
def check_mixture(rows: Sequence[Sequence[float]], *, tolerance: float = 1e-12) -> None:
    """Check that every row is a point of the simplex.

    Args:
        rows: Proportion rows.
        tolerance: Allowed absolute deviation of a row sum from one and of
            a proportion below zero.

    Raises:
        ValueError: If a row has a negative proportion or does not sum to
            one, or the rows have different lengths.

    References:
        [EQ-MEAS-DOE-008], [REF-SCHEFFE-1958]. No other equation is
        evaluated.

    """
    known_number(tolerance, "tolerance")
    if not rows:
        raise ValueError("a mixture design needs at least one row")
    width = len(rows[0])
    for index, row in enumerate(rows):
        if len(row) != width:
            raise ValueError("mixture rows must have equal length")
        values = [require_finite_real(v, name="proportion") for v in row]
        if min(values) < -tolerance:
            raise ValueError(f"row {index} has a negative proportion")
        if abs(math.fsum(values) - 1.0) > tolerance:
            raise ValueError(f"row {index} does not sum to one")


@_equation("EQ-MEAS-DOE-008")
@_source("REF-CORNELL-2002", where=None, relation="background")
@_scientific_method(
    "uncertis.pseudo_components", operation="measurement.design.mixture_design"
)
def pseudo_components(
    rows: Sequence[Sequence[float]], lower: Sequence[float]
) -> tuple[Row, ...]:
    """Map a design in pseudo-components to actual proportions.

    With lower bounds ``L_i`` and ``L = sum L_i < 1`` the pseudo-component is
    ``x'_i = (x_i - L_i) / (1 - L)``, so ``x_i = L_i + (1 - L) x'_i``. The
    image of a simplex design has the same structure inside the region
    ``x_i >= L_i`` [EQ-MEAS-DOE-008].

    Args:
        rows: Design rows in pseudo-components (a simplex design).
        lower: Lower bound of each component; their sum must be below one.

    Returns:
        Rows of actual proportions, each summing to one.

    Raises:
        ValueError: If a bound is negative, the bounds sum to one or more, or
            the widths differ.

    References:
        [EQ-MEAS-DOE-008], [REF-CORNELL-2002].

    """
    check_mixture(rows)
    bounds = [require_finite_real(v, name="lower bound") for v in lower]
    if len(bounds) != len(rows[0]):
        raise ValueError("one lower bound per component is required")
    if min(bounds) < 0.0 or math.fsum(bounds) >= 1.0:
        raise ValueError("lower bounds must be non-negative with a sum below one")
    span = 1.0 - math.fsum(bounds)
    return tuple(
        tuple(b + span * float(v) for b, v in zip(bounds, row, strict=True))
        for row in rows
    )


@_equation("EQ-MEAS-DOE-009")
@_source("REF-SCHEFFE-1958", where=None, relation="background")
def scheffe_terms(components: int, model: str) -> tuple[str, ...]:
    """Return the term names of a Scheffe model.

    Names are ``x1``, ``x1*x2``, ``x1*x2*x3`` and, for the full cubic,
    ``x1*x2*(x1-x2)`` [EQ-MEAS-DOE-009].

    Args:
        components: Number of components ``q``.
        model: ``"linear"``, ``"quadratic"``, ``"special_cubic"`` or
            ``"cubic"``.

    Returns:
        The term names in model order.

    Raises:
        ValueError: If the model is unknown or needs more components than
            given.

    References:
        [EQ-MEAS-DOE-009], [REF-SCHEFFE-1958].

    """
    _check_components(components)
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")
    names = [f"x{i + 1}" for i in range(components)]
    if model == "linear":
        return tuple(names)
    pairs = list(itertools.combinations(range(components), 2))
    names += [f"x{i + 1}*x{j + 1}" for i, j in pairs]
    if model == "quadratic":
        return tuple(names)
    if model == "special_cubic":
        if components < 3:
            raise ValueError("the special cubic model needs three components")
        names += [
            f"x{i + 1}*x{j + 1}*x{k + 1}"
            for i, j, k in itertools.combinations(range(components), 3)
        ]
        return tuple(names)
    names += [f"x{i + 1}*x{j + 1}*(x{i + 1}-x{j + 1})" for i, j in pairs]
    return tuple(names)


@_equation("EQ-MEAS-DOE-009")
@_source("REF-SCHEFFE-1958", where=None, relation="background")
def scheffe_matrix(rows: Sequence[Sequence[float]], model: str) -> tuple[Row, ...]:
    """Return the model matrix of a Scheffe polynomial.

    There is no intercept column: on the simplex it equals the sum of the
    component columns [EQ-MEAS-DOE-009].

    Args:
        rows: Proportion rows (checked to lie on the simplex).
        model: ``"linear"``, ``"quadratic"``, ``"special_cubic"`` or
            ``"cubic"``.

    Returns:
        One row of term values per design row, in the order of
        :func:`scheffe_terms`.

    References:
        [EQ-MEAS-DOE-009], [REF-SCHEFFE-1958].

    """
    check_mixture(rows)
    q = len(rows[0])
    scheffe_terms(q, model)
    out: list[Row] = []
    for row in rows:
        x = [float(v) for v in row]
        values = list(x)
        if model != "linear":
            pairs = list(itertools.combinations(range(q), 2))
            values += [x[i] * x[j] for i, j in pairs]
            if model == "special_cubic":
                values += [
                    x[i] * x[j] * x[k]
                    for i, j, k in itertools.combinations(range(q), 3)
                ]
            elif model == "cubic":
                values += [x[i] * x[j] * (x[i] - x[j]) for i, j in pairs]
        out.append(tuple(values))
    return tuple(out)


@dataclass(frozen=True)
class ScheffeFit:
    """Least-squares fit of a Scheffe model.

    Args:
        model: Model name.
        terms: Term names.
        coefficients: Estimated coefficients.
        standard_errors: Their standard errors (``nan`` for a saturated fit).
        residual_df: ``n`` minus the number of terms.
        residual_variance: ``RSS / residual_df`` (``nan`` when saturated).
        fitted: Fitted responses.

    References:
        [EQ-MEAS-DOE-009], [REF-SCHEFFE-1958].

    """

    model: str
    terms: tuple[str, ...]
    coefficients: tuple[float, ...]
    standard_errors: tuple[float, ...]
    residual_df: int
    residual_variance: float
    fitted: tuple[float, ...]

    @_equation("EQ-MEAS-DOE-009")
    @_source("REF-SCHEFFE-1958", where=None, relation="background")
    def predict(self, point: Sequence[float]) -> float:
        """Return the fitted response at a mixture point.

        Args:
            point: Proportions summing to one.

        Returns:
            ``sum_t b_t f_t(x)``.

        References:
            [EQ-MEAS-DOE-009], [REF-SCHEFFE-1958].

        """
        row = scheffe_matrix([point], self.model)[0]
        return math.fsum(b * v for b, v in zip(self.coefficients, row, strict=True))


@_equation("EQ-MEAS-DOE-009")
@_source("REF-SCHEFFE-1958", where=None, relation="background")
@_scientific_method(
    "uncertis.fit_scheffe", operation="measurement.design.mixture_model_fit"
)
def fit_scheffe(
    rows: Sequence[Sequence[float]], response: Sequence[float], model: str = "quadratic"
) -> ScheffeFit:
    """Fit a Scheffe polynomial by least squares.

    Args:
        rows: Mixture design rows.
        response: One response per row.
        model: Scheffe model name.

    Returns:
        The fit. With as many runs as terms the fit interpolates and no
        variance is available.

    Raises:
        ValueError: If there are fewer runs than terms, the lengths differ or
            the model matrix is rank deficient (the design does not support
            the model).

    References:
        [EQ-MEAS-DOE-009], [REF-SCHEFFE-1958].

    """
    matrix = scheffe_matrix(rows, model)
    y = tuple(require_finite_real(v, name="response") for v in response)
    n, p = len(matrix), len(matrix[0])
    if len(y) != n:
        raise ValueError("one response per row is required")
    if n < p:
        raise ValueError("fewer runs than model terms")
    qr = householder_qr(matrix)
    if not qr.full_rank:
        raise ValueError(
            "the design does not support this Scheffe model (rank deficient)"
        )
    beta = tuple(qr.solve(y))
    fitted = tuple(
        math.fsum(b * v for b, v in zip(beta, row, strict=True)) for row in matrix
    )
    dof = n - p
    names = scheffe_terms(len(rows[0]), model)
    if dof > 0:
        rss = math.fsum((a - b) ** 2 for a, b in zip(y, fitted, strict=True))
        variance = rss / dof
        gram = qr.gram_inverse()
        se = tuple(math.sqrt(variance * gram[j][j]) for j in range(p))
    else:
        variance = math.nan
        se = tuple(math.nan for _ in range(p))
    return ScheffeFit(model, names, beta, se, dof, variance, fitted)
