"""GUM evaluation: Type A and B inputs, vector and implicit propagation, second order.

The law of propagation of uncertainty for a vector measurement model
``y = f(x)`` is ``Sigma_y = J Sigma_x J^T`` with ``J`` the Jacobian at the
estimate [EQ-MEAS-GUM-003]. This module returns the full output covariance,
the sensitivities and the signed contributions, with the derivative method
named: exact forward-mode automatic differentiation by default, or the
finite steps of one input standard uncertainty (Kragten's one-sided step or
its symmetric form).

Beyond first order, the module implements the quadratic variance terms the
GUM gives for independent normal inputs in the note to clause 5.1.2,
including the linear-cubic term, together with the mean correction
``0.5 sum_i f_ii u_i^2``, the expectation of the second-order Taylor
expansion [EQ-MEAS-GUM-004]. The estimate and the variance are always of the same
order. Implicit models ``F(y, x) = 0`` are solved by Newton's method and
propagated with ``J = -F_y^{-1} F_x`` from linear solves [EQ-MEAS-GUM-005].

Type A and Type B standard uncertainties, the Welch-Satterthwaite effective
degrees of freedom, joint coverage of marginal intervals and the exact
moments of a Gaussian quadratic form complete the toolkit
[EQ-MEAS-GUM-001], [EQ-MEAS-GUM-002], [EQ-MEAS-GUM-006].

The worked examples of GUM-5, JCGM 102 and NIST TN 1900 add the correlated
Welch-Satterthwaite formula [EQ-MEAS-GUM-013], the Type A evaluation of a
vector with its multivariate t covariance [EQ-MEAS-GUM-014], a linearization
table [EQ-MEAS-GUM-016], complex quantities in polar form
[EQ-MEAS-GUM-017] and the definiteness of a matrix as held
[EQ-MEAS-GUM-018]; the Monte Carlo side is in :mod:`uncertis.uq.gum.monte_carlo`.

References:
    [REF-JCGM-100-2008], [REF-JCGM-101-2008], [REF-KRAGTEN-1994].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real, require_probability
from uncertis.core._checks import integer_at_least, known_number
from uncertis.numerics import admath, hessian, jacobian
from uncertis.numerics.linalg import (
    cholesky_semidefinite,
    householder_qr,
    symmetric_eigen,
)
from uncertis.stats.distributions import ChiSquare, StudentT

__all__ = [
    "GaussianQuadraticMoments",
    "GumPropagation",
    "ImplicitPropagation",
    "LinearizationRow",
    "LinearizationTable",
    "MatrixDefiniteness",
    "TypeAEvaluation",
    "VectorTypeAEvaluation",
    "WelchSatterthwaite",
    "chi_square_radius",
    "complex_product",
    "complex_quotient",
    "flag_repeated_inputs",
    "gaussian_quadratic_moments",
    "implicit_propagation",
    "joint_box_coverage",
    "joint_box_halfwidth",
    "linearization_table",
    "matrix_definiteness",
    "polar_to_rectangular",
    "propagate_gum",
    "type_a_evaluation",
    "type_a_vector_evaluation",
    "type_b_standard_uncertainty",
    "welch_satterthwaite",
    "welch_satterthwaite_correlated",
]

_NORMAL = NormalDist()
Matrix = tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class TypeAEvaluation:
    """Type A evaluation of a series of independent indications.

    Args:
        n: Number of indications.
        mean: Arithmetic mean.
        s: Experimental standard deviation (divisor ``n - 1``).
        u_mean: ``s / sqrt(n)``, the GUM standard uncertainty of the mean.
        dof: ``n - 1``.
        u_t: Standard deviation of the scaled and shifted ``t_(n-1)``
            state-of-knowledge distribution, ``sqrt((n-1)/(n-3)) s/sqrt(n)``;
            ``None`` for ``n <= 3``, where that variance does not exist.

    References:
        [EQ-MEAS-GUM-001], [REF-JCGM-100-2008, Section 4.2],
        [REF-JCGM-101-2008, Section 6.4.9].

    """

    n: int
    mean: float
    s: float
    u_mean: float
    dof: int
    u_t: float | None


@_equation("EQ-MEAS-GUM-001")
@_source(
    "REF-JCGM-100-2008",
    where="Sections 4.2.1-4.2.3, Eqs. (3)-(5)",
    review="equation_read",
    relation="background",
    note="Mean, sample variance and variance of the mean.",
)
@_scientific_method(
    "uncertis.type_a_evaluation",
    operation="measurement.uncertainty.repeated_reading_summary",
)
def type_a_evaluation(readings: Sequence[float]) -> TypeAEvaluation:
    """Evaluate the mean of repeated indications and its standard uncertainty.

    Args:
        readings: At least two finite indications.

    Returns:
        The mean, ``s``, both standard uncertainties and the degrees of
        freedom.

    Raises:
        ValueError: If fewer than two readings are given.

    References:
        [EQ-MEAS-GUM-001], [REF-JCGM-100-2008, Section 4.2].

    """
    values = [require_finite_real(v, name="reading") for v in readings]
    n = len(values)
    if n < 2:
        raise ValueError("a Type A evaluation needs at least two readings")
    mean = math.fsum(values) / n
    s = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (n - 1))
    u_mean = s / math.sqrt(n)
    u_t = math.sqrt((n - 1) / (n - 3)) * u_mean if n > 3 else None
    return TypeAEvaluation(n, mean, s, u_mean, n - 1, u_t)


_TYPE_B = {
    "rectangular": math.sqrt(3.0),
    "triangular": math.sqrt(6.0),
    "arcsine": math.sqrt(2.0),
}


@_equation("EQ-MEAS-GUM-001")
@_source(
    "REF-JCGM-100-2008",
    where="Sections 4.3.3, 4.3.7 and 4.3.9",
    review="equation_read",
    relation="background",
    note=(
        "Supports normal coverage conversion and rectangular or triangular "
        "bounds; the arcsine branch is covered by the supplement."
    ),
)
@_scientific_method(
    "uncertis.type_b_standard_uncertainty",
    operation="measurement.uncertainty.interval_standard_uncertainty",
)
def type_b_standard_uncertainty(
    half_width: float, law: str, *, coverage_factor: float | None = None
) -> float:
    """Return the standard uncertainty of a stated half-width.

    Args:
        half_width: ``a``, the half-width of the interval ``[-a, a]`` or the
            expanded uncertainty of a normal law.
        law: ``"rectangular"`` (``a / sqrt(3)``), ``"triangular"``
            (``a / sqrt(6)``), ``"arcsine"`` (U-shaped, ``a / sqrt(2)``) or
            ``"normal"`` (``a / k``).
        coverage_factor: ``k`` for the normal law; required there and
            refused elsewhere.

    Returns:
        The standard uncertainty.

    Raises:
        ValueError: If the law is unknown, ``a`` is negative, or ``k`` is
            missing or misplaced.

    References:
        [EQ-MEAS-GUM-001], [REF-JCGM-100-2008, Section 4.3].

    """
    a = require_finite_real(half_width, name="half_width")
    if a < 0.0:
        raise ValueError("half_width must be non-negative")
    if law == "normal":
        if coverage_factor is None:
            raise ValueError("the normal law needs a coverage factor")
        k = require_finite_real(coverage_factor, name="coverage_factor")
        if k <= 0.0:
            raise ValueError("coverage_factor must be positive")
        return a / k
    if coverage_factor is not None:
        raise ValueError("a coverage factor applies to the normal law only")
    if law not in _TYPE_B:
        raise ValueError(
            f"unknown law {law!r}; use rectangular, triangular, arcsine or normal"
        )
    return a / _TYPE_B[law]


_ORDINARY_EXPONENT = 200


@_equation("EQ-MEAS-GUM-002")
def _power_of_two_exponent(amplitudes: Sequence[float]) -> int:
    """Return the exact power-of-two exponent that centres a set of amplitudes.

    The fourth power of an amplitude is formed by the Welch-Satterthwaite
    sums, so amplitudes outside ``[2^-200, 2^200]`` would overflow or
    underflow although only their ratios matter. For amplitudes in that
    wide ordinary range the exponent is zero and nothing is rescaled, which
    keeps every ordinary result bit-identical.

    Args:
        amplitudes: Finite non-negative magnitudes.

    Returns:
        ``e`` such that ``ldexp(a, -e)`` brings the largest amplitude into
        ``[0.5, 1)``, or ``0`` for ordinary data and for all-zero input.

    References:
        [EQ-MEAS-GUM-002]. No mathematical equation is evaluated; the
        rescaling by a power of two is exact.

    """
    largest = max(amplitudes, default=0.0)
    if largest == 0.0:
        return 0
    exponent = math.frexp(largest)[1]
    return 0 if abs(exponent) <= _ORDINARY_EXPONENT else exponent


@_equation("EQ-MEAS-GUM-002")
def _unscale_uncertainty(value: float, exponent: int) -> float:
    """Return ``value * 2**exponent`` or refuse a result beyond the doubles.

    Args:
        value: A rescaled uncertainty.
        exponent: The exponent returned by :func:`_power_of_two_exponent`.

    Returns:
        The uncertainty in the original unit.

    Raises:
        ValueError: If the result overflows or underflows the double range.

    References:
        [EQ-MEAS-GUM-002]. No mathematical equation is evaluated.

    """
    try:
        result = math.ldexp(value, exponent)
    except OverflowError as error:
        raise ValueError(
            "the combined uncertainty is not representable as a double"
        ) from error
    if result == 0.0 and value != 0.0:
        raise ValueError("the combined uncertainty underflows the double range")
    return result


@dataclass(frozen=True)
class WelchSatterthwaite:
    """Combined uncertainty with effective degrees of freedom.

    Args:
        combined: ``u_c = sqrt(sum u_i^2)``.
        effective_dof: ``u_c^4 / sum(u_i^4 / nu_i)``, unrounded; infinite
            when every ``nu_i`` is.
        probability: Coverage probability.
        coverage_factor: ``t_((1+p)/2)(nu_eff)``, or the normal quantile for
            infinite degrees of freedom.
        expanded: ``k u_c``.

    References:
        [EQ-MEAS-GUM-002], [REF-JCGM-100-2008, Annex G.4].

    """

    combined: float
    effective_dof: float
    probability: float
    coverage_factor: float
    expanded: float


@_equation("EQ-MEAS-GUM-002")
@_source(
    "REF-JCGM-100-2008",
    where="Annex G.4.1, Eqs. (G.2a)-(G.2b)",
    review="equation_read",
    relation="background",
    note="Effective degrees of freedom for independent inputs.",
)
@_scientific_method(
    "uncertis.welch_satterthwaite",
    operation="measurement.uncertainty.combined_standard_uncertainty",
)
def welch_satterthwaite(
    contributions: Sequence[float], dofs: Sequence[float], *, probability: float = 0.95
) -> WelchSatterthwaite:
    """Combine independent contributions and their degrees of freedom.

    Args:
        contributions: Standard-uncertainty contributions ``|c_i| u_i``.
        dofs: Degrees of freedom ``nu_i > 0``; ``math.inf`` for exactly
            known contributions.
        probability: Coverage probability.

    Returns:
        ``u_c``, ``nu_eff``, ``k`` and ``U``. The degrees of freedom are not
        truncated to an integer.

    Raises:
        ValueError: If the lengths differ, a value is outside its domain, or
            the combined uncertainty is not representable as a double. The
            contributions are rescaled by an exact power of two taken from
            the largest one, so ``nu_eff`` does not depend on the unit.

    References:
        [EQ-MEAS-GUM-002], [REF-JCGM-100-2008, Annex G.4].

    """
    if len(contributions) != len(dofs) or not contributions:
        raise ValueError("one degree of freedom per contribution is required")
    u = [abs(require_finite_real(v, name="contribution")) for v in contributions]
    nu = [float(v) for v in dofs]
    if any(not v > 0.0 for v in nu):
        raise ValueError("degrees of freedom must be positive")
    p = require_probability(probability, name="probability")
    exponent = _power_of_two_exponent(u)
    u = [math.ldexp(v, -exponent) for v in u] if exponent else u
    uc = math.sqrt(math.fsum(v * v for v in u))
    denominator = math.fsum(
        ui**4 / ni for ui, ni in zip(u, nu, strict=True) if math.isfinite(ni)
    )
    nu_eff = math.inf if denominator == 0.0 else uc**4 / denominator
    if exponent:
        uc = _unscale_uncertainty(uc, exponent)
    q = 0.5 + p / 2.0
    k = (
        _NORMAL.inv_cdf(q)
        if math.isinf(nu_eff)
        else float(StudentT(nu_eff).quantile(q))
    )
    return WelchSatterthwaite(uc, nu_eff, p, k, k * uc)


@_equation("EQ-MEAS-GUM-006")
@_scientific_method(
    "uncertis.joint_box_coverage", operation="uq.coverage.joint_box_probability_product"
)
def joint_box_coverage(probability: float, dimension: int) -> float:
    """Return the joint coverage of independent marginal intervals.

    Args:
        probability: Coverage of each marginal interval.
        dimension: Number of independent components.

    Returns:
        ``p^d``: five 95 % intervals cover jointly only 77 %.

    References:
        [EQ-MEAS-GUM-006].

    """
    p = require_probability(probability, name="probability")
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
        raise ValueError("dimension must be a positive integer")
    return p**dimension


@_equation("EQ-MEAS-GUM-006")
@_scientific_method(
    "uncertis.joint_box_halfwidth", operation="uq.coverage.joint_box_factor"
)
def joint_box_halfwidth(probability: float, dimension: int) -> float:
    """Return the half-width, in standard deviations, of a joint box.

    Args:
        probability: Joint coverage wanted.
        dimension: Number of independent standard normal components.

    Returns:
        ``z_((1 + p^(1/d)) / 2)``.

    References:
        [EQ-MEAS-GUM-006].

    """
    p = require_probability(probability, name="probability")
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
        raise ValueError("dimension must be a positive integer")
    return _NORMAL.inv_cdf(0.5 * (1.0 + p ** (1.0 / dimension)))


@_equation("EQ-MEAS-GUM-006")
@_source(
    "REF-JCGM-102-2011",
    where="Sections 6.5.2.3(a) and 6.5.3(a), Eqs. (16)-(17)",
    review="equation_read",
    relation="background",
    note=(
        "The squared Mahalanobis radius for Gaussian coverage is a chi-squared "
        "quantile."
    ),
)
@_scientific_method(
    "uncertis.chi_square_radius", operation="uq.coverage.ellipsoid_radius"
)
def chi_square_radius(probability: float, dimension: int) -> float:
    """Return the squared Mahalanobis radius of a joint normal coverage ellipsoid.

    Args:
        probability: Coverage probability.
        dimension: Dimension of the normal vector.

    Returns:
        ``chi2_p(d)``.

    References:
        [EQ-MEAS-GUM-006], [REF-JCGM-102-2011].

    """
    p = require_probability(probability, name="probability")
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
        raise ValueError("dimension must be a positive integer")
    return float(ChiSquare(dimension).quantile(p))


@dataclass(frozen=True)
class GaussianQuadraticMoments:
    """Exact mean and variance of ``x^T A x + b^T x + c`` for normal ``x``.

    Args:
        mean: ``tr(A S) + mu^T A mu + b^T mu + c``.
        variance: ``2 tr(A S A S) + (2 A mu + b)^T S (2 A mu + b)``.

    References:
        [EQ-MEAS-GUM-006].

    """

    mean: float
    variance: float

    @property
    @_equation("EQ-MEAS-GUM-006")
    def sd(self) -> float:
        """Return the standard deviation.

        Returns:
            ``sqrt(variance)``.

        References:
            [EQ-MEAS-GUM-006].

        """
        return math.sqrt(self.variance)


@_source("REF-JCGM-102-2011", where=None, relation="background")
def _square(m: Sequence[Sequence[float]], n: int, name: str) -> list[list[float]]:
    """Validate an ``n x n`` matrix.

    Args:
        m: Candidate matrix.
        n: Required order.
        name: Name used in the error message.

    Returns:
        The matrix as lists of floats.

    Raises:
        ValueError: If the shape is wrong or an entry is not finite.

    References:
        [REF-JCGM-102-2011]. No mathematical equation is evaluated.

    """
    if len(m) != n or any(len(row) != n for row in m):
        raise ValueError(f"{name} must be {n} x {n}")
    return [[require_finite_real(v, name=name) for v in row] for row in m]


@_equation("EQ-MEAS-GUM-006")
@_scientific_method(
    "uncertis.gaussian_quadratic_moments",
    operation="uq.propagation.quadratic_form_moments",
)
def gaussian_quadratic_moments(
    a_matrix: Sequence[Sequence[float]],
    b_vector: Sequence[float],
    c: float,
    mean: Sequence[float],
    covariance: Sequence[Sequence[float]],
) -> GaussianQuadraticMoments:
    """Return the exact moments of a quadratic form of a normal vector.

    Args:
        a_matrix: Symmetric ``A``.
        b_vector: Linear coefficients ``b``.
        c: Constant.
        mean: ``mu``.
        covariance: ``S``.

    Returns:
        The exact mean and variance; first-order propagation misses the
        trace terms, which dominate near a stationary point.

    Raises:
        ValueError: If the shapes disagree.

    References:
        [EQ-MEAS-GUM-006].

    """
    n = len(mean)
    mu = [require_finite_real(v, name="mean") for v in mean]
    a = _square(a_matrix, n, "a_matrix")
    s = _square(covariance, n, "covariance")
    if len(b_vector) != n:
        raise ValueError("b_vector must match the mean")
    b = [require_finite_real(v, name="b_vector") for v in b_vector]
    const = require_finite_real(c, name="c")
    a_s = [
        [math.fsum(a[i][k] * s[k][j] for k in range(n)) for j in range(n)]
        for i in range(n)
    ]
    a_mu = [math.fsum(a[i][k] * mu[k] for k in range(n)) for i in range(n)]
    trace_as = math.fsum(a_s[i][i] for i in range(n))
    trace_asas = math.fsum(a_s[i][k] * a_s[k][i] for i in range(n) for k in range(n))
    grad = [2.0 * a_mu[i] + b[i] for i in range(n)]
    m = (
        trace_as
        + math.fsum(mu[i] * a_mu[i] for i in range(n))
        + math.fsum(b[i] * mu[i] for i in range(n))
    )
    var = 2.0 * trace_asas + math.fsum(
        grad[i] * s[i][j] * grad[j] for i in range(n) for j in range(n)
    )
    return GaussianQuadraticMoments(m + const, var)


@dataclass(frozen=True)
class GumPropagation:
    """Result of propagating uncertainty through ``y = f(x)``.

    Args:
        estimate: Output estimate; for ``order=2`` it includes the mean
            correction ``0.5 sum_i f_ii u_i^2``.
        first_order_estimate: ``f(x)``.
        covariance: Output covariance.
        standard_uncertainties: Square roots of its diagonal.
        correlation: Output correlation matrix (zero rows for zero
            uncertainty).
        jacobian: Sensitivities ``d y_k / d x_i``.
        derivative_method: ``"autodiff"``, ``"symmetric"`` (steps of
            ``+-u_i``) or ``"kragten"`` (one-sided step ``+u_i``).
        order: 1 or 2.
        contributions: For a scalar output, the signed ``c_i u_i``.
        cross_terms: For a scalar output, ``2 c_i c_j S_ij`` for ``i < j``;
            a signed cross-term is not a variance of its own.
        second_order_terms: For ``order=2``, ``sqrt(t_ij + t_ji)`` for each
            input pair whose quadratic term is not zero, keyed by ``(i, j)``
            with ``i <= j``.

    References:
        [EQ-MEAS-GUM-003], [EQ-MEAS-GUM-004].

    """

    estimate: tuple[float, ...]
    first_order_estimate: tuple[float, ...]
    covariance: Matrix
    standard_uncertainties: tuple[float, ...]
    correlation: Matrix
    jacobian: Matrix
    derivative_method: str
    order: int
    contributions: tuple[float, ...] | None
    cross_terms: dict[tuple[int, int], float] | None
    second_order_terms: dict[tuple[int, int], float] | None

    @property
    @_equation("EQ-MEAS-GUM-003")
    def u(self) -> float:
        """Return the standard uncertainty of a scalar output.

        Returns:
            ``standard_uncertainties[0]``.

        Raises:
            ValueError: If the output is a vector.

        References:
            [EQ-MEAS-GUM-003]. No mathematical equation is evaluated.

        """
        if len(self.standard_uncertainties) != 1:
            raise ValueError(
                "u is defined for a scalar output; use standard_uncertainties"
            )
        return self.standard_uncertainties[0]


@_equation("EQ-MEAS-GUM-003")
def _as_vector(output: object) -> tuple[Any, ...]:
    """Return a model output as a tuple.

    Args:
        output: A number or a sequence.

    Returns:
        The output as a tuple.

    References:
        [EQ-MEAS-GUM-003]. No mathematical equation is evaluated.

    """
    if isinstance(output, Sequence) and not isinstance(output, str | bytes):
        return tuple(output)
    return (output,)


@_equation("EQ-MEAS-GUM-003")
def _correlation(cov: Sequence[Sequence[float]]) -> Matrix:
    """Return the correlation matrix of a covariance.

    Args:
        cov: Covariance matrix.

    Returns:
        Correlations; rows and columns of zero variance are zero, with a
        unit diagonal.

    References:
        [EQ-MEAS-GUM-003]. No mathematical equation is evaluated beyond the
        scaling.

    """
    n = len(cov)
    sd = [math.sqrt(max(cov[i][i], 0.0)) for i in range(n)]
    return tuple(
        tuple(
            1.0
            if i == j
            else (cov[i][j] / (sd[i] * sd[j]) if sd[i] > 0 and sd[j] > 0 else 0.0)
            for j in range(n)
        )
        for i in range(n)
    )


@_equation("EQ-MEAS-GUM-003")
def _sandwich(jac: Sequence[Sequence[float]], cov: Sequence[Sequence[float]]) -> Matrix:
    """Return ``J S J^T``.

    Args:
        jac: ``m x n`` Jacobian.
        cov: ``n x n`` covariance.

    Returns:
        The ``m x m`` product, symmetrized.

    References:
        [EQ-MEAS-GUM-003].

    """
    m, n = len(jac), len(cov)
    js = [
        [math.fsum(jac[k][i] * cov[i][j] for i in range(n)) for j in range(n)]
        for k in range(m)
    ]
    out = [
        [math.fsum(js[a][j] * jac[b][j] for j in range(n)) for b in range(m)]
        for a in range(m)
    ]
    return tuple(
        tuple(0.5 * (out[a][b] + out[b][a]) for b in range(m)) for a in range(m)
    )


_COVARIANCE_TOLERANCE = 1e-12


@_equation("EQ-MEAS-GUM-003")
@_source(
    "REF-JCGM-100-2008",
    where="Section 5.2.2",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (www.bipm.org).",
)
@_source(
    "REF-JCGM-102-2011",
    where="Section 3.21",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (www.bipm.org).",
)
def _check_covariance(cov: Sequence[Sequence[float]]) -> None:
    """Refuse a matrix that is not a covariance matrix.

    The test is made on the correlation matrix ``r_ij = s_ij / (u_i u_j)``, so
    it does not depend on the unit of any input. A covariance is accepted when
    it is symmetric to ``1e-12`` of ``u_i u_j`` and its correlation matrix is
    positive semidefinite to the same relative tolerance (the pivot floors of
    :func:`uncertis.numerics.linalg.cholesky_semidefinite`); ``1e-12`` is about
    4500 double-precision units, above the rounding of an ordinary covariance
    assembled by the caller and far below any real violation. Perfectly
    correlated inputs, whose covariance is singular, are accepted.

    Args:
        cov: Square matrix of finite numbers with a non-negative diagonal.

    Raises:
        ValueError: If the matrix is not symmetric, has a non-zero covariance
            with a zero variance, or is not positive semidefinite.

    Equation:
        [EQ-MEAS-GUM-003].

    References:
        [REF-JCGM-100-2008, Section 5.2.2], [REF-JCGM-102-2011, Section 3.21].

    """
    n = len(cov)
    sd = [math.sqrt(cov[i][i]) for i in range(n)]
    corr = [[0.0] * n for _ in range(n)]
    for i in range(n):
        corr[i][i] = 1.0 if sd[i] > 0.0 else 0.0
        for j in range(i):
            if sd[i] == 0.0 or sd[j] == 0.0:
                if cov[i][j] != 0.0 or cov[j][i] != 0.0:
                    raise ValueError(
                        "covariance has a non-zero entry in the row of a "
                        "zero variance, so it is not positive semidefinite"
                    )
                continue
            upper = cov[j][i] / sd[i] / sd[j]
            lower = cov[i][j] / sd[i] / sd[j]
            if abs(upper - lower) > _COVARIANCE_TOLERANCE:
                raise ValueError("covariance must be symmetric")
            corr[i][j] = corr[j][i] = 0.5 * (upper + lower)
    try:
        cholesky_semidefinite(tuple(tuple(row) for row in corr))
    except ValueError as error:
        raise ValueError("covariance must be positive semidefinite") from error


@_equation("EQ-MEAS-GUM-003")
@_equation("EQ-MEAS-GUM-004")
@_source("REF-KRAGTEN-1994", where=None, relation="background")
@_scientific_method(
    "uncertis.propagate_gum", operation="uq.uncertainty.propagate_covariance"
)
def propagate_gum(
    model: Callable[[Sequence[Any]], Any],
    x: Sequence[float],
    covariance: Sequence[Sequence[float]],
    *,
    derivatives: str = "autodiff",
    order: int = 1,
) -> GumPropagation:
    """Propagate an input estimate and covariance through a measurement model.

    Args:
        model: ``f(x)`` returning a number or a sequence. With
            ``derivatives="autodiff"`` it must be written with arithmetic
            operators and :class:`uncertis.numerics.admath` functions.
        x: Input estimates.
        covariance: Input covariance, symmetric and positive semidefinite (a
            singular covariance, such as an exact common reference or
            perfectly correlated inputs, is accepted). The check is made on
            the correlation matrix with a relative tolerance of ``1e-12``.
        derivatives: ``"autodiff"`` (exact), ``"symmetric"`` (central steps
            of one standard uncertainty) or ``"kragten"`` (one-sided steps of
            one standard uncertainty, with an ``O(u)`` bias). The two
            finite-difference options step by a whole standard uncertainty
            and therefore return a secant slope over ``x +/- u``, not the
            derivative: use them only when the model is close to linear over
            one standard uncertainty. For ``exp`` at ``0`` with ``u = 2`` the
            exact sensitivity gives ``u(y) = 2.0`` while ``"symmetric"``
            returns ``3.63`` and ``"kragten"`` ``6.39``; for ``sin`` at ``0``
            with ``u = pi`` the exact value is ``pi`` while ``"symmetric"``
            returns about ``1e-16``. For a strongly non-linear model use the
            default ``"autodiff"``, ``order=2``, or the Monte Carlo
            propagation (:func:`uncertis.uq.gum.budget.monte_carlo_budget`).
        order: 1, or 2 for the GUM second-order terms (scalar output,
            uncorrelated inputs, ``derivatives="autodiff"``).

    Returns:
        Estimate, covariance, sensitivities and contributions.

    Raises:
        ValueError: If an option is unknown, the shapes disagree, the
            covariance is not symmetric and positive semidefinite, an output
            variance is negative beyond rounding, or the second-order
            conditions are not met.
        AutodiffUnsupportedError: If the model does not accept dual numbers;
            use ``derivatives="symmetric"``.

    References:
        [EQ-MEAS-GUM-003], [EQ-MEAS-GUM-004], [REF-KRAGTEN-1994].

    """
    point = [require_finite_real(v, name="x") for v in x]
    n = len(point)
    cov = _square(covariance, n, "covariance")
    if any(cov[i][i] < 0.0 for i in range(n)):
        raise ValueError("covariance diagonal must be non-negative")
    _check_covariance(cov)
    if derivatives not in ("autodiff", "symmetric", "kragten"):
        raise ValueError("derivatives must be 'autodiff', 'symmetric' or 'kragten'")
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    u = [math.sqrt(cov[i][i]) for i in range(n)]
    base = tuple(float(v) for v in _as_vector(model(point)))
    m = len(base)
    if derivatives == "autodiff":
        jac = jacobian(lambda z: _as_vector(model(z)), point)
    else:
        cols: list[tuple[float, ...]] = []
        for i in range(n):
            if u[i] == 0.0:
                cols.append((0.0,) * m)
                continue
            up = list(point)
            up[i] += u[i]
            f_up = _as_vector(model(up))
            if derivatives == "kragten":
                cols.append(tuple((float(f_up[k]) - base[k]) / u[i] for k in range(m)))
            else:
                down = list(point)
                down[i] -= u[i]
                f_down = _as_vector(model(down))
                cols.append(
                    tuple(
                        (float(f_up[k]) - float(f_down[k])) / (2.0 * u[i])
                        for k in range(m)
                    )
                )
        jac = tuple(tuple(cols[i][k] for i in range(n)) for k in range(m))
    out_cov = _sandwich(jac, cov)
    estimate = base
    contributions = cross = second = None
    if m == 1:
        c = jac[0]
        contributions = tuple(c[i] * u[i] for i in range(n))
        cross = {
            (i, j): 2.0 * c[i] * c[j] * cov[i][j]
            for i in range(n)
            for j in range(i + 1, n)
            if cov[i][j] != 0.0
        }
    terms: list[list[float]] = []
    if order == 2:
        if m != 1:
            raise ValueError("second-order terms are implemented for a scalar output")
        if derivatives != "autodiff":
            raise ValueError("second-order terms need derivatives='autodiff'")
        if any(cov[i][j] != 0.0 for i in range(n) for j in range(n) if i != j):
            raise ValueError("the GUM second-order terms assume uncorrelated inputs")

        def scalar(z: Sequence[Any]) -> Any:
            """Return the single model output.

            References:
                [EQ-MEAS-GUM-004]. No mathematical equation is evaluated.

            """
            return _as_vector(model(z))[0]

        h = hessian(scalar, point)
        third = [[0.0] * n for _ in range(n)]
        for i in range(n):
            if u[i] == 0.0:
                continue
            step = 1e-3 * u[i]
            plus, minus = list(point), list(point)
            plus[i] += step
            minus[i] -= step
            h_plus, h_minus = hessian(scalar, plus), hessian(scalar, minus)
            for j in range(n):
                third[i][j] = (h_plus[j][j] - h_minus[j][j]) / (2.0 * step)
        g = jac[0]
        terms = [
            [
                (0.5 * h[i][j] ** 2 + g[i] * third[i][j]) * u[i] ** 2 * u[j] ** 2
                for j in range(n)
            ]
            for i in range(n)
        ]
        extra = math.fsum(terms[i][j] for i in range(n) for j in range(n))
        shift = 0.5 * math.fsum(h[i][i] * u[i] ** 2 for i in range(n))
        estimate = (base[0] + shift,)
        out_cov = ((out_cov[0][0] + extra,),)
        second = {}
        for i in range(n):
            for j in range(i, n):
                pair = terms[i][j] + (terms[j][i] if j != i else 0.0)
                if pair != 0.0:
                    second[(i, j)] = math.copysign(math.sqrt(abs(pair)), pair)
    for k in range(len(out_cov)):
        magnitude = math.fsum(
            abs(jac[k][i] * jac[k][j] * cov[i][j]) for i in range(n) for j in range(n)
        )
        if order == 2:
            magnitude += math.fsum(abs(t) for row in terms for t in row)
        if out_cov[k][k] < -_COVARIANCE_TOLERANCE * magnitude:
            raise ValueError(
                f"the variance of output {k} is negative beyond rounding "
                f"({out_cov[k][k]!r}); the second-order terms or the covariance "
                "are inconsistent"
            )
    sds = tuple(math.sqrt(max(out_cov[k][k], 0.0)) for k in range(len(out_cov)))
    return GumPropagation(
        estimate=estimate,
        first_order_estimate=base,
        covariance=out_cov,
        standard_uncertainties=sds,
        correlation=_correlation(out_cov),
        jacobian=jac,
        derivative_method=derivatives,
        order=order,
        contributions=contributions,
        cross_terms=cross,
        second_order_terms=second,
    )


@dataclass(frozen=True)
class ImplicitPropagation:
    """Result of propagating uncertainty through ``F(y, x) = 0``.

    Args:
        converged: Whether Newton's method met the residual tolerance with
            a last step that is small against the iterate.
        estimate: Solution ``y``; the last iterate when not converged.
        covariance: ``J S J^T`` with ``J = -F_y^{-1} F_x``; ``None`` when
            not converged or ``F_y`` is singular.
        standard_uncertainties: Square roots of the diagonal, or ``None``.
        correlation: Output correlation, or ``None``.
        jacobian: ``dy / dx``, or ``None``.
        iterations: Newton iterations used.
        residual_norm: ``max |F(y, x)|`` at the estimate.
        condition_estimate: ``max |R_ii| / min |R_ii|`` of the QR factor of
            ``F_y``, a lower bound on its 2-norm condition number.
        diagnostic: Why Newton's method gave up (a singular ``F_y``, an
            iterate or residual outside the double range, a last step that
            is not small, an exhausted budget); empty when converged. Not a
            constructor argument.

    References:
        [EQ-MEAS-GUM-005].

    """

    converged: bool
    estimate: tuple[float, ...]
    covariance: Matrix | None
    standard_uncertainties: tuple[float, ...] | None
    correlation: Matrix | None
    jacobian: Matrix | None
    iterations: int
    residual_norm: float
    condition_estimate: float
    diagnostic: str = field(default="", init=False)


@_equation("EQ-MEAS-GUM-005")
def _unresolved(
    y: Sequence[float],
    iterations: int,
    residual_norm: float,
    condition: float,
    diagnostic: str,
) -> ImplicitPropagation:
    """Return a result of a Newton iteration that did not converge.

    Args:
        y: Last finite iterate.
        iterations: Newton steps taken.
        residual_norm: ``max |F|`` at ``y``.
        condition: Condition estimate of ``F_y`` at ``y``.
        diagnostic: Reason for giving up.

    Returns:
        A result without covariance, uncertainties, correlation or Jacobian.

    References:
        [EQ-MEAS-GUM-005]. No mathematical equation is evaluated.

    """
    result = ImplicitPropagation(
        False, tuple(y), None, None, None, None, iterations, residual_norm, condition
    )
    object.__setattr__(result, "diagnostic", diagnostic)
    return result


@_equation("EQ-MEAS-GUM-005")
@_scientific_method(
    "uncertis.implicit_propagation", operation="uq.propagation.implicit_solution"
)
def implicit_propagation(
    residual: Callable[[Sequence[Any], Sequence[Any]], Sequence[Any]],
    y0: Sequence[float],
    x: Sequence[float],
    covariance: Sequence[Sequence[float]],
    *,
    tolerance: float = 1e-12,
    max_iterations: int = 50,
) -> ImplicitPropagation:
    """Solve ``F(y, x) = 0`` near ``y0`` and propagate the input covariance.

    The starting point selects the branch when several roots exist; the
    solver tolerance is numerical and separate from the uncertainty.

    Newton's method is accepted as converged only when two tests hold at the
    same iterate: the residual ``max |F|`` is at most ``tolerance (1 + max
    |y|)``, and the last Newton step ``max |dy|`` is at most
    ``sqrt(tolerance) (1 + max |y|)``. The residual test alone is not enough:
    the factor ``1 + max |y|`` grows with an iterate that runs away, so a
    diverging sequence would pass it. A runaway sequence takes steps that are
    as large as its iterate, so it never meets the step test, while a
    convergent one has steps that shrink with the error (the square root is
    the size of the last step of a quadratically convergent sequence whose
    residual has just reached the tolerance).

    Args:
        residual: ``F(y, x)`` returning one value per unknown, written with
            arithmetic operators and :class:`uncertis.numerics.admath`.
        y0: Starting point on the wanted branch.
        x: Input estimates.
        covariance: Input covariance.
        tolerance: Convergence threshold on ``max |F|``, scaled by
            ``1 + max |y|``; its square root is the threshold of the last
            step, scaled the same way.
        max_iterations: Newton iteration budget.

    Returns:
        The solution, its covariance and diagnostics; an unresolved result
        (``converged=False``, the reason in ``diagnostic``, the last finite
        iterate as ``estimate``, no covariance) instead of an exception when
        Newton fails: a singular ``F_y``, a step or residual outside the
        double range, an iteration that does not settle within the budget.

    Raises:
        ValueError: If the shapes disagree.

    References:
        [EQ-MEAS-GUM-005].

    """
    integer_at_least(max_iterations, "max_iterations")
    xs = [require_finite_real(v, name="x") for v in x]
    n = len(xs)
    cov = _square(covariance, n, "covariance")
    y = [require_finite_real(v, name="y0") for v in y0]
    m = len(y)
    tol = require_finite_real(tolerance, name="tolerance")

    def norm(values: Sequence[Any]) -> float:
        """Return the largest absolute residual.

        References:
            [EQ-MEAS-GUM-005]. No mathematical equation is evaluated.

        """
        return max(abs(float(v)) for v in values)

    def fy(point: Sequence[float]) -> Matrix:
        """Return ``dF / dy`` at ``point``.

        References:
            [EQ-MEAS-GUM-005].

        """
        return jacobian(lambda z: tuple(residual(z, xs)), point)

    step_tol = math.sqrt(max(tol, 0.0))
    iterations = 0
    current = list(residual(y, xs))
    if len(current) != m:
        raise ValueError("the residual must return one value per unknown")
    converged = norm(current) <= tol * (1.0 + max(abs(v) for v in y))
    diagnostic = ""
    while not converged and iterations < max_iterations:
        try:
            qr = householder_qr(fy(y))
            if not qr.full_rank:
                diagnostic = "the Jacobian dF/dy is singular at the iterate"
                break
            step = qr.solve(tuple(-float(v) for v in current))
            candidate = [y[i] + step[i] for i in range(m)]
            trial = list(residual(candidate, xs))
            if not all(math.isfinite(v) for v in candidate) or not all(
                math.isfinite(float(v)) for v in trial
            ):
                raise OverflowError
        except OverflowError:
            diagnostic = "the Newton iterate left the double range"
            break
        size = max(abs(float(v)) for v in step)
        y, current = candidate, trial
        iterations += 1
        scale = 1.0 + max(abs(v) for v in y)
        converged = norm(current) <= tol * scale and size <= step_tol * scale
    if not converged and not diagnostic:
        if norm(current) <= tol * (1.0 + max(abs(v) for v in y)):
            diagnostic = "the last Newton step is not small against the iterate"
        else:
            diagnostic = "Newton's method did not settle within the iteration budget"
    try:
        jy = fy(y)
        qr = householder_qr(jy)
    except OverflowError:
        return _unresolved(
            y,
            iterations,
            norm(current),
            math.inf,
            "the Jacobian dF/dy left the double range",
        )
    diag = [abs(qr.r[i][i]) for i in range(m)]
    condition = max(diag) / min(diag) if min(diag) > 0.0 else math.inf
    residual_norm = norm(current)
    if not converged:
        return _unresolved(y, iterations, residual_norm, condition, diagnostic)
    if not qr.full_rank:
        return _unresolved(
            y,
            iterations,
            residual_norm,
            condition,
            "the Jacobian dF/dy is singular at the solution",
        )
    jx = jacobian(lambda z: tuple(residual(y, z)), xs)
    columns = [qr.solve(tuple(-jx[k][i] for k in range(m))) for i in range(n)]
    jac = tuple(tuple(columns[i][k] for i in range(n)) for k in range(m))
    out = _sandwich(jac, cov)
    return ImplicitPropagation(
        True,
        tuple(y),
        out,
        tuple(math.sqrt(max(out[k][k], 0.0)) for k in range(m)),
        _correlation(out),
        jac,
        iterations,
        residual_norm,
        condition,
    )


@_equation("EQ-MEAS-GUM-013")
@_source(
    "REF-JCGM-GUM-5-2026",
    where="Section 2.4.1.3",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (www.bipm.org).",
)
@_scientific_method(
    "uncertis.welch_satterthwaite_correlated",
    operation="measurement.uncertainty.combined_standard_uncertainty",
)
def welch_satterthwaite_correlated(
    contributions: Sequence[float],
    correlation: Sequence[Sequence[float]],
    dofs: Sequence[float],
    *,
    probability: float = 0.95,
) -> WelchSatterthwaite:
    """Combine correlated signed contributions and their degrees of freedom.

    With signed contributions ``s_i = c_i u(x_i)`` and the input correlation
    ``R`` the variance is ``u^2 = sum_ij R_ij s_i s_j`` and the effective
    degrees of freedom are ``u^4 / sum_i (1/nu_i) sum_j R_ij^2 s_i^2 s_j^2``,
    the generalization GUM-5 gives for correlated inputs. For ``R = I`` it is
    :func:`welch_satterthwaite`. The formula is an approximation; it is not a
    validated coverage statement for strongly correlated inputs.

    Args:
        contributions: Signed contributions ``c_i u(x_i)``.
        correlation: Correlation matrix of the inputs (unit diagonal).
        dofs: Degrees of freedom ``nu_i > 0``; ``math.inf`` for exactly
            known inputs.
        probability: Coverage probability.

    Returns:
        ``u_c``, ``nu_eff``, ``k`` and ``U``.

    Raises:
        ValueError: If the shapes disagree, the correlation is not symmetric
            with a unit diagonal, a degree of freedom is not positive, or the
            combined variance is not positive.

    References:
        [EQ-MEAS-GUM-013], [REF-JCGM-GUM-5-2026, Section 2.4.1.3].

    """
    s = [require_finite_real(v, name="contribution") for v in contributions]
    n = len(s)
    r = _square(correlation, n, "correlation")
    if n == 0 or len(dofs) != n:
        raise ValueError("one degree of freedom per contribution is required")
    for i in range(n):
        if abs(r[i][i] - 1.0) > 1e-12:
            raise ValueError("correlation must have a unit diagonal")
        for j in range(i):
            if abs(r[i][j] - r[j][i]) > 1e-12:
                raise ValueError("correlation must be symmetric")
    nu = [float(v) for v in dofs]
    if any(not v > 0.0 for v in nu):
        raise ValueError("degrees of freedom must be positive")
    p = require_probability(probability, name="probability")
    variance = math.fsum(r[i][j] * s[i] * s[j] for i in range(n) for j in range(n))
    if not variance > 0.0:
        raise ValueError("the combined variance must be positive")
    denominator = math.fsum(
        r[i][j] ** 2 * s[i] ** 2 * s[j] ** 2 / nu[i]
        for i in range(n)
        for j in range(n)
        if math.isfinite(nu[i])
    )
    nu_eff = math.inf if denominator == 0.0 else variance**2 / denominator
    q = 0.5 + p / 2.0
    k = (
        _NORMAL.inv_cdf(q)
        if math.isinf(nu_eff)
        else float(StudentT(nu_eff).quantile(q))
    )
    uc = math.sqrt(variance)
    return WelchSatterthwaite(uc, nu_eff, p, k, k * uc)


@dataclass(frozen=True)
class VectorTypeAEvaluation:
    """Type A evaluation of ``n`` joint indications of ``N`` quantities.

    Args:
        n: Number of joint indications.
        dimension: Number ``N`` of quantities.
        mean: Component-wise mean.
        scatter: Sum of squares and products about the mean, ``M``.
        covariance_of_mean: ``M / (n (n - 1))``, the GUM covariance of the
            means.
        dof: ``n - N``, the degrees of freedom of the multivariate t
            state-of-knowledge distribution of JCGM 102.
        t_scale_matrix: ``M / (n (n - N))``, the scale matrix of that t.
        t_covariance: ``M / (n (n - N - 2))``, the covariance of that t;
            ``None`` unless ``n - N > 2``, where it does not exist. It is
            ``(n - 1) / (n - N - 2)`` times ``covariance_of_mean``.

    References:
        [EQ-MEAS-GUM-014], [REF-JCGM-102-2011].

    """

    n: int
    dimension: int
    mean: tuple[float, ...]
    scatter: Matrix
    covariance_of_mean: Matrix
    dof: int
    t_scale_matrix: Matrix
    t_covariance: Matrix | None


@_equation("EQ-MEAS-GUM-014")
@_source(
    "REF-JCGM-100-2008",
    where="Annex H.2.2-H.2.3 and Section 5.2.3",
    review="locator_checked",
    relation="background",
    note=(
        "Uses correlated means from simultaneous measurements; general vector "
        "covariance treatment is an extension."
    ),
)
@_source(
    "REF-JCGM-102-2011",
    where="Sections 5.3.1-5.3.2 and 9.4.2.2-9.4.2.5",
    review="equation_read",
    relation="background",
    note=(
        "The source obtains vector means, their covariance and t-law treatment "
        "from simultaneous observations."
    ),
)
@_scientific_method(
    "uncertis.type_a_vector_evaluation",
    operation="measurement.uncertainty.repeated_reading_summary",
)
def type_a_vector_evaluation(
    rows: Sequence[Sequence[float]],
) -> VectorTypeAEvaluation:
    """Evaluate the means of jointly observed quantities and their covariance.

    Args:
        rows: ``n`` joint indications, each a vector of ``N`` values, with
            ``n > N``.

    Returns:
        The means, the scatter matrix, the covariance of the means used by
        the GUM, and the multivariate t quantities of JCGM 102.

    Raises:
        ValueError: If the rows are ragged, contain non-finite values, or
            ``n <= N``.

    References:
        [EQ-MEAS-GUM-014], [REF-JCGM-102-2011], [REF-JCGM-100-2008,
        Section H.2].

    """
    data = [[require_finite_real(v, name="indication") for v in row] for row in rows]
    n = len(data)
    if n < 2:
        raise ValueError("at least two joint indications are required")
    big_n = len(data[0])
    if big_n < 1 or any(len(row) != big_n for row in data):
        raise ValueError("every indication needs the same number of quantities")
    if n <= big_n:
        raise ValueError("more joint indications than quantities are required")
    mean = [math.fsum(row[j] for row in data) / n for j in range(big_n)]
    scatter = tuple(
        tuple(
            math.fsum((row[a] - mean[a]) * (row[b] - mean[b]) for row in data)
            for b in range(big_n)
        )
        for a in range(big_n)
    )
    nu = n - big_n
    scale = tuple(tuple(v / (n * nu) for v in row) for row in scatter)
    t_cov = (
        tuple(tuple(v / (n * (nu - 2)) for v in row) for row in scatter)
        if nu > 2
        else None
    )
    cov_mean = tuple(tuple(v / (n * (n - 1)) for v in row) for row in scatter)
    return VectorTypeAEvaluation(
        n, big_n, tuple(mean), scatter, cov_mean, nu, scale, t_cov
    )


@dataclass(frozen=True)
class MatrixDefiniteness:
    """Definiteness of a symmetric matrix from its own numbers.

    Args:
        smallest_eigenvalue: Smallest eigenvalue.
        largest_eigenvalue: Largest eigenvalue.
        tolerance: Absolute threshold ``relative_tolerance * |lambda_max|``.
        state: ``"positive definite"``, ``"singular"`` (the smallest
            eigenvalue is within ``tolerance`` of zero, a valid positive
            semidefinite case) or ``"indefinite"``.

    References:
        [EQ-MEAS-GUM-018].

    """

    smallest_eigenvalue: float
    largest_eigenvalue: float
    tolerance: float
    state: str


@_equation("EQ-MEAS-GUM-018")
@_source(
    "REF-JCGM-102-2011",
    where="Section 3.20",
    review="locator_checked",
    relation="background",
    note=(
        "The source requires valid covariance matrices; the classification of the "
        "stored matrix used here was not located. Locator read in the archived "
        "open-access copy (www.bipm.org)."
    ),
)
@_scientific_method(
    "uncertis.matrix_definiteness", operation="stats.matrix.definiteness_classification"
)
def matrix_definiteness(
    matrix: Sequence[Sequence[float]], *, relative_tolerance: float = 1e-10
) -> MatrixDefiniteness:
    """Classify a covariance or correlation matrix as held, not as printed.

    Args:
        matrix: Symmetric square matrix.
        relative_tolerance: Eigenvalues within
            ``relative_tolerance * |lambda_max|`` of zero count as
            zero.

    Returns:
        The extreme eigenvalues and the state.

    Raises:
        ValueError: If the matrix is not square and symmetric.

    References:
        [EQ-MEAS-GUM-018], [REF-JCGM-102-2011, Section 3.20].

    """
    n = len(matrix)
    m = _square(matrix, n, "matrix")
    scale = max(1.0, max(abs(v) for row in m for v in row)) if n else 1.0
    for i in range(n):
        for j in range(i):
            if abs(m[i][j] - m[j][i]) > 1e-12 * scale:
                raise ValueError("matrix must be symmetric")
    values, _ = symmetric_eigen(tuple(tuple(row) for row in m))
    low, high = float(values[0]), float(values[-1])
    tol = relative_tolerance * abs(high)
    state = (
        "indefinite"
        if low < -tol
        else "singular"
        if low <= tol
        else "positive definite"
    )
    return MatrixDefiniteness(low, high, tol, state)


@dataclass(frozen=True)
class LinearizationRow:
    """One row of a linearization table.

    Args:
        multiple: Offset of the input in standard uncertainties.
        value: The input value ``x + multiple u(x)``.
        exact: The model at that value.
        linear: The first-order Taylor model at that value.
        difference: ``linear - exact``.

    References:
        [EQ-MEAS-GUM-016].

    """

    multiple: float
    value: float
    exact: float
    linear: float
    difference: float


@dataclass(frozen=True)
class LinearizationTable:
    """Comparison of a model with its linearization for one input.

    Args:
        rows: One row per multiple.
        sensitivity: ``dy / dx_index`` at the estimate.
        standard_uncertainty: First-order ``u(y)`` of all inputs.
        largest_difference: Largest ``|difference|``.
        largest_multiple: Multiple at which it occurs.
        ratio: ``largest_difference / standard_uncertainty``.
        accepted: Whether ``largest_difference <= tolerance``; ``None`` when
            no tolerance was given, since the table is a report and not a
            silent pass.

    References:
        [EQ-MEAS-GUM-016], [REF-JCGM-GUM-5-2026].

    """

    rows: tuple[LinearizationRow, ...]
    sensitivity: float
    standard_uncertainty: float
    largest_difference: float
    largest_multiple: float
    ratio: float
    accepted: bool | None


@_equation("EQ-MEAS-GUM-016")
@_source(
    "REF-JCGM-GUM-5-2026",
    where="Section 14.3.3, Table 14.1",
    review="locator_checked",
    relation="background",
    note=(
        "Locator read in the archived open-access copy (www.bipm.org). Earlier "
        "locator: Example 14."
    ),
)
@_scientific_method(
    "uncertis.linearization_table",
    operation="uq.sensitivity.linear_approximation_check",
)
def linearization_table(
    model: Callable[[Sequence[Any]], Any],
    x: Sequence[float],
    standard_uncertainties: Sequence[float],
    index: int,
    *,
    multiples: Sequence[float] = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0),
    tolerance: float | None = None,
) -> LinearizationTable:
    """Compare a scalar model with its linearization along one input.

    The input ``index`` is moved to ``x + k u`` for each multiple ``k`` while
    the others stay at their estimates; the exact model and the first-order
    Taylor model are tabulated (GUM-5 Example 14, Table 14.1).

    Args:
        model: Scalar model written with arithmetic operators and
            :class:`uncertis.numerics.admath` functions.
        x: Input estimates.
        standard_uncertainties: Standard uncertainties of all inputs.
        index: Input to vary.
        multiples: Offsets in standard uncertainties.
        tolerance: Largest acceptable ``|difference|`` in the unit of the
            output; ``None`` leaves the verdict open.

    Returns:
        The table, the sensitivity, the first-order ``u(y)`` and the largest
        difference.

    Raises:
        ValueError: If the shapes disagree, the index is out of range or the
            model is not scalar.

    References:
        [EQ-MEAS-GUM-016], [REF-JCGM-GUM-5-2026].

    """
    point = [require_finite_real(v, name="x") for v in x]
    u = [
        require_finite_real(v, name="standard uncertainty")
        for v in standard_uncertainties
    ]
    n = len(point)
    if len(u) != n or not 0 <= index < n:
        raise ValueError("shapes disagree or index is out of range")
    jac = jacobian(lambda z: _as_vector(model(z)), point)
    if len(jac) != 1:
        raise ValueError("the linearization table needs a scalar model")
    base = float(_as_vector(model(point))[0])
    c = jac[0][index]
    u_y = math.sqrt(math.fsum((jac[0][i] * u[i]) ** 2 for i in range(n)))
    rows = []
    for k in multiples:
        moved = list(point)
        moved[index] = point[index] + k * u[index]
        exact = float(_as_vector(model(moved))[0])
        linear = base + c * (moved[index] - point[index])
        rows.append(LinearizationRow(k, moved[index], exact, linear, linear - exact))
    worst = max(rows, key=lambda row: abs(row.difference))
    largest = abs(worst.difference)
    ratio = largest / u_y if u_y > 0.0 else math.inf
    accepted = None if tolerance is None else largest <= tolerance
    return LinearizationTable(
        tuple(rows), c, u_y, largest, worst.multiple, ratio, accepted
    )


@_source("REF-JCGM-GUM-5-2026", where=None, relation="background")
@_scientific_method(
    "uncertis.flag_repeated_inputs", operation="uq.inputs.repeated_input_groups"
)
def flag_repeated_inputs(
    values: Sequence[float],
    standard_uncertainties: Sequence[float],
    *,
    relative_tolerance: float = 1e-12,
) -> tuple[tuple[int, ...], ...]:
    """Flag inputs with the same value and the same standard uncertainty.

    Repeated entries of this kind are a signal that they are one quantity
    entered twice (GUM-5 Example 5): the caller should decide, not have them
    treated as independent silently.

    Args:
        values: Input estimates.
        standard_uncertainties: Their standard uncertainties.
        relative_tolerance: Relative difference below which two values or
            two uncertainties count as equal.

    Returns:
        Groups of at least two indices, in order of first appearance.

    Raises:
        ValueError: If the lengths differ.

    References:
        [REF-JCGM-GUM-5-2026]. No mathematical equation is evaluated beyond
        an equality test.

    """
    known_number(relative_tolerance, "relative_tolerance")
    v = [require_finite_real(a, name="value") for a in values]
    s = [
        require_finite_real(a, name="standard uncertainty")
        for a in standard_uncertainties
    ]
    if len(v) != len(s):
        raise ValueError("one standard uncertainty per value is required")

    def same(a: float, b: float) -> bool:
        """Return whether two numbers agree to the relative tolerance.

        References:
            [REF-JCGM-GUM-5-2026]. No mathematical equation is evaluated.

        """
        return abs(a - b) <= relative_tolerance * max(abs(a), abs(b))

    groups: list[list[int]] = []
    for i in range(len(v)):
        for group in groups:
            j = group[0]
            if same(v[i], v[j]) and same(s[i], s[j]):
                group.append(i)
                break
        else:
            groups.append([i])
    return tuple(tuple(g) for g in groups if len(g) > 1)


@_equation("EQ-MEAS-GUM-017")
@_source(
    "REF-JCGM-102-2011",
    where="Section 9.3.1.1",
    review="locator_checked",
    relation="background",
    note=(
        "The displayed coordinate example runs Cartesian to polar. A corresponding "
        "polar-to-Cartesian propagation location was not established. Locator read in "
        "the archived open-access copy (www.bipm.org)."
    ),
)
def polar_to_rectangular(modulus: Any, argument: Any) -> tuple[Any, Any]:
    """Return the real and imaginary parts of ``modulus * exp(i argument)``.

    Args:
        modulus: Modulus (a number or an automatic-differentiation value).
        argument: Argument in radians.

    Returns:
        ``(modulus cos(argument), modulus sin(argument))``.

    References:
        [EQ-MEAS-GUM-017], [REF-JCGM-102-2011, Section 9.3.1.1].

    """
    return modulus * admath.cos(argument), modulus * admath.sin(argument)


@_equation("EQ-MEAS-GUM-017")
@_source(
    "REF-JCGM-102-2011",
    where=None,
    review="pending",
    relation="background",
    note=(
        "Section 9.3 treats conversion from Cartesian to polar coordinates; a "
        "matching complex-product propagation was not located."
    ),
)
def complex_product(a: tuple[Any, Any], b: tuple[Any, Any]) -> tuple[Any, Any]:
    """Return the product of two complex numbers given as real pairs.

    Args:
        a: ``(Re, Im)`` of the first factor.
        b: ``(Re, Im)`` of the second factor.

    Returns:
        ``(a0 b0 - a1 b1, a0 b1 + a1 b0)``.

    References:
        [EQ-MEAS-GUM-017], [REF-JCGM-102-2011].

    """
    return a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]


@_equation("EQ-MEAS-GUM-017")
@_source(
    "REF-JCGM-102-2011",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The source gives examples with complex quantities, but a matching "
        "complex-quotient propagation was not located."
    ),
)
def complex_quotient(a: tuple[Any, Any], b: tuple[Any, Any]) -> tuple[Any, Any]:
    """Return the quotient of two complex numbers given as real pairs.

    Args:
        a: ``(Re, Im)`` of the numerator.
        b: ``(Re, Im)`` of the denominator.

    Returns:
        ``a / b`` as ``(Re, Im)``.

    References:
        [EQ-MEAS-GUM-017], [REF-JCGM-102-2011].

    """
    d = b[0] * b[0] + b[1] * b[1]
    return (a[0] * b[0] + a[1] * b[1]) / d, (a[1] * b[0] - a[0] * b[1]) / d
