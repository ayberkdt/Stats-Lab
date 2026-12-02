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

References:
    [REF-JCGM-100-2008], [REF-JCGM-101-2008], [REF-KRAGTEN-1994].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

from probstat.distributions import ChiSquare, StudentT
from probstat.foundations import require_finite_real, require_probability
from probstat.linalg import householder_qr
from probstat.numerics import hessian, jacobian

__all__ = [
    "GaussianQuadraticMoments",
    "GumPropagation",
    "ImplicitPropagation",
    "TypeAEvaluation",
    "WelchSatterthwaite",
    "chi_square_radius",
    "gaussian_quadratic_moments",
    "implicit_propagation",
    "joint_box_coverage",
    "joint_box_halfwidth",
    "propagate_gum",
    "type_a_evaluation",
    "type_b_standard_uncertainty",
    "welch_satterthwaite",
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
        ValueError: If the lengths differ or a value is outside its domain.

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
    uc = math.sqrt(math.fsum(v * v for v in u))
    denominator = math.fsum(
        ui**4 / ni for ui, ni in zip(u, nu, strict=True) if math.isfinite(ni)
    )
    nu_eff = math.inf if denominator == 0.0 else uc**4 / denominator
    q = 0.5 + p / 2.0
    k = (
        _NORMAL.inv_cdf(q)
        if math.isinf(nu_eff)
        else float(StudentT(nu_eff).quantile(q))
    )
    return WelchSatterthwaite(uc, nu_eff, p, k, k * uc)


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
    def sd(self) -> float:
        """Return the standard deviation.

        Returns:
            ``sqrt(variance)``.

        References:
            [EQ-MEAS-GUM-006].

        """
        return math.sqrt(self.variance)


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
            operators and :class:`probstat.numerics.admath` functions.
        x: Input estimates.
        covariance: Input covariance, positive semidefinite (a singular
            covariance, such as an exact common reference, is accepted).
        derivatives: ``"autodiff"`` (exact), ``"symmetric"`` (central steps
            of one standard uncertainty) or ``"kragten"`` (one-sided steps of
            one standard uncertainty, with an ``O(u)`` bias).
        order: 1, or 2 for the GUM second-order terms (scalar output,
            uncorrelated inputs, ``derivatives="autodiff"``).

    Returns:
        Estimate, covariance, sensitivities and contributions.

    Raises:
        ValueError: If an option is unknown, the shapes disagree, or the
            second-order conditions are not met.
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
        converged: Whether Newton's method met the residual tolerance.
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

    Args:
        residual: ``F(y, x)`` returning one value per unknown, written with
            arithmetic operators and :class:`probstat.numerics.admath`.
        y0: Starting point on the wanted branch.
        x: Input estimates.
        covariance: Input covariance.
        tolerance: Convergence threshold on ``max |F|``, scaled by
            ``1 + max |y|``.
        max_iterations: Newton iteration budget.

    Returns:
        The solution, its covariance and diagnostics; an unresolved result
        (``converged=False``) instead of an exception when Newton fails.

    Raises:
        ValueError: If the shapes disagree.

    References:
        [EQ-MEAS-GUM-005].

    """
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

    iterations = 0
    current = list(residual(y, xs))
    if len(current) != m:
        raise ValueError("the residual must return one value per unknown")
    converged = norm(current) <= tol * (1.0 + max(abs(v) for v in y))
    while not converged and iterations < max_iterations:
        qr = householder_qr(fy(y))
        if not qr.full_rank:
            break
        step = qr.solve(tuple(-float(v) for v in current))
        y = [y[i] + step[i] for i in range(m)]
        iterations += 1
        current = list(residual(y, xs))
        if not all(math.isfinite(float(v)) for v in current):
            break
        converged = norm(current) <= tol * (1.0 + max(abs(v) for v in y))
    jy = fy(y)
    qr = householder_qr(jy)
    diag = [abs(qr.r[i][i]) for i in range(m)]
    condition = max(diag) / min(diag) if min(diag) > 0.0 else math.inf
    residual_norm = norm(current)
    if not converged or not qr.full_rank:
        return ImplicitPropagation(
            False,
            tuple(y),
            None,
            None,
            None,
            None,
            iterations,
            residual_norm,
            condition,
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
