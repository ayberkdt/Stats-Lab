"""Errors-in-variables calibration, multichannel calibration and a chain adapter.

Three pieces share one engine, a Levenberg-Marquardt fit of an augmented
parameter set (the calibration coefficients and the latent reference values)
followed by Gauss-Newton polishing and a covariance from the reduced normal
equations:

- :func:`orthogonal_distance_regression` fits a general, possibly nonlinear
  model ``y = f(x, beta)`` with errors in both coordinates, given per-point
  standard deviations and correlation or a 2 by 2 covariance per point
  [EQ-MEAS-CAL-019], [EQ-MEAS-CAL-020]. For a straight line it is the York
  solution of :func:`~uncertis.measurement.calibration.calibration.york_line`.
- :func:`multichannel_line_fit` calibrates several instruments against the
  same reference standards in one joint fit; the reference uncertainty (a
  common, possibly dense, covariance) enters every channel and correlates the
  channels' coefficients [EQ-MEAS-CAL-021]. The inverse prediction of one
  channel and the joint covariance of the inverse predictions of several
  channels follow [EQ-MEAS-CAL-022].
- :func:`calibrate_chain_response` calibrates the response stage of a
  :class:`~uncertis.measurement.signal.instrument_chain.MeasurementChain` from
  reference data and returns a new chain whose response uses the fitted
  coefficients, with their covariance recorded on the stage
  [EQ-MEAS-CAL-023].

The exact simultaneous discrimination interval of Lieberman, Miller and
Hamilton is not implemented: the roadmap states its property but not its
formula. The conservative construction of
:func:`~uncertis.measurement.calibration.calibration_nonlinear.calibration_inverse_interval`
remains the multiple-use interval of the library.

The module is standard library only and sits in layer 5.

References:
    [EQ-MEAS-CAL-019], [EQ-MEAS-CAL-020], [EQ-MEAS-CAL-021],
    [EQ-MEAS-CAL-022], [EQ-MEAS-CAL-023],
    [REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004], [REF-FULLER-1987],
    [REF-CARROLL-ET-AL-2006], [REF-JCGM-100-2008].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, require_finite_real
from uncertis.core._checks import finite_entries
from uncertis.measurement.calibration.calibration import (
    InversePrediction,
    inverse_prediction,
)
from uncertis.measurement.signal.instrument_chain import (
    ChainStage,
    MeasurementChain,
    ResponseStage,
)
from uncertis.measurement.signal.instruments import AffineResponse, PolynomialResponse
from uncertis.numerics.linalg import (
    cholesky_semidefinite,
    dot,
    inverse_spd,
    matmul,
    matvec,
    norm,
    solve_spd,
    transpose,
)
from uncertis.numerics.optimize import least_squares

Matrix = tuple[tuple[float, ...], ...]

_FD_STEP = 6.0e-6


@_source("REF-JCGM-100-2008", where=None, relation="background")
def _finite_vector(values: Sequence[float], name: str) -> tuple[float, ...]:
    """Return finite floats from a sequence.

    Args:
        values: Numbers.
        name: Argument name for messages.

    Returns:
        The values as a tuple.

    Raises:
        ValueError: If a value is not finite.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """
    return tuple(require_finite_real(v, name=name) for v in values)


@_source("REF-JCGM-100-2008", where=None, relation="background")
def _nested(rows: Matrix) -> tuple[tuple[float, ...], ...]:
    """Return a matrix with plain float entries.

    Args:
        rows: A matrix.

    Returns:
        The same matrix as tuples of floats.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """
    return tuple(tuple(float(v) for v in row) for row in rows)


@_equation("EQ-MEAS-CAL-020")
def _reduced_covariance(jacobian: Matrix, n_beta: int) -> Matrix:
    """Return the covariance of the leading parameters by Schur reduction.

    With ``H = J' J`` partitioned into the coefficient block ``H_bb``, the
    coupling ``H_bl`` and the latent block ``H_ll``, the reduced normal
    equations are ``M = H_bb - H_bl H_ll^-1 H_lb`` and the covariance is
    ``M^-1`` [EQ-MEAS-CAL-020].

    Args:
        jacobian: Jacobian of the whitened residuals with respect to
            ``(beta, latent)``.
        n_beta: Number of leading coefficient columns.

    Returns:
        The ``n_beta`` by ``n_beta`` covariance (known-variance convention).

    Raises:
        ValueError: If the coefficients are not identifiable.

    References:
        [EQ-MEAS-CAL-020].

    """
    gram = matmul(transpose(jacobian), jacobian)
    n_all = len(gram)
    hbb = tuple(tuple(gram[i][:n_beta]) for i in range(n_beta))
    if n_all == n_beta:
        reduced = hbb
    else:
        hbl = tuple(tuple(gram[i][n_beta:]) for i in range(n_beta))
        hll = tuple(tuple(gram[i][n_beta:]) for i in range(n_beta, n_all))
        try:
            hll_inv = inverse_spd(hll)
        except ValueError as exc:
            raise ValueError(
                "the latent reference values are not identifiable"
            ) from exc
        coupling = matmul(matmul(hbl, hll_inv), transpose(hbl))
        reduced = tuple(
            tuple(hbb[i][j] - coupling[i][j] for j in range(n_beta))
            for i in range(n_beta)
        )
        reduced = tuple(
            tuple(0.5 * (reduced[i][j] + reduced[j][i]) for j in range(n_beta))
            for i in range(n_beta)
        )
    try:
        return _nested(inverse_spd(reduced))
    except ValueError as exc:
        raise ValueError(
            "the calibration coefficients are not identifiable from these data"
        ) from exc


@dataclass(frozen=True)
class _Solution:
    """Raw output of the augmented solver.

    Attributes:
        theta: Final augmented parameter vector.
        jacobian: Jacobian of the whitened residuals at ``theta``.
        objective: Sum of squared whitened residuals ``S``.
        iterations: Levenberg-Marquardt plus polishing iterations.
        converged: Whether the stopping rule was met.
        status: Termination description.

    References:
        [EQ-MEAS-CAL-019]. No mathematical equation is evaluated.

    """

    theta: tuple[float, ...]
    jacobian: Matrix
    objective: float
    iterations: int
    converged: bool
    status: str


@_equation("EQ-MEAS-CAL-019")
@_source("REF-MORE-1978", where=None, relation="background")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 10.3, Eqs. (10.23) and (10.31)",
    review="locator_checked",
    relation="background",
)
def _solve_augmented(
    residual: Callable[[tuple[float, ...]], tuple[float, ...]],
    jacobian: Callable[[tuple[float, ...]], Matrix],
    theta0: Sequence[float],
    tolerance: float,
    max_iterations: int,
) -> _Solution:
    """Minimize ``||r||^2`` by Levenberg-Marquardt, then polish with Gauss-Newton.

    The library Levenberg-Marquardt stops on a relative cost reduction, which
    leaves parameters accurate to about the square root of the tolerance. Up
    to twenty undamped Gauss-Newton steps, accepted only when the cost does
    not increase, bring them to rounding level.

    Args:
        residual: Whitened residual vector.
        jacobian: Its Jacobian.
        theta0: Starting parameters.
        tolerance: Tolerance of the Levenberg-Marquardt stage and relative
            step tolerance of the polishing stage.
        max_iterations: Iteration limit of the first stage.

    Returns:
        The solution.

    References:
        [EQ-MEAS-CAL-019], [REF-MORE-1978], [REF-NOCEDAL-WRIGHT-2006].

    """
    lm = least_squares(
        lambda t: residual(tuple(t)),
        tuple(theta0),
        jacobian=lambda t: jacobian(tuple(t)),
        tolerance=tolerance,
        max_iterations=max_iterations,
    )
    theta = tuple(lm.x)
    r = residual(theta)
    cost = dot(r, r)
    iterations = lm.iterations
    for _ in range(20):
        j = jacobian(theta)
        gradient = matvec(transpose(j), r)
        try:
            step = solve_spd(matmul(transpose(j), j), tuple(-g for g in gradient))
        except ValueError:
            break
        candidate = tuple(t + s for t, s in zip(theta, step, strict=True))
        r_new = residual(candidate)
        cost_new = dot(r_new, r_new)
        if cost_new > cost * (1.0 + 1e-14):
            break
        iterations += 1
        small = norm(step) <= tolerance * 1e-3 * (norm(theta) + 1.0)
        theta, r, cost = candidate, r_new, cost_new
        if small:
            break
    return _Solution(
        theta,
        jacobian(theta),
        cost,
        iterations,
        lm.converged,
        lm.message,
    )


# ---------------------------------------------------------------------------
# Orthogonal distance regression
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RegressionModel:
    """A response ``y = f(x, beta)`` with optional exact derivatives.

    Attributes:
        value: ``f(x, beta)``.
        d_dx: ``df/dx`` or ``None`` for central differences.
        d_dbeta: ``df/dbeta`` as a sequence or ``None`` for central
            differences.

    References:
        [EQ-MEAS-CAL-019]. No mathematical equation is evaluated.

    """

    value: Callable[[float, Sequence[float]], float]
    d_dx: Callable[[float, Sequence[float]], float] | None = None
    d_dbeta: Callable[[float, Sequence[float]], Sequence[float]] | None = None

    @_equation("EQ-MEAS-CAL-019")
    def slope_x(self, x: float, beta: Sequence[float]) -> float:
        """Return ``df/dx`` (exact when supplied, else central difference).

        Args:
            x: Reference value.
            beta: Coefficients.

        Returns:
            The derivative.

        References:
            [EQ-MEAS-CAL-019].

        """
        if self.d_dx is not None:
            return float(self.d_dx(x, beta))
        h = _FD_STEP * max(1.0, abs(x))
        return (self.value(x + h, beta) - self.value(x - h, beta)) / (2.0 * h)

    @_equation("EQ-MEAS-CAL-019")
    def gradient_beta(self, x: float, beta: Sequence[float]) -> tuple[float, ...]:
        """Return ``df/dbeta`` (exact when supplied, else central difference).

        Args:
            x: Reference value.
            beta: Coefficients.

        Returns:
            The gradient with respect to the coefficients.

        References:
            [EQ-MEAS-CAL-019].

        """
        if self.d_dbeta is not None:
            return tuple(float(v) for v in self.d_dbeta(x, beta))
        out = []
        for k in range(len(beta)):
            h = _FD_STEP * max(1.0, abs(beta[k]))
            up = list(beta)
            dn = list(beta)
            up[k] += h
            dn[k] -= h
            out.append((self.value(x, up) - self.value(x, dn)) / (2.0 * h))
        return tuple(out)


@_equation("EQ-MEAS-CAL-019")
@_equation("EQ-MEAS-INST-003")
@_scientific_method(
    "uncertis.polynomial_model",
    operation="measurement.calibration.polynomial_regression_model",
)
def polynomial_model(degree: int) -> RegressionModel:
    """Return ``f(x, beta) = sum_j beta_j x^j`` with exact derivatives.

    Args:
        degree: Polynomial degree, at least 1; ``degree = 1`` is the straight
            line ``beta_0 + beta_1 x``.

    Returns:
        The model with ``degree + 1`` coefficients in ascending powers.

    Raises:
        ValueError: If the degree is below 1.

    References:
        [EQ-MEAS-CAL-019], [EQ-MEAS-INST-003].

    """
    if isinstance(degree, bool) or not isinstance(degree, int) or degree < 1:
        raise ValueError("degree must be an integer of at least 1")

    def value(x: float, beta: Sequence[float]) -> float:
        """Return the polynomial by Horner's rule.

        Args:
            x: Reference value.
            beta: Coefficients in ascending powers.

        Returns:
            The value.

        References:
            [EQ-MEAS-INST-003].

        """
        acc = 0.0
        for c in reversed(tuple(beta)):
            acc = acc * x + c
        return acc

    def d_dx(x: float, beta: Sequence[float]) -> float:
        """Return the derivative with respect to ``x``.

        Args:
            x: Reference value.
            beta: Coefficients in ascending powers.

        Returns:
            ``sum_j j beta_j x^(j-1)``.

        References:
            [EQ-MEAS-INST-003].

        """
        acc = 0.0
        for j in range(len(beta) - 1, 0, -1):
            acc = acc * x + j * beta[j]
        return acc

    def d_dbeta(x: float, beta: Sequence[float]) -> tuple[float, ...]:
        """Return ``(1, x, x^2, ...)``.

        Args:
            x: Reference value.
            beta: Coefficients (only their number is used).

        Returns:
            The powers of ``x``.

        References:
            [EQ-MEAS-INST-003].

        """
        return tuple(x**j for j in range(len(beta)))

    return RegressionModel(value, d_dx, d_dbeta)


@dataclass(frozen=True)
class OrthogonalDistanceFit:
    """Result of an orthogonal distance regression.

    Attributes:
        beta: Fitted coefficients.
        covariance: Covariance of ``beta`` with the stated uncertainties
            taken as known (the York convention), from the reduced normal
            equations.
        scaled_covariance: ``covariance * S / (n - p)``, the convention
            printed by Cantrell (2008), or ``None`` when ``n - p <= 0``.
        latent_x: Fitted reference values ``xi_i`` (equal to the observed
            value for a point with an exact reference).
        objective: Minimised ``S``, the sum of squared Mahalanobis
            distances.
        dof: ``n - p``.
        iterations: Iterations used.
        converged: Whether the stopping rule was met.
        status: Termination description.
        n: Number of points.
        model: The model that was fitted.

    References:
        [EQ-MEAS-CAL-019], [EQ-MEAS-CAL-020],
        [REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004], [REF-CANTRELL-2008].

    """

    beta: tuple[float, ...]
    covariance: Matrix
    scaled_covariance: Matrix | None
    latent_x: tuple[float, ...]
    objective: float
    dof: int
    iterations: int
    converged: bool
    status: str
    n: int
    model: RegressionModel

    @property
    @_equation("EQ-MEAS-CAL-020")
    def u_beta(self) -> tuple[float, ...]:
        """Return the standard uncertainties of the coefficients.

        Returns:
            Square roots of the diagonal of ``covariance``.

        References:
            [EQ-MEAS-CAL-020]. No other equation is evaluated.

        """
        return tuple(math.sqrt(self.covariance[i][i]) for i in range(len(self.beta)))

    @property
    @_equation("EQ-MEAS-CAL-020")
    def reduced_chi_square(self) -> float:
        """Return ``S / (n - p)``.

        Returns:
            The reduced chi-square.

        Raises:
            ValueError: If there is no residual degree of freedom.

        References:
            [EQ-MEAS-CAL-020].

        """
        if self.dof <= 0:
            raise ValueError("no residual degrees of freedom")
        return self.objective / self.dof

    @_equation("EQ-MEAS-CAL-019")
    def predict(self, x: float) -> float:
        """Return the fitted response at a reference value.

        Args:
            x: Finite reference value.

        Returns:
            ``f(x, beta)``.

        References:
            [EQ-MEAS-CAL-019].

        """
        return float(self.model.value(require_finite_real(x, name="x"), self.beta))


@_equation("EQ-MEAS-CAL-019")
def _point_covariances(
    n: int,
    u_x: Sequence[float] | None,
    u_y: Sequence[float] | None,
    correlation: Sequence[float] | float,
    covariance: Sequence[Sequence[Sequence[float]]] | None,
) -> list[tuple[float, float, float]]:
    """Return ``(var_x, cov_xy, var_y)`` for every point.

    Args:
        n: Number of points.
        u_x: Standard uncertainties of the references, or ``None``.
        u_y: Standard uncertainties of the indications, or ``None``.
        correlation: Per-point correlation (one number or a sequence).
        covariance: Alternative: one 2 by 2 covariance per point.

    Returns:
        The covariance entries.

    Raises:
        ValueError: If the specification is incomplete, ambiguous or not
            positive semidefinite with a positive indication variance.

    References:
        [EQ-MEAS-CAL-019].

    """
    out: list[tuple[float, float, float]] = []
    if covariance is not None:
        if u_x is not None or u_y is not None:
            raise ValueError("give either covariance or u_x and u_y, not both")
        if len(covariance) != n:
            raise ValueError("one 2 by 2 covariance per point is required")
        for c in covariance:
            if len(c) != 2 or len(c[0]) != 2 or len(c[1]) != 2:
                raise ValueError("every covariance must be 2 by 2")
            vxx = require_finite_real(c[0][0], name="covariance")
            vyy = require_finite_real(c[1][1], name="covariance")
            vxy = require_finite_real(c[0][1], name="covariance")
            if abs(vxy - require_finite_real(c[1][0], name="covariance")) > 1e-12 * (
                1.0 + abs(vxy)
            ):
                raise ValueError("every covariance must be symmetric")
            out.append((vxx, vxy, vyy))
    else:
        if u_x is None or u_y is None:
            raise ValueError("u_x and u_y (or covariance) are required")
        ux, uy = _finite_vector(u_x, "u_x"), _finite_vector(u_y, "u_y")
        if len(ux) != n or len(uy) != n:
            raise ValueError("one u_x and one u_y per point are required")
        if any(v < 0.0 for v in ux + uy):
            raise ValueError("standard uncertainties must be non-negative")
        if isinstance(correlation, int | float):
            r = (require_finite_real(correlation, name="correlation"),) * n
        else:
            r = _finite_vector(correlation, "correlation")
        if len(r) != n or any(abs(v) > 1.0 for v in r):
            raise ValueError("correlations must be one per point and within [-1, 1]")
        out = [(ux[i] ** 2, r[i] * ux[i] * uy[i], uy[i] ** 2) for i in range(n)]
    for vxx, vxy, vyy in out:
        if vxx < 0.0 or vyy <= 0.0:
            raise ValueError(
                "the indication variance must be positive and the reference "
                "variance non-negative"
            )
        if vxx == 0.0 and vxy != 0.0:
            raise ValueError("a point with an exact reference cannot correlate")
        if vxx > 0.0 and vxy * vxy >= vxx * vyy * (1.0 - 1e-12):
            raise ValueError("a point covariance is singular (correlation of 1)")
    return out


@_equation("EQ-MEAS-CAL-019")
@_equation("EQ-MEAS-CAL-020")
@_source("REF-CANTRELL-2008", where=None, relation="background")
@_source("REF-CARROLL-ET-AL-2006", where=None, relation="background")
@_source("REF-FULLER-1987", where=None, relation="background")
@_source("REF-MORE-1978", where=None, relation="background")
@_source("REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004", where=None, relation="background")
@_scientific_method(
    "uncertis.orthogonal_distance_regression",
    operation="measurement.calibration.errors_in_variables_regression",
)
def orthogonal_distance_regression(
    model: RegressionModel,
    x: Sequence[float],
    y: Sequence[float],
    beta0: Sequence[float],
    *,
    u_x: Sequence[float] | None = None,
    u_y: Sequence[float] | None = None,
    correlation: Sequence[float] | float = 0.0,
    covariance: Sequence[Sequence[Sequence[float]]] | None = None,
    tolerance: float = 1e-12,
    max_iterations: int = 200,
) -> OrthogonalDistanceFit:
    """Fit ``y = f(x, beta)`` with errors in both coordinates.

    With observed pairs ``(x_i, y_i)``, latent reference values ``xi_i`` and
    a covariance ``C_i`` of the two errors, the function minimises the joint
    Mahalanobis distance
    ``S = sum_i d_i' C_i^-1 d_i``, ``d_i = (x_i - xi_i, y_i - f(xi_i, beta))``,
    over ``beta`` and every ``xi_i`` [EQ-MEAS-CAL-019]. A point with an exact
    reference (zero reference variance) keeps ``xi_i = x_i`` and contributes
    a weighted residual only; all points exact gives weighted nonlinear
    least squares. The coefficient covariance comes from the reduced normal
    equations, the Schur complement of the Gauss-Newton matrix over the
    latent values [EQ-MEAS-CAL-020]. For a straight line the result equals
    :func:`~uncertis.measurement.calibration.calibration.york_line`.

    This is the functional errors-in-variables model: the latent values are
    fixed unknowns, not draws from a distribution. Derivatives of the model
    are exact when supplied by ``model`` and central differences (relative
    step ``6e-6``) otherwise.

    Args:
        model: The response and, optionally, its derivatives.
        x: Observed reference values.
        y: Observed indications.
        beta0: Starting coefficients (finite).
        u_x: Non-negative standard uncertainties of ``x``.
        u_y: Positive standard uncertainties of ``y``.
        correlation: Per-point correlation of the two errors, one number or a
            sequence in ``[-1, 1]``.
        covariance: Alternative to ``u_x``, ``u_y`` and ``correlation``: one
            2 by 2 covariance ``[[var_x, cov], [cov, var_y]]`` per point.
        tolerance: Relative cost-reduction tolerance of the iteration.
        max_iterations: Levenberg-Marquardt iteration limit.

    Returns:
        The fit; ``covariance`` takes the stated uncertainties as known and
        ``scaled_covariance`` multiplies it by ``S / (n - p)``.

    Raises:
        ValueError: If the inputs are inconsistent, there are fewer points
            than coefficients, or the coefficients are not identifiable.

    References:
        [EQ-MEAS-CAL-019], [EQ-MEAS-CAL-020],
        [REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004], [REF-FULLER-1987],
        [REF-CARROLL-ET-AL-2006], [REF-CANTRELL-2008], [REF-MORE-1978].

    """
    finite_entries((correlation,), "correlation")
    xs, ys = _finite_vector(x, "x"), _finite_vector(y, "y")
    n = len(xs)
    if len(ys) != n:
        raise ValueError("x and y must have the same length")
    b0 = _finite_vector(beta0, "beta0")
    p = len(b0)
    if p == 0 or n < p:
        raise ValueError("at least as many points as coefficients are required")
    cov = _point_covariances(n, u_x, u_y, correlation, covariance)

    latent = [i for i in range(n) if cov[i][0] > 0.0]
    slot = {i: p + k for k, i in enumerate(latent)}
    # Cholesky entries of C_i = L L': l11, l21, l22.
    chol: list[tuple[float, float, float]] = []
    for vxx, vxy, vyy in cov:
        if vxx > 0.0:
            l11 = math.sqrt(vxx)
            l21 = vxy / l11
            chol.append((l11, l21, math.sqrt(vyy - l21 * l21)))
        else:
            chol.append((0.0, 0.0, math.sqrt(vyy)))

    def residual(theta: tuple[float, ...]) -> tuple[float, ...]:
        """Return the whitened residuals.

        Args:
            theta: ``(beta, xi_latent)``.

        Returns:
            One residual per fixed point, two per latent point.

        References:
            [EQ-MEAS-CAL-019].

        """
        beta = theta[:p]
        out: list[float] = []
        for i in range(n):
            l11, l21, l22 = chol[i]
            if i in slot:
                xi = theta[slot[i]]
                r1 = (xs[i] - xi) / l11
                out.append(r1)
                out.append(((ys[i] - model.value(xi, beta)) - l21 * r1) / l22)
            else:
                out.append((ys[i] - model.value(xs[i], beta)) / l22)
        return tuple(out)

    def jacobian(theta: tuple[float, ...]) -> Matrix:
        """Return the Jacobian of the whitened residuals.

        Args:
            theta: ``(beta, xi_latent)``.

        Returns:
            The matrix with one column per coefficient and per latent value.

        References:
            [EQ-MEAS-CAL-019].

        """
        beta = theta[:p]
        width = p + len(latent)
        rows: list[tuple[float, ...]] = []
        for i in range(n):
            l11, l21, l22 = chol[i]
            if i in slot:
                xi = theta[slot[i]]
                fx = model.slope_x(xi, beta)
                fb = model.gradient_beta(xi, beta)
                r1 = [0.0] * width
                r1[slot[i]] = -1.0 / l11
                r2 = [0.0] * width
                for k in range(p):
                    r2[k] = -fb[k] / l22
                r2[slot[i]] = (-fx + l21 / l11) / l22
                rows.append(tuple(r1))
                rows.append(tuple(r2))
            else:
                fb = model.gradient_beta(xs[i], beta)
                r2 = [0.0] * width
                for k in range(p):
                    r2[k] = -fb[k] / l22
                rows.append(tuple(r2))
        return tuple(rows)

    theta0 = b0 + tuple(xs[i] for i in latent)
    sol = _solve_augmented(residual, jacobian, theta0, tolerance, max_iterations)
    cov_beta = _reduced_covariance(sol.jacobian, p)
    dof = n - p
    scaled = (
        None
        if dof <= 0
        else tuple(tuple(v * sol.objective / dof for v in row) for row in cov_beta)
    )
    xi_all = tuple(sol.theta[slot[i]] if i in slot else xs[i] for i in range(n))
    return OrthogonalDistanceFit(
        beta=tuple(sol.theta[:p]),
        covariance=cov_beta,
        scaled_covariance=scaled,
        latent_x=xi_all,
        objective=sol.objective,
        dof=dof,
        iterations=sol.iterations,
        converged=sol.converged,
        status=sol.status,
        n=n,
        model=model,
    )


# ---------------------------------------------------------------------------
# Multichannel calibration with shared reference standards
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-CAL-001")
def _line_start(xs: Sequence[float], zs: Sequence[float]) -> tuple[float, float]:
    """Return a least-squares slope and intercept as a starting point.

    Args:
        xs: Reference values (at least two distinct).
        zs: Indications.

    Returns:
        ``(slope, intercept)``.

    Raises:
        ValueError: If the reference values are all equal.

    References:
        [EQ-MEAS-CAL-001].

    """
    n = len(xs)
    mx, mz = math.fsum(xs) / n, math.fsum(zs) / n
    sxx = math.fsum((v - mx) ** 2 for v in xs)
    if sxx == 0.0:
        raise ValueError("a channel needs at least two distinct reference values")
    sxz = math.fsum((a - mx) * (b - mz) for a, b in zip(xs, zs, strict=True))
    return sxz / sxx, mz - sxz / sxx * mx


@dataclass(frozen=True)
class MultichannelCalibrationFit:
    """Joint calibration of several channels against shared standards.

    Attributes:
        channels: Channel names.
        slopes: Fitted slope ``a_k`` of each channel.
        intercepts: Fitted intercept ``b_k`` of each channel.
        covariance: Joint ``2K`` by ``2K`` covariance of
            ``(a_1, b_1, a_2, b_2, ...)`` with the stated uncertainties
            taken as known.
        scaled_covariance: ``covariance * S / dof`` or ``None`` when
            ``dof <= 0``.
        latent_reference: Fitted values of the standards.
        objective: Minimised ``S``.
        dof: Number of readings minus ``2K``.
        iterations: Iterations used.
        converged: Whether the stopping rule was met.
        status: Termination description.
        n_standards: Number of reference standards.

    References:
        [EQ-MEAS-CAL-021].

    """

    channels: tuple[str, ...]
    slopes: tuple[float, ...]
    intercepts: tuple[float, ...]
    covariance: Matrix
    scaled_covariance: Matrix | None
    latent_reference: tuple[float, ...]
    objective: float
    dof: int
    iterations: int
    converged: bool
    status: str
    n_standards: int

    @_equation("EQ-MEAS-CAL-021")
    def _index(self, channel: str) -> int:
        """Return the position of a channel.

        Args:
            channel: Channel name.

        Returns:
            Its index.

        Raises:
            KeyError: If the channel is unknown.

        References:
            [EQ-MEAS-CAL-021]. No mathematical equation is evaluated.

        """
        try:
            return self.channels.index(channel)
        except ValueError:
            raise KeyError(f"unknown channel {channel!r}") from None

    @_equation("EQ-MEAS-CAL-021")
    def block(
        self, channel: str, other: str | None = None, *, scaled: bool = False
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return a 2 by 2 block of the joint covariance.

        Args:
            channel: Channel name.
            other: Second channel for a cross-covariance block, or ``None``
                for the channel's own ``(slope, intercept)`` covariance.
            scaled: Use the ``S / dof`` scaled convention.

        Returns:
            Rows of ``cov((a_k, b_k), (a_l, b_l))``.

        Raises:
            ValueError: If the scaled convention is requested without a
                residual degree of freedom.

        References:
            [EQ-MEAS-CAL-021].

        """
        source = self.covariance
        if scaled:
            if self.scaled_covariance is None:
                raise ValueError("no residual degrees of freedom for scaling")
            source = self.scaled_covariance
        i = self._index(channel)
        j = i if other is None else self._index(other)
        return (
            (source[2 * i][2 * j], source[2 * i][2 * j + 1]),
            (source[2 * i + 1][2 * j], source[2 * i + 1][2 * j + 1]),
        )


@_equation("EQ-MEAS-CAL-020")
@_equation("EQ-MEAS-CAL-021")
@_source("REF-CARROLL-ET-AL-2006", where=None, relation="background")
@_source("REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004", where=None, relation="background")
@_scientific_method(
    "uncertis.multichannel_line_fit",
    operation="measurement.calibration.multichannel_calibration",
)
def multichannel_line_fit(
    reference: Sequence[float],
    readings: Sequence[Sequence[float | None]],
    u_readings: Sequence[Sequence[float | None] | float],
    *,
    u_reference: Sequence[float] | None = None,
    reference_covariance: Sequence[Sequence[float]] | None = None,
    channels: Sequence[str] | None = None,
    tolerance: float = 1e-12,
    max_iterations: int = 200,
) -> MultichannelCalibrationFit:
    """Calibrate several channels ``z_kj = a_k xi_j + b_k`` against shared standards.

    The reference values ``x_j`` are observations of latent standards
    ``xi_j`` with a covariance ``Sx`` common to every channel, written
    ``xi = x + F e`` with ``F F' = Sx`` and ``e`` standard normal. The joint
    objective is ``S = e' e + sum_(k, j) ((z_kj - a_k xi_j - b_k) / s_kj)^2``
    over every channel's slope and intercept and over ``e``
    [EQ-MEAS-CAL-021]. Because the same ``xi`` enters every channel, the
    coefficients of different channels are correlated; the joint covariance
    from the reduced normal equations [EQ-MEAS-CAL-020] carries that
    correlation. A rank-deficient ``Sx`` (a fully shared offset, or standards
    with exact values) is allowed.

    Args:
        reference: Reference values of the ``m`` standards.
        readings: One sequence of ``m`` indications per channel, with
            ``None`` where a channel did not measure a standard.
        u_readings: Standard uncertainties of the readings, one sequence per
            channel (``None`` where the reading is missing) or one number
            per channel.
        u_reference: Independent standard uncertainties of the reference
            values (non-negative).
        reference_covariance: Alternative: a symmetric positive-semidefinite
            ``m`` by ``m`` covariance, which may be dense.
        channels: Channel names; ``ch1``, ``ch2``, ... by default.
        tolerance: Relative cost-reduction tolerance.
        max_iterations: Levenberg-Marquardt iteration limit.

    Returns:
        The joint fit. With neither ``u_reference`` nor
        ``reference_covariance`` the references are exact.

    Raises:
        ValueError: If the inputs are inconsistent, a channel has fewer than
            two readings, or the data do not identify the coefficients.

    References:
        [EQ-MEAS-CAL-021], [EQ-MEAS-CAL-020],
        [REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004], [REF-CARROLL-ET-AL-2006].

    """
    xs = _finite_vector(reference, "reference")
    m = len(xs)
    k_count = len(readings)
    if k_count == 0 or m < 2:
        raise ValueError("at least one channel and two standards are required")
    if len(u_readings) != k_count:
        raise ValueError("one set of reading uncertainties per channel is required")
    names = (
        tuple(channels)
        if channels is not None
        else tuple(f"ch{k + 1}" for k in range(k_count))
    )
    if len(names) != k_count or len(set(names)) != k_count:
        raise ValueError("channel names must be unique, one per channel")
    obs: list[list[tuple[int, float, float]]] = []
    for k in range(k_count):
        if len(readings[k]) != m:
            raise ValueError("every channel needs one reading slot per standard")
        sk = u_readings[k]
        per = [sk] * m if isinstance(sk, int | float) else list(sk)
        if len(per) != m:
            raise ValueError("every channel needs one uncertainty slot per standard")
        rows = []
        for j in range(m):
            z, s = readings[k][j], per[j]
            if z is None:
                continue
            if s is None:
                raise ValueError("a reading needs its standard uncertainty")
            sv = require_finite_real(s, name="u_readings")
            if sv <= 0.0:
                raise ValueError("reading uncertainties must be positive")
            rows.append((j, require_finite_real(z, name="readings"), sv))
        if len(rows) < 2:
            raise ValueError("every channel needs at least two readings")
        obs.append(rows)
    n_obs = sum(len(rows) for rows in obs)

    factor: list[list[float]] = [[] for _ in range(m)]
    if u_reference is not None and reference_covariance is not None:
        raise ValueError("give u_reference or reference_covariance, not both")
    if u_reference is not None:
        ur = _finite_vector(u_reference, "u_reference")
        if len(ur) != m or any(v < 0.0 for v in ur):
            raise ValueError("one non-negative u_reference per standard is required")
        for j in range(m):
            if ur[j] > 0.0:
                for jj in range(m):
                    factor[jj].append(ur[j] if jj == j else 0.0)
    elif reference_covariance is not None:
        sx = tuple(
            _finite_vector(row, "reference_covariance") for row in reference_covariance
        )
        if len(sx) != m or any(len(row) != m for row in sx):
            raise ValueError("reference_covariance must be m by m")
        if any(
            abs(sx[i][j] - sx[j][i]) > 1e-12 * (1.0 + abs(sx[i][j]))
            for i in range(m)
            for j in range(i)
        ):
            raise ValueError("reference_covariance must be symmetric")
        low = cholesky_semidefinite(sx)
        for c in range(m):
            if any(low[i][c] != 0.0 for i in range(m)):
                for i in range(m):
                    factor[i].append(low[i][c])
    r_count = len(factor[0])
    width = 2 * k_count + r_count

    starts: list[float] = []
    for k in range(k_count):
        a0, b0 = _line_start([xs[j] for j, _, _ in obs[k]], [z for _, z, _ in obs[k]])
        starts += [a0, b0]
    theta0 = tuple(starts) + (0.0,) * r_count

    def xi_of(theta: tuple[float, ...]) -> list[float]:
        """Return the standards ``xi = x + F e``.

        Args:
            theta: Augmented parameters.

        Returns:
            The latent standards.

        References:
            [EQ-MEAS-CAL-021].

        """
        e = theta[2 * k_count :]
        return [
            xs[j] + math.fsum(f * ev for f, ev in zip(factor[j], e, strict=True))
            for j in range(m)
        ]

    def residual(theta: tuple[float, ...]) -> tuple[float, ...]:
        """Return the whitened residuals of the joint objective.

        Args:
            theta: ``(a_1, b_1, ..., e)``.

        Returns:
            Readings residuals followed by ``e``.

        References:
            [EQ-MEAS-CAL-021].

        """
        xi = xi_of(theta)
        out = []
        for k in range(k_count):
            a, b = theta[2 * k], theta[2 * k + 1]
            for j, z, s in obs[k]:
                out.append((z - a * xi[j] - b) / s)
        out.extend(theta[2 * k_count :])
        return tuple(out)

    def jacobian(theta: tuple[float, ...]) -> Matrix:
        """Return the Jacobian of the whitened residuals.

        Args:
            theta: ``(a_1, b_1, ..., e)``.

        Returns:
            The matrix of partial derivatives.

        References:
            [EQ-MEAS-CAL-021].

        """
        xi = xi_of(theta)
        rows: list[tuple[float, ...]] = []
        for k in range(k_count):
            a = theta[2 * k]
            for j, _, s in obs[k]:
                row = [0.0] * width
                row[2 * k] = -xi[j] / s
                row[2 * k + 1] = -1.0 / s
                for c in range(r_count):
                    row[2 * k_count + c] = -a * factor[j][c] / s
                rows.append(tuple(row))
        for c in range(r_count):
            row = [0.0] * width
            row[2 * k_count + c] = 1.0
            rows.append(tuple(row))
        return tuple(rows)

    sol = _solve_augmented(residual, jacobian, theta0, tolerance, max_iterations)
    cov = _reduced_covariance(sol.jacobian, 2 * k_count)
    dof = n_obs - 2 * k_count
    scaled = (
        None
        if dof <= 0
        else tuple(tuple(v * sol.objective / dof for v in row) for row in cov)
    )
    return MultichannelCalibrationFit(
        channels=names,
        slopes=tuple(sol.theta[2 * k] for k in range(k_count)),
        intercepts=tuple(sol.theta[2 * k + 1] for k in range(k_count)),
        covariance=cov,
        scaled_covariance=scaled,
        latent_reference=tuple(xi_of(sol.theta)),
        objective=sol.objective,
        dof=dof,
        iterations=sol.iterations,
        converged=sol.converged,
        status=sol.status,
        n_standards=m,
    )


@_equation("EQ-MEAS-CAL-004")
@_equation("EQ-MEAS-CAL-022")
@_scientific_method(
    "uncertis.multichannel_inverse_prediction",
    operation="measurement.calibration.inverse_prediction",
)
def multichannel_inverse_prediction(
    fit: MultichannelCalibrationFit,
    channel: str,
    z: float,
    u_z: float,
    *,
    scaled: bool = False,
    monte_carlo_draws: int = 0,
    seed: int | RandomStream | None = None,
) -> InversePrediction:
    """Invert one channel of a joint calibration for a new indication.

    The channel's ``(slope, intercept)`` block of the joint covariance
    feeds :func:`~uncertis.measurement.calibration.calibration.inverse_prediction`
    [EQ-MEAS-CAL-004]; the shared-reference correlation with other channels
    does not matter for one channel alone and is used by
    :func:`joint_inverse_prediction`.

    Args:
        fit: The joint fit.
        channel: Channel name.
        z: New indication of that channel.
        u_z: Non-negative standard uncertainty of ``z``.
        scaled: Use the ``S / dof`` scaled covariance.
        monte_carlo_draws: Monte Carlo draws (0 or at least 1000).
        seed: Seed, required with draws.

    Returns:
        The inverse prediction of that channel.

    References:
        [EQ-MEAS-CAL-022], [EQ-MEAS-CAL-004].

    """
    i = fit._index(channel)
    return inverse_prediction(
        fit.slopes[i],
        fit.intercepts[i],
        fit.block(channel, scaled=scaled),
        z,
        u_z,
        monte_carlo_draws=monte_carlo_draws,
        seed=seed,
    )


@dataclass(frozen=True)
class JointInversePrediction:
    """Inverse predictions of several channels with their joint covariance.

    Attributes:
        channels: Channels, in the order of ``x`` and ``covariance``.
        x: ``(z_k - b_k) / a_k`` for each channel.
        covariance: Covariance of the predictions; off-diagonal terms come
            from the shared reference standards.
        gradients: ``(dx/da, dx/db)`` of each channel.

    References:
        [EQ-MEAS-CAL-022].

    """

    channels: tuple[str, ...]
    x: tuple[float, ...]
    covariance: Matrix
    gradients: tuple[tuple[float, float], ...]

    @property
    @_equation("EQ-MEAS-CAL-022")
    def u_x(self) -> tuple[float, ...]:
        """Return the standard uncertainties of the predictions.

        Returns:
            Square roots of the diagonal of ``covariance``.

        References:
            [EQ-MEAS-CAL-022]. No other equation is evaluated.

        """
        return tuple(math.sqrt(self.covariance[i][i]) for i in range(len(self.x)))


@_equation("EQ-MEAS-CAL-022")
@_source(
    "REF-JCGM-100-2008",
    where="Sections 5.2.2 and 5.2.4, Eq. (16)",
    review="equation_read",
    relation="background",
    note=(
        "Addresses covariance and the common-reference mechanism; the joint "
        "inverse-calibration algorithm is local."
    ),
)
@_scientific_method(
    "uncertis.joint_inverse_prediction",
    operation="measurement.calibration.inverse_prediction",
)
def joint_inverse_prediction(
    fit: MultichannelCalibrationFit,
    indications: Mapping[str, tuple[float, float]],
    *,
    scaled: bool = False,
) -> JointInversePrediction:
    """Invert several channels at once, keeping their shared-reference covariance.

    For channels ``k`` with new indications ``z_k`` (independent of the
    calibration and of each other, standard uncertainty ``u_k``),
    ``x_k = (z_k - b_k) / a_k`` and
    ``cov(x_k, x_l) = g_k' C_kl g_l + delta_kl u_k^2 / a_k^2`` with
    ``g_k = (-(z_k - b_k) / a_k^2, -1 / a_k)`` and ``C_kl`` the block of the
    joint covariance [EQ-MEAS-CAL-022]. Treating the channels as
    independent would drop the ``k != l`` terms.

    Args:
        fit: The joint fit.
        indications: Channel name to ``(z, u_z)``.
        scaled: Use the ``S / dof`` scaled covariance.

    Returns:
        The predictions and their covariance, in the order of
        ``indications``.

    Raises:
        ValueError: If there is no channel or a slope is zero.
        KeyError: If a channel is unknown.

    References:
        [EQ-MEAS-CAL-022], [REF-JCGM-100-2008, Section 5.2].

    """
    names = tuple(indications)
    if not names:
        raise ValueError("at least one channel is required")
    xs, grads, us = [], [], []
    for name in names:
        i = fit._index(name)
        z, u = indications[name]
        a, b = fit.slopes[i], fit.intercepts[i]
        if a == 0.0:
            raise ValueError("a zero slope cannot be inverted")
        zz = require_finite_real(z, name="z")
        uz = require_finite_real(u, name="u_z")
        if uz < 0.0:
            raise ValueError("u_z must be non-negative")
        xs.append((zz - b) / a)
        grads.append((-(zz - b) / (a * a), -1.0 / a))
        us.append(uz / abs(a))
    size = len(names)
    cov = [[0.0] * size for _ in range(size)]
    for p_ in range(size):
        for q_ in range(size):
            blk = fit.block(names[p_], names[q_], scaled=scaled)
            gp, gq = grads[p_], grads[q_]
            cov[p_][q_] = math.fsum(
                gp[r] * blk[r][s] * gq[s] for r in range(2) for s in range(2)
            )
        cov[p_][p_] += us[p_] ** 2
    return JointInversePrediction(
        names, tuple(xs), _nested(tuple(tuple(r) for r in cov)), tuple(grads)
    )


# ---------------------------------------------------------------------------
# Adapter to the measurement chain
# ---------------------------------------------------------------------------


class CalibratedResponseStage(ResponseStage):
    """A response stage whose coefficients came from a calibration.

    The stage behaves exactly like
    :class:`~uncertis.measurement.signal.instrument_chain.ResponseStage` and keeps
    the coefficient covariance and the fit for downstream design.

    References:
        [EQ-MEAS-CAL-023].

    """

    @_equation("EQ-MEAS-CAL-023")
    def __init__(
        self,
        response: AffineResponse | PolynomialResponse,
        coefficients: Sequence[float],
        covariance: Matrix,
        fit: OrthogonalDistanceFit,
        convention: str,
    ) -> None:
        """Store the response and its calibration record.

        Args:
            response: Fitted response.
            coefficients: ``(c_0, c_1, ...)`` in ascending powers.
            covariance: Covariance of the coefficients under ``convention``.
            fit: The orthogonal distance fit.
            convention: ``"known-variance"`` or ``"scaled"``.

        References:
            [EQ-MEAS-CAL-023]. No mathematical equation is evaluated.

        """
        super().__init__(response)
        self.coefficients = tuple(float(c) for c in coefficients)
        self.coefficient_covariance = covariance
        self.fit = fit
        self.covariance_convention = convention


@dataclass(frozen=True)
class ChainCalibration:
    """A chain with a calibrated response stage.

    Attributes:
        chain: New chain; the original is unchanged and its other stages
            are shared.
        stage_index: Position of the calibrated stage.
        coefficients: ``(c_0, c_1, ...)`` in ascending powers (offset, then
            gain for a straight line).
        covariance: Covariance of the coefficients under ``convention``.
        convention: ``"known-variance"`` or ``"scaled"``.
        fit: The orthogonal distance fit.

    References:
        [EQ-MEAS-CAL-023].

    """

    chain: MeasurementChain
    stage_index: int
    coefficients: tuple[float, ...]
    covariance: Matrix
    convention: str
    fit: OrthogonalDistanceFit


@_equation("EQ-MEAS-CAL-001")
def _polynomial_start(
    xs: Sequence[float], ys: Sequence[float], degree: int
) -> tuple[float, ...]:
    """Return least-squares polynomial coefficients as a starting point.

    Args:
        xs: Reference values.
        ys: Indications.
        degree: Polynomial degree.

    Returns:
        Coefficients in ascending powers.

    References:
        [EQ-MEAS-CAL-001].

    """
    result = least_squares(
        lambda c: tuple(
            y - math.fsum(cj * x**j for j, cj in enumerate(c))
            for x, y in zip(xs, ys, strict=True)
        ),
        (0.0,) * (degree + 1),
        jacobian=lambda c: tuple(tuple(-(x**j) for j in range(degree + 1)) for x in xs),
        tolerance=1e-14,
    )
    return tuple(result.x)


@_equation("EQ-MEAS-CAL-019")
@_equation("EQ-MEAS-CAL-020")
@_equation("EQ-MEAS-CAL-023")
@_equation("EQ-MEAS-INST-003")
@_scientific_method(
    "uncertis.calibrate_chain_response",
    operation="measurement.calibration.chain_response_calibration",
)
def calibrate_chain_response(
    chain: MeasurementChain,
    reference: Sequence[float],
    indication: Sequence[float],
    u_reference: Sequence[float],
    u_indication: Sequence[float],
    *,
    degree: int = 1,
    correlation: Sequence[float] | float = 0.0,
    valid_range: tuple[float, float] | None = None,
    stage_index: int | None = None,
    scaled: bool = False,
) -> ChainCalibration:
    """Calibrate the response stage of a chain from reference data.

    The response ``r = h(q)`` is fitted in the physical direction
    (indication as a function of the reference value) by orthogonal distance
    regression [EQ-MEAS-CAL-019]. A new chain is returned in which the
    response stage is a :class:`CalibratedResponseStage` built from the
    coefficients (an :class:`~uncertis.measurement.signal.instruments.AffineResponse`
    for ``degree = 1``, a
    :class:`~uncertis.measurement.signal.instruments.PolynomialResponse` otherwise)
    and the covariance of the coefficients is recorded on it and in the
    result [EQ-MEAS-CAL-023]. The other stages and the instrument record are
    carried over unchanged. The calibrated range defaults to the span of the
    reference values, so the chain flags extrapolation.

    Args:
        chain: The chain to calibrate.
        reference: Reference values ``q`` of the standards.
        indication: Indications of the response stage at those standards.
        u_reference: Non-negative standard uncertainties of ``reference``.
        u_indication: Positive standard uncertainties of ``indication``.
        degree: Degree of the response polynomial (1 for a straight line).
        correlation: Per-point error correlation.
        valid_range: Calibrated interval; the reference span by default.
        stage_index: Position of the response stage; needed only if the
            chain has several.
        scaled: Record the ``S / (n - p)`` scaled covariance instead of the
            known-variance one.

    Returns:
        The calibration record with the new chain.

    Raises:
        ValueError: If the chain has no (or an ambiguous) response stage, or
            the data are invalid.

    References:
        [EQ-MEAS-CAL-023], [EQ-MEAS-CAL-019], [EQ-MEAS-CAL-020],
        [EQ-MEAS-INST-003].

    """
    candidates = [i for i, s in enumerate(chain.stages) if isinstance(s, ResponseStage)]
    if stage_index is None:
        if len(candidates) != 1:
            raise ValueError(
                "the chain must have exactly one response stage, or give stage_index"
            )
        idx = candidates[0]
    else:
        if stage_index not in candidates:
            raise ValueError("stage_index does not point at a response stage")
        idx = stage_index
    xs = _finite_vector(reference, "reference")
    ys = _finite_vector(indication, "indication")
    model = polynomial_model(degree)
    fit = orthogonal_distance_regression(
        model,
        xs,
        ys,
        _polynomial_start(xs, ys, degree),
        u_x=u_reference,
        u_y=u_indication,
        correlation=correlation,
    )
    if scaled and fit.scaled_covariance is None:
        raise ValueError("no residual degrees of freedom for the scaled covariance")
    cov = fit.scaled_covariance if scaled and fit.scaled_covariance else fit.covariance
    rng = valid_range if valid_range is not None else (min(xs), max(xs))
    response: AffineResponse | PolynomialResponse
    if degree == 1:
        response = AffineResponse(fit.beta[1], fit.beta[0], rng)
    else:
        response = PolynomialResponse(fit.beta, rng)
    convention = "scaled" if scaled else "known-variance"
    stage = CalibratedResponseStage(response, fit.beta, cov, fit, convention)
    stages: list[ChainStage] = list(chain.stages)
    stages[idx] = stage
    return ChainCalibration(
        MeasurementChain(stages, chain.spec), idx, fit.beta, cov, convention, fit
    )


__all__ = [
    "CalibratedResponseStage",
    "ChainCalibration",
    "JointInversePrediction",
    "MultichannelCalibrationFit",
    "OrthogonalDistanceFit",
    "RegressionModel",
    "calibrate_chain_response",
    "joint_inverse_prediction",
    "multichannel_inverse_prediction",
    "multichannel_line_fit",
    "orthogonal_distance_regression",
    "polynomial_model",
]
