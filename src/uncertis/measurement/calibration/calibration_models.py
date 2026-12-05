"""Worked calibration models: order choice, errors in variables, ratios and counts.

The module collects the calibration-side analyses that the published worked
examples of GUM-5 and NIST TN 1900 need beyond the straight-line ladder of
:mod:`uncertis.measurement.calibration.calibration` and the polynomial fit of
:mod:`uncertis.measurement.calibration.polynomial`:

* :func:`information_criteria` and the closed-curve areas
  :func:`polygon_area` and :func:`fourier_curve_area`: the choice of a model
  order and the area enclosed by a fitted boundary [EQ-MEAS-CAL-006],
  [EQ-MEAS-CAL-007];
* :func:`proportional_eiv_fit`: the slope through the origin with an
  uncertainty in both coordinates, by the profiled ISO-type criterion
  [EQ-MEAS-CAL-008];
* :func:`polynomial_degree_tests`, :func:`polynomial_coefficient_tests` and
  :func:`invert_polynomial_in_range`: nested F tests for the degree and the
  inversion of a calibration polynomial by selecting the root inside the
  calibrated range [EQ-MEAS-CAL-009];
* :func:`poisson_jeffreys_posterior` and :func:`poisson_goodness_of_fit`: the
  exact gamma posterior of a Poisson mean [EQ-MEAS-CAL-010];
* :func:`logistic_ratio_fit`: a logistic regression whose ratio ``-a/b`` is
  the measurand, with the delta method, Fieller's set, the profile
  likelihood and the exact parametric bootstrap [EQ-MEAS-CAL-011];
* :func:`guenther_possolo_fit`: a calibration whose ratios enter through a
  Student-t log term [EQ-MEAS-CAL-012];
* :func:`origin_line_fit` and :func:`origin_line_posterior`: the line through
  the origin by ordinary and weighted least squares with propagated
  uncertainties, and by a Bayesian marginal posterior
  [EQ-MEAS-CAL-013], [EQ-MEAS-CAL-014];
* :func:`bootstrap_pairs`: a seeded pairs bootstrap of any slope statistic.

Common pitfalls:
    - The estimator is part of the measurement model: ordinary and weighted
      least squares through the origin differ by more than their stated
      uncertainties on the torque data of GUM-5 Example 9.
    - A confidence set for a ratio can be unbounded; a finite delta-method
      uncertainty then describes curvature at the estimate, not a
      confidence statement.
    - A polynomial can have several real roots; the inversion refuses to
      choose when zero or several lie in the calibrated range.

References:
    [REF-JCGM-GUM-5-2026], [REF-POSSOLO-2015], [REF-AKAIKE-1974],
    [REF-SCHWARZ-1978], [REF-HURVICH-TSAI-1989], [REF-FIELLER-1954],
    [REF-EFRON-1979], [REF-WELCH-1947], [REF-SATTERTHWAITE-1946],
    [REF-MCCULLAGH-NELDER-1989], [REF-JCGM-100-2008].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import NormalDist

from uncertis.core import RandomStream, require_finite_real, resolve_stream
from uncertis.measurement.calibration.calibration import ols_line
from uncertis.measurement.calibration.detection import FiellerSet, fieller_set
from uncertis.measurement.calibration.polynomial import (
    PolynomialCalibration,
    polynomial_calibration,
)
from uncertis.numerics import integrate
from uncertis.numerics.optimize import brent_root, minimize_bfgs
from uncertis.stats.descriptive.order import quantile
from uncertis.stats.distributions import Gamma
from uncertis.stats.inference.bayesian.conjugate import student_t_quantile
from uncertis.stats.inference.testing.sampling_distributions import (
    chi_square_sf,
    f_sf,
    student_t_sf,
)

_STANDARD = NormalDist()


def _reals(values: Sequence[float], name: str) -> tuple[float, ...]:
    """Return a tuple of finite reals.

    Args:
        values: Numbers to validate.
        name: Name used in error messages.

    Returns:
        The values as floats.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """
    return tuple(require_finite_real(v, name=name) for v in values)


def _positive(values: Sequence[float], name: str) -> tuple[float, ...]:
    """Return a tuple of finite positive reals.

    Args:
        values: Numbers to validate.
        name: Name used in error messages.

    Returns:
        The values as floats.

    Raises:
        ValueError: If a value is not positive.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """
    out = _reals(values, name)
    if any(v <= 0.0 for v in out):
        raise ValueError(f"{name} must be positive")
    return out


def _check_level(level: float) -> float:
    """Return a coverage level strictly inside ``(0, 1)``.

    Args:
        level: Candidate level.

    Returns:
        The level as a float.

    Raises:
        ValueError: If the level is outside ``(0, 1)``.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """
    p = require_finite_real(level, name="level")
    if not 0.0 < p < 1.0:
        raise ValueError("level must lie strictly between zero and one")
    return p


# ---------------------------------------------------------------------------
# Model order and the area of a fitted closed curve
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InformationCriteria:
    """AIC, AICc and BIC of a least-squares fit.

    Args:
        chi_square: Weighted residual sum of squares ``chi^2``.
        n_observations: Number of scalar observations ``N``.
        n_parameters: Number of fitted parameters ``k``.
        aic: ``chi^2 + 2 k``.
        aicc: ``aic + 2 k (k + 1) / (N - k - 1)``.
        bic: ``chi^2 + k ln N``.

    References:
        [EQ-MEAS-CAL-006], [REF-AKAIKE-1974], [REF-SCHWARZ-1978],
        [REF-HURVICH-TSAI-1989].

    """

    chi_square: float
    n_observations: int
    n_parameters: int
    aic: float
    aicc: float
    bic: float


def information_criteria(
    chi_square: float, n_observations: int, n_parameters: int
) -> InformationCriteria:
    """Return AIC, AICc and BIC for a Gaussian least-squares fit.

    The formulas are stated here and in the equation record because
    conventions differ by a factor of two between sources; no other
    convention is applied silently.

    Args:
        chi_square: Non-negative ``chi^2`` of the fit.
        n_observations: Number of scalar observations ``N``.
        n_parameters: Number of fitted parameters ``k``, with ``N > k + 1``.

    Returns:
        The three criteria.

    Raises:
        ValueError: If ``chi_square`` is negative or ``N <= k + 1``.

    References:
        [EQ-MEAS-CAL-006], [REF-AKAIKE-1974], [REF-SCHWARZ-1978],
        [REF-HURVICH-TSAI-1989].

    """
    c2 = require_finite_real(chi_square, name="chi_square")
    n, k = int(n_observations), int(n_parameters)
    if c2 < 0.0:
        raise ValueError("chi_square must be non-negative")
    if k < 1 or n <= k + 1:
        raise ValueError("n_observations must exceed n_parameters + 1")
    aic = c2 + 2.0 * k
    aicc = aic + 2.0 * k * (k + 1) / (n - k - 1)
    return InformationCriteria(c2, n, k, aic, aicc, c2 + k * math.log(n))


def chi_square_from_rmsr(rmsr: float, n_observations: int, n_parameters: int) -> float:
    """Return ``chi^2 = RMSR^2 (N - k)`` from a root-mean-square residual.

    Args:
        rmsr: Non-negative root-mean-square residual on the scale of unit
            standard uncertainty.
        n_observations: Number of scalar observations ``N``.
        n_parameters: Number of fitted parameters ``k``.

    Returns:
        The weighted residual sum of squares.

    Raises:
        ValueError: If ``rmsr`` is negative or ``N <= k``.

    References:
        [EQ-MEAS-CAL-006].

    """
    r = require_finite_real(rmsr, name="rmsr")
    if r < 0.0 or int(n_observations) <= int(n_parameters):
        raise ValueError("rmsr must be non-negative and N must exceed k")
    return r * r * (int(n_observations) - int(n_parameters))


@dataclass(frozen=True)
class ClosedCurveArea:
    """Area enclosed by a closed boundary, with its orientation.

    Args:
        signed_area: Positive for a counterclockwise boundary, negative for
            a clockwise one.
        area: ``abs(signed_area)``.
        orientation: ``"counterclockwise"``, ``"clockwise"`` or
            ``"degenerate"``.

    References:
        [EQ-MEAS-CAL-007].

    """

    signed_area: float
    area: float
    orientation: str


def _orient(signed: float) -> ClosedCurveArea:
    """Wrap a signed area with its orientation.

    Args:
        signed: Signed area.

    Returns:
        The record.

    References:
        [EQ-MEAS-CAL-007].

    """
    if signed > 0.0:
        name = "counterclockwise"
    elif signed < 0.0:
        name = "clockwise"
    else:
        name = "degenerate"
    return ClosedCurveArea(signed, abs(signed), name)


def polygon_area(points: Sequence[tuple[float, float]]) -> ClosedCurveArea:
    """Return the shoelace area of a closed polygon with its orientation.

    Args:
        points: At least three vertices; the polygon is closed implicitly.

    Returns:
        ``(1/2) sum (x_i y_{i+1} - x_{i+1} y_i)``, positive when the
        vertices run counterclockwise.

    Raises:
        ValueError: If fewer than three vertices are given.

    References:
        [EQ-MEAS-CAL-007].

    """
    pts = [
        (require_finite_real(a, name="x"), require_finite_real(b, name="y"))
        for a, b in points
    ]
    if len(pts) < 3:
        raise ValueError("at least three vertices are required")
    shifted = pts[1:] + pts[:1]
    total = math.fsum(
        a[0] * b[1] - b[0] * a[1] for a, b in zip(pts, shifted, strict=True)
    )
    return _orient(0.5 * total)


def fourier_curve_area(
    x_cos: Sequence[float],
    x_sin: Sequence[float],
    y_cos: Sequence[float],
    y_sin: Sequence[float],
) -> ClosedCurveArea:
    """Return the area enclosed by a closed Fourier curve.

    The curve is ``x(t) = a_0 + sum_k (a_k cos kt + b_k sin kt)`` and
    ``y(t) = c_0 + sum_k (c_k cos kt + d_k sin kt)`` for ``t`` in
    ``[0, 2 pi]``; the area is ``(1/2) int (x y' - y x') dt =
    pi sum_k k (a_k d_k - b_k c_k)``. The orientation is part of the result:
    a counterclockwise curve has a positive signed area.

    Args:
        x_cos: ``a_1 ... a_n``.
        x_sin: ``b_1 ... b_n``.
        y_cos: ``c_1 ... c_n``.
        y_sin: ``d_1 ... d_n``.

    Returns:
        The signed and absolute area.

    Raises:
        ValueError: If the four sequences differ in length or are empty.

    References:
        [EQ-MEAS-CAL-007].

    """
    a, b = _reals(x_cos, "x_cos"), _reals(x_sin, "x_sin")
    c, d = _reals(y_cos, "y_cos"), _reals(y_sin, "y_sin")
    if not a or not len(a) == len(b) == len(c) == len(d):
        raise ValueError("the four coefficient lists must have the same length")
    signed = math.pi * math.fsum(
        (k + 1) * (a[k] * d[k] - b[k] * c[k]) for k in range(len(a))
    )
    return _orient(signed)


# ---------------------------------------------------------------------------
# Errors in variables: the slope through the origin
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProportionalEIVFit:
    """Slope through the origin with uncertainty in both coordinates.

    Args:
        slope: ``beta`` minimizing the profiled criterion.
        objective: ``S(beta)``.
        dof: ``n - 1``.
        fitted_x: Fitted true values ``xi_j = beta rho_j`` of the first
            coordinate.
        fitted_response: Fitted true responses ``rho_j``.
        u_slope: Standard uncertainty from the curvature of the profiled
            criterion, ``sqrt(2 / S''(beta))``.

    References:
        [EQ-MEAS-CAL-008], [REF-POSSOLO-2015].

    """

    slope: float
    objective: float
    dof: int
    fitted_x: tuple[float, ...]
    fitted_response: tuple[float, ...]
    u_slope: float

    def predict(self, response: float) -> float:
        """Return the first coordinate for a new response, ``beta r``.

        Args:
            response: Finite response value.

        Returns:
            ``slope * response``.

        References:
            [EQ-MEAS-CAL-008].

        """
        return self.slope * require_finite_real(response, name="response")


def _eiv_objective(
    beta: float,
    x: Sequence[float],
    ux: Sequence[float],
    r: Sequence[float],
    ur: Sequence[float],
) -> float:
    """Return the profiled criterion ``S(beta)``.

    Args:
        beta: Slope.
        x: First coordinate.
        ux: Its standard uncertainties.
        r: Response.
        ur: Its standard uncertainties.

    Returns:
        ``sum (x - beta r)^2 / (ux^2 + beta^2 ur^2)``.

    References:
        [EQ-MEAS-CAL-008].

    """
    return math.fsum(
        (xi - beta * ri) ** 2 / (a * a + beta * beta * b * b)
        for xi, a, ri, b in zip(x, ux, r, ur, strict=True)
    )


def _eiv_derivative(
    beta: float,
    x: Sequence[float],
    ux: Sequence[float],
    r: Sequence[float],
    ur: Sequence[float],
) -> float:
    """Return ``dS/dbeta`` of the profiled criterion.

    Args:
        beta: Slope.
        x: First coordinate.
        ux: Its standard uncertainties.
        r: Response.
        ur: Its standard uncertainties.

    Returns:
        The derivative of the profiled criterion.

    References:
        [EQ-MEAS-CAL-008].

    """
    terms = []
    for xi, a, ri, b in zip(x, ux, r, ur, strict=True):
        den = a * a + beta * beta * b * b
        e = xi - beta * ri
        terms.append((-2.0 * ri * e * den - 2.0 * beta * b * b * e * e) / den**2)
    return math.fsum(terms)


def _eiv_slope(
    x: Sequence[float],
    ux: Sequence[float],
    r: Sequence[float],
    ur: Sequence[float],
    bracket: tuple[float, float] | None,
) -> float:
    """Return the minimizer of the profiled criterion.

    Args:
        x: First coordinate.
        ux: Its standard uncertainties.
        r: Response (positive).
        ur: Its standard uncertainties.
        bracket: Optional ``(low, high)`` with a sign change of ``dS/dbeta``;
            the full ratio range is scanned when omitted or invalid.

    Returns:
        The slope.

    Raises:
        ValueError: If no minimum is found.

    References:
        [EQ-MEAS-CAL-008].

    """

    def derivative(b: float) -> float:
        """Return ``dS/dbeta`` at ``b``.

        References:
            [EQ-MEAS-CAL-008].

        """
        return _eiv_derivative(b, x, ux, r, ur)

    if bracket is not None:
        lo, hi = bracket
        if derivative(lo) < 0.0 < derivative(hi):
            return brent_root(derivative, lo, hi, tolerance=1e-18).root
    ratios = [xi / ri for xi, ri in zip(x, r, strict=True) if xi / ri > 0.0]
    if not ratios:
        raise ValueError("no positive ratio x / response; the slope is not identified")
    lo_s, hi_s = 0.5 * min(ratios), 2.0 * max(ratios)
    grid = [lo_s * (hi_s / lo_s) ** (i / 400.0) for i in range(401)]
    values = [derivative(g) for g in grid]
    best: tuple[float, float] | None = None
    for i in range(400):
        if values[i] < 0.0 <= values[i + 1]:
            cand = brent_root(derivative, grid[i], grid[i + 1], tolerance=1e-18).root
            s = _eiv_objective(cand, x, ux, r, ur)
            if best is None or s < best[0]:
                best = (s, cand)
    if best is None:
        raise ValueError("the profiled criterion has no interior minimum")
    return best[1]


def proportional_eiv_fit(
    x: Sequence[float],
    u_x: Sequence[float],
    response: Sequence[float],
    u_response: Sequence[float],
) -> ProportionalEIVFit:
    """Fit ``x = beta * response`` with uncertainty in both coordinates.

    The true responses are profiled out, which leaves the
    one-dimensional criterion ``S(beta) = sum (x_j - beta r_j)^2 /
    (u(x_j)^2 + beta^2 u(r_j)^2)``. Dropping the intercept is a recorded
    model choice, not a default; the function does not fit one.

    Args:
        x: First coordinate (for example amount fractions).
        u_x: Positive standard uncertainties of ``x``.
        response: Positive responses ``r_j``.
        u_response: Positive standard uncertainties of the responses.

    Returns:
        The slope, the criterion, the fitted true values and the standard
        uncertainty from the criterion's curvature.

    Raises:
        ValueError: If the inputs differ in length, a response or an
            uncertainty is not positive, or no minimum exists.

    References:
        [EQ-MEAS-CAL-008], [REF-POSSOLO-2015].

    """
    xs, rs = _reals(x, "x"), _positive(response, "response")
    ux, ur = _positive(u_x, "u_x"), _positive(u_response, "u_response")
    n = len(xs)
    if not len(rs) == len(ux) == len(ur) == n or n < 2:
        raise ValueError("at least two points and equal lengths are required")
    beta = _eiv_slope(xs, ux, rs, ur, None)
    s_min = _eiv_objective(beta, xs, ux, rs, ur)
    h = 1e-3 * beta
    second = (
        _eiv_objective(beta + h, xs, ux, rs, ur)
        - 2.0 * s_min
        + _eiv_objective(beta - h, xs, ux, rs, ur)
    ) / (h * h)
    rho, xi = [], []
    for xj, a, rj, b in zip(xs, ux, rs, ur, strict=True):
        wx, wr = beta / (a * a), 1.0 / (b * b)
        r_hat = (wx * xj + wr * rj) / (beta * wx + wr)
        rho.append(r_hat)
        xi.append(beta * r_hat)
    return ProportionalEIVFit(
        beta, s_min, n - 1, tuple(xi), tuple(rho), math.sqrt(2.0 / second)
    )


@dataclass(frozen=True)
class SlopeMonteCarlo:
    """Monte Carlo summary of a fitted slope.

    Args:
        standard_deviation: Sample standard deviation of the slopes.
        interval: Equal-tailed interval at ``level``.
        level: Coverage of ``interval``.
        replicates: Number of simulated data sets.
        monte_carlo_se: ``sd / sqrt(2 (replicates - 1))``, the standard
            error of ``standard_deviation`` under normality.

    References:
        [EQ-MEAS-CAL-008], [REF-POSSOLO-2015].

    """

    standard_deviation: float
    interval: tuple[float, float]
    level: float
    replicates: int
    monte_carlo_se: float


def proportional_eiv_monte_carlo(
    fit: ProportionalEIVFit,
    u_x: Sequence[float],
    u_response: Sequence[float],
    *,
    replicates: int = 2000,
    level: float = 0.95,
    seed: int | RandomStream | None = 0,
) -> SlopeMonteCarlo:
    """Simulate the slope around the fitted true values.

    Each replicate draws ``x_j* ~ N(xi_j, u(x_j)^2)`` and
    ``r_j* ~ N(rho_j, u(r_j)^2)`` and refits the slope.

    Args:
        fit: A :class:`ProportionalEIVFit`.
        u_x: Standard uncertainties of ``x`` used for the fit.
        u_response: Standard uncertainties of the responses.
        replicates: Number of simulated data sets (at least 100).
        level: Coverage of the interval.
        seed: Seed or stream; ``None`` is not reproducible.

    Returns:
        The standard deviation and interval of the simulated slopes.

    Raises:
        ValueError: If the lengths or counts are invalid.

    References:
        [EQ-MEAS-CAL-008], [REF-POSSOLO-2015].

    """
    ux, ur = _positive(u_x, "u_x"), _positive(u_response, "u_response")
    n = len(fit.fitted_x)
    if len(ux) != n or len(ur) != n or int(replicates) < 100:
        raise ValueError("lengths must match the fit and replicates must be >= 100")
    p = _check_level(level)
    gen = resolve_stream(seed).generator()
    slopes = []
    for _ in range(int(replicates)):
        xs = [
            m + s * gen.gauss(0.0, 1.0) for m, s in zip(fit.fitted_x, ux, strict=True)
        ]
        rs = [
            m + s * gen.gauss(0.0, 1.0)
            for m, s in zip(fit.fitted_response, ur, strict=True)
        ]
        slopes.append(_eiv_slope(xs, ux, rs, ur, (0.97 * fit.slope, 1.03 * fit.slope)))
    m = math.fsum(slopes) / len(slopes)
    sd = math.sqrt(math.fsum((s - m) ** 2 for s in slopes) / (len(slopes) - 1))
    lo = quantile(slopes, 0.5 * (1.0 - p))
    hi = quantile(slopes, 0.5 * (1.0 + p))
    return SlopeMonteCarlo(
        sd, (lo, hi), p, len(slopes), sd / math.sqrt(2.0 * (len(slopes) - 1))
    )


# ---------------------------------------------------------------------------
# Polynomial calibration: degree tests and inversion by root selection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoefficientTest:
    """A two-sided t test of one polynomial coefficient against zero.

    Args:
        index: Power ``k`` of the coefficient.
        estimate: ``beta_k``.
        standard_error: Its standard uncertainty.
        t_statistic: ``estimate / standard_error``.
        p_value: Two-sided p value with the residual degrees of freedom.

    References:
        [EQ-MEAS-CAL-009], [REF-JCGM-100-2008, Section H.3].

    """

    index: int
    estimate: float
    standard_error: float
    t_statistic: float
    p_value: float


def polynomial_coefficient_tests(
    fit: PolynomialCalibration,
) -> tuple[CoefficientTest, ...]:
    """Return the t tests of every coefficient of a fitted polynomial.

    The covariance convention of the fit is used as given; with the
    residual-scale convention the tests are the classical t tests.

    Args:
        fit: A fitted polynomial calibration.

    Returns:
        One test per coefficient, ascending in power.

    References:
        [EQ-MEAS-CAL-009], [REF-JCGM-100-2008, Section H.3].

    """
    out = []
    for k, (b, se) in enumerate(
        zip(fit.coefficients, fit.standard_errors, strict=True)
    ):
        t = b / se
        out.append(CoefficientTest(k, b, se, t, 2.0 * student_t_sf(abs(t), fit.dof)))
    return tuple(out)


@dataclass(frozen=True)
class NestedFTest:
    """Nested F test of a polynomial of degree ``d`` against degree ``d - 1``.

    Args:
        degree: The higher degree ``d``.
        rss_lower: Residual sum of squares of degree ``d - 1``.
        rss_higher: Residual sum of squares of degree ``d``.
        f_statistic: ``(rss_lower - rss_higher) / (rss_higher / dof)``.
        dof: Residual degrees of freedom of degree ``d``.
        p_value: Upper tail of ``F(1, dof)`` at the statistic.

    References:
        [EQ-MEAS-CAL-009].

    """

    degree: int
    rss_lower: float
    rss_higher: float
    f_statistic: float
    dof: int
    p_value: float


def polynomial_degree_tests(
    x: Sequence[float],
    z: Sequence[float],
    max_degree: int,
    *,
    center: float = 0.0,
) -> tuple[NestedFTest, ...]:
    """Test each polynomial degree against the one below it.

    Args:
        x: Reference values.
        z: Indications.
        max_degree: Highest degree to test (at least 2).
        center: Centre of the powers.

    Returns:
        Tests for degrees ``2 ... max_degree``.

    Raises:
        ValueError: If ``max_degree < 2`` or a fit is impossible.

    References:
        [EQ-MEAS-CAL-009].

    """
    if int(max_degree) < 2:
        raise ValueError("max_degree must be at least 2")
    fits = [
        polynomial_calibration(x, z, d, center=center)
        for d in range(1, int(max_degree) + 1)
    ]
    rss = [f.residual_sd**2 * f.dof for f in fits]
    out = []
    for d in range(2, int(max_degree) + 1):
        higher = fits[d - 1]
        f_stat = (rss[d - 2] - rss[d - 1]) / (rss[d - 1] / higher.dof)
        out.append(
            NestedFTest(
                d,
                rss[d - 2],
                rss[d - 1],
                f_stat,
                higher.dof,
                f_sf(f_stat, 1, higher.dof),
            )
        )
    return tuple(out)


def real_polynomial_roots(coefficients: Sequence[float]) -> tuple[float, ...]:
    """Return the real roots of ``sum_k c_k t^k`` in ascending order.

    The roots are bracketed between the real roots of the derivative and
    found by Brent's method, so each simple real root is located to
    floating-point resolution. A root at a critical point (even
    multiplicity) is returned when the polynomial vanishes there to
    ``1e-12`` of its coefficient scale.

    Args:
        coefficients: ``c_0 ... c_n`` with ``c_n != 0``.

    Returns:
        The distinct real roots, ascending.

    Raises:
        ValueError: If the leading coefficient is zero or the list is empty.

    References:
        [EQ-MEAS-CAL-009], [REF-BRENT-1973].

    """
    c = list(_reals(coefficients, "coefficients"))
    while c and c[-1] == 0.0:
        c.pop()
    if len(c) < 2:
        raise ValueError("a polynomial of degree at least 1 is required")

    def value(t: float, cs: Sequence[float]) -> float:
        """Evaluate a polynomial by Horner's rule.

        References:
            [EQ-MEAS-CAL-009]. No other equation is evaluated.

        """
        acc = 0.0
        for v in reversed(cs):
            acc = acc * t + v
        return acc

    def roots_of(cs: list[float]) -> list[float]:
        """Return the real roots of one polynomial by derivative bracketing.

        References:
            [EQ-MEAS-CAL-009], [REF-BRENT-1973].

        """
        if len(cs) == 2:
            return [-cs[0] / cs[1]]
        deriv = [k * cs[k] for k in range(1, len(cs))]
        crit = roots_of(deriv)
        bound = 1.0 + max(abs(v / cs[-1]) for v in cs[:-1])
        pts = [-bound, *crit, bound]
        found: list[float] = []
        tol = 1e-12 * max(abs(v) for v in cs)
        for a, b in zip(pts[:-1], pts[1:], strict=True):
            fa, fb = value(a, cs), value(b, cs)
            if fa == 0.0:
                found.append(a)
            elif fa * fb < 0.0:
                found.append(
                    brent_root(lambda t: value(t, cs), a, b, tolerance=1e-15).root
                )
        for p in crit:
            if abs(value(p, cs)) <= tol and not any(
                abs(p - r) < 1e-9 * (1 + abs(p)) for r in found
            ):
                found.append(p)
        return sorted(found)

    roots = roots_of(c)
    distinct: list[float] = []
    for r in roots:
        if not distinct or abs(r - distinct[-1]) > 1e-12 * (1.0 + abs(r)):
            distinct.append(r)
    return tuple(distinct)


@dataclass(frozen=True)
class PolynomialInversion:
    """Inversion of a calibration polynomial with root selection.

    Args:
        indication: The indication that is inverted.
        roots: Every real root ``x`` of ``f(x) = indication``, ascending.
        selected: The unique root inside ``x_range``.
        x_range: The range that selected the root.

    References:
        [EQ-MEAS-CAL-009].

    """

    indication: float
    roots: tuple[float, ...]
    selected: float
    x_range: tuple[float, float]


class CalibrationInversionError(ValueError):
    """The inversion has zero or several roots in the calibrated range.

    Args:
        message: Description of the failure.
        roots: Every real root found.

    References:
        [EQ-MEAS-CAL-009]. No mathematical equation is evaluated.

    """

    def __init__(self, message: str, roots: tuple[float, ...]) -> None:
        """Store the message and the roots.

        Args:
            message: Description of the failure.
            roots: Every real root found.

        References:
            [EQ-MEAS-CAL-009]. No mathematical equation is evaluated.

        """
        super().__init__(message)
        self.roots = roots


def invert_polynomial_in_range(
    fit: PolynomialCalibration,
    indication: float,
    x_range: tuple[float, float] | None = None,
) -> PolynomialInversion:
    """Solve ``f(x) = indication`` and keep the root in the calibrated range.

    Args:
        fit: A fitted polynomial calibration.
        indication: The indication to invert.
        x_range: Range that selects the root; defaults to the data range of
            the fit.

    Returns:
        All real roots and the selected one.

    Raises:
        CalibrationInversionError: If no root or more than one root lies in
            the range; the roots are attached to the exception.

    References:
        [EQ-MEAS-CAL-009].

    """
    z = require_finite_real(indication, name="indication")
    lo, hi = fit.x_range if x_range is None else x_range
    coeffs = list(fit.coefficients)
    coeffs[0] -= z
    roots = tuple(fit.center + t for t in real_polynomial_roots(coeffs))
    inside = tuple(r for r in roots if lo <= r <= hi)
    if len(inside) != 1:
        raise CalibrationInversionError(
            f"{len(inside)} real roots lie in the calibrated range [{lo}, {hi}]; "
            "exactly one is required",
            roots,
        )
    return PolynomialInversion(z, roots, inside[0], (lo, hi))


# ---------------------------------------------------------------------------
# Counts: the exact gamma posterior of a Poisson mean
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PoissonJeffreysPosterior:
    """Gamma posterior of a Poisson mean under the Jeffreys prior.

    Args:
        shape: ``s + 1/2`` with ``s`` the total count.
        rate: ``m``, the number of regions.
        mean: Sample mean ``s / m`` of the counts.
        variance: Sample variance with denominator ``m``.
        posterior_mean: ``shape / rate``.
        posterior_sd: ``sqrt(shape) / rate``.
        interval: Equal-tailed credible interval.
        level: Credibility of ``interval``.

    References:
        [EQ-MEAS-CAL-010], [REF-POSSOLO-2015].

    """

    shape: float
    rate: float
    mean: float
    variance: float
    posterior_mean: float
    posterior_sd: float
    interval: tuple[float, float]
    level: float


def poisson_jeffreys_posterior(
    values: Sequence[int],
    frequencies: Sequence[int],
    *,
    level: float = 0.95,
) -> PoissonJeffreysPosterior:
    """Return the exact posterior of a Poisson mean from a frequency table.

    Args:
        values: Distinct counts per region.
        frequencies: Number of regions with each count.
        level: Credibility of the equal-tailed interval.

    Returns:
        The posterior ``Gamma(s + 1/2, m)`` and its summaries.

    Raises:
        ValueError: If the table is empty, lengths differ or a value or
            frequency is negative.

    References:
        [EQ-MEAS-CAL-010], [REF-POSSOLO-2015].

    """
    p = _check_level(level)
    if len(values) != len(frequencies) or not values:
        raise ValueError("values and frequencies must be non-empty and equal in length")
    if any(int(v) < 0 for v in values) or any(int(f) < 0 for f in frequencies):
        raise ValueError("counts and frequencies must be non-negative")
    m = sum(int(f) for f in frequencies)
    s = sum(int(v) * int(f) for v, f in zip(values, frequencies, strict=True))
    if m < 1:
        raise ValueError("at least one region is required")
    mean = s / m
    var = (
        math.fsum(
            int(f) * (int(v) - mean) ** 2
            for v, f in zip(values, frequencies, strict=True)
        )
        / m
    )
    dist = Gamma(s + 0.5, float(m))
    interval = (dist.quantile(0.5 * (1.0 - p)), dist.quantile(0.5 * (1.0 + p)))
    return PoissonJeffreysPosterior(
        s + 0.5, float(m), mean, var, (s + 0.5) / m, math.sqrt(s + 0.5) / m, interval, p
    )


@dataclass(frozen=True)
class PoissonGoodnessOfFit:
    """Pearson goodness of fit of a Poisson law with pooled classes.

    Args:
        chi_square: Pearson statistic.
        dof: ``classes - 2`` (one parameter estimated).
        p_value: Upper tail of the chi-square law.
        classes: Labels of the pooled classes as ``(first, last)`` counts;
            the last class is open above when its ``last`` is ``None``.
        observed: Observed frequency per class.
        expected: Expected frequency per class.

    References:
        [EQ-MEAS-CAL-010].

    """

    chi_square: float
    dof: int
    p_value: float
    classes: tuple[tuple[int, int | None], ...]
    observed: tuple[float, ...]
    expected: tuple[float, ...]


def poisson_goodness_of_fit(
    values: Sequence[int],
    frequencies: Sequence[int],
    *,
    min_expected: float = 5.0,
) -> PoissonGoodnessOfFit:
    """Test a Poisson law fitted by the sample mean, pooling sparse classes.

    The classes are the counts ``0, 1, ..., K - 1`` and the open class
    ``>= K`` with ``K`` the largest tabulated count; its observed frequency
    is the frequency of ``K``. Adjacent classes are merged from the lower end
    and from the upper end until each has an expected frequency of at least
    ``min_expected``.

    Args:
        values: Consecutive counts ``0 ... K``.
        frequencies: Number of regions per count.
        min_expected: Smallest allowed expected frequency per class.

    Returns:
        The statistic, degrees of freedom and p value.

    Raises:
        ValueError: If the table is not ``0 ... K`` or too few classes remain.

    References:
        [EQ-MEAS-CAL-010].

    """
    if [int(v) for v in values] != list(range(len(values))) or len(values) < 3:
        raise ValueError("values must be consecutive counts 0 ... K with K >= 2")
    m = sum(int(f) for f in frequencies)
    mean = sum(int(v) * int(f) for v, f in zip(values, frequencies, strict=True)) / m
    top = len(values) - 1
    pmf = [
        math.exp(-mean + k * math.log(mean) - math.lgamma(k + 1)) for k in range(top)
    ]
    exp_cls = [m * q for q in pmf] + [m * (1.0 - math.fsum(pmf))]
    obs_cls = [float(f) for f in frequencies]
    bounds: list[tuple[int, int | None]] = [(k, k) for k in range(top)] + [(top, None)]
    while len(exp_cls) > 2 and exp_cls[0] < min_expected:
        e0, o0, b0 = exp_cls.pop(0), obs_cls.pop(0), bounds.pop(0)
        exp_cls[0] += e0
        obs_cls[0] += o0
        bounds[0] = (b0[0], bounds[0][1])
    while len(exp_cls) > 2 and exp_cls[-1] < min_expected:
        e1, o1, b1 = exp_cls.pop(), obs_cls.pop(), bounds.pop()
        exp_cls[-1] += e1
        obs_cls[-1] += o1
        bounds[-1] = (bounds[-1][0], b1[1])
    if len(exp_cls) < 3:
        raise ValueError("too few classes remain after pooling")
    chi2 = math.fsum((o - e) ** 2 / e for o, e in zip(obs_cls, exp_cls, strict=True))
    dof = len(exp_cls) - 2
    return PoissonGoodnessOfFit(
        chi2,
        dof,
        chi_square_sf(chi2, dof),
        tuple(bounds),
        tuple(obs_cls),
        tuple(exp_cls),
    )


# ---------------------------------------------------------------------------
# A logistic regression whose ratio is the measurand
# ---------------------------------------------------------------------------


def _sigmoid(z: float) -> float:
    """Return the logistic function without overflow.

    Args:
        z: Linear predictor.

    Returns:
        ``1 / (1 + exp(-z))``.

    References:
        [EQ-MEAS-CAL-011], [REF-MCCULLAGH-NELDER-1989].

    """
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _log1pexp(z: float) -> float:
    """Return ``log(1 + exp(z))`` without overflow.

    Args:
        z: Linear predictor.

    Returns:
        The softplus of ``z``.

    References:
        [EQ-MEAS-CAL-011], [REF-MCCULLAGH-NELDER-1989].

    """
    if z > 0.0:
        return z + math.log1p(math.exp(-z))
    return math.log1p(math.exp(z))


def _logistic_loglik(z: Sequence[float], y: Sequence[int]) -> float:
    """Return the Bernoulli log-likelihood at linear predictors ``z``.

    Args:
        z: Linear predictors.
        y: Zero-one outcomes.

    Returns:
        ``sum (y z - log(1 + exp(z)))``.

    References:
        [EQ-MEAS-CAL-011], [REF-MCCULLAGH-NELDER-1989].

    """
    return math.fsum(yi * zi - _log1pexp(zi) for zi, yi in zip(z, y, strict=True))


def _logistic_newton(
    x: Sequence[float],
    y: Sequence[int],
    start: tuple[float, float],
    max_iterations: int,
) -> tuple[float, float, tuple[float, float, float], bool]:
    """Fit ``logit p = a + b x`` by damped Newton iteration.

    The step is scaled so that no linear predictor moves by more than five
    units. A data set with complete or quasi-complete separation has no
    maximum-likelihood estimate; the iteration then does not converge and the
    last iterate is returned with ``converged=False``.

    Args:
        x: Centred covariate values.
        y: Zero-one outcomes.
        start: Starting ``(a, b)``.
        max_iterations: Iteration limit.

    Returns:
        ``(a, b, (v_aa, v_ab, v_bb), converged)`` with the inverse
        information at the converged iterate; the covariance is ``nan``
        when the iteration did not converge.

    References:
        [EQ-MEAS-CAL-011], [REF-MCCULLAGH-NELDER-1989].

    """
    a, b = start
    nan = math.nan
    for _ in range(max_iterations):
        g0 = g1 = h00 = h01 = h11 = 0.0
        for xi, yi in zip(x, y, strict=True):
            p = _sigmoid(a + b * xi)
            w = p * (1.0 - p)
            r = yi - p
            g0 += r
            g1 += r * xi
            h00 += w
            h01 += w * xi
            h11 += w * xi * xi
        det = h00 * h11 - h01 * h01
        if det <= 1e-300:
            return a, b, (nan, nan, nan), False
        da = (h11 * g0 - h01 * g1) / det
        db = (h00 * g1 - h01 * g0) / det
        move = max(abs(da + db * xi) for xi in x)
        step = min(1.0, 5.0 / move) if move > 0.0 else 1.0
        a += step * da
        b += step * db
        if move < 1e-9:
            return a, b, (h11 / det, -h01 / det, h00 / det), True
    return a, b, (nan, nan, nan), False


def _chi_square_quantile_1(probability: float) -> float:
    """Return the chi-square quantile with one degree of freedom.

    Args:
        probability: Level in ``(0, 1)``.

    Returns:
        ``z_{(1 + p) / 2}^2``.

    References:
        [EQ-MEAS-CAL-011].

    """
    return _STANDARD.inv_cdf(0.5 * (1.0 + probability)) ** 2


@dataclass(frozen=True)
class ProfileRatioSet:
    """Profile-likelihood confidence set of the ratio ``-a / b``.

    Args:
        bounded: Whether the set is a bounded interval.
        level: Nominal coverage.
        critical_drop: ``chi2_{1, level} / 2``, the log-likelihood drop that
            the set tolerates.
        limit_drop: Drop at the constant-probability model, the limit as the
            ratio tends to infinity.
        max_scanned_drop: Largest drop on the scanned grid of ratios.

    References:
        [EQ-MEAS-CAL-011].

    """

    bounded: bool
    level: float
    critical_drop: float
    limit_drop: float
    max_scanned_drop: float


@dataclass(frozen=True)
class ExactRatioBootstrap:
    """Exact distribution of the ratio under the parametric bootstrap.

    Every outcome pattern of the ``n`` Bernoulli responses is refitted;
    patterns without a maximum-likelihood estimate (separation) take the
    ratio of the last damped iterate and their probability is reported.

    Args:
        values: Ratios, ascending.
        probabilities: Probability of each value (they sum to one minus
            ``undefined_probability``).
        separated_probability: Probability of patterns whose fit did not
            converge.
        undefined_probability: Probability of patterns with a singular
            information matrix (no ratio).

    References:
        [EQ-MEAS-CAL-011], [REF-EFRON-1979].

    """

    values: tuple[float, ...]
    probabilities: tuple[float, ...]
    separated_probability: float
    undefined_probability: float

    @property
    def total(self) -> float:
        """Return the probability mass carried by ``values``.

        References:
            [EQ-MEAS-CAL-011]. No other equation is evaluated.

        """
        return math.fsum(self.probabilities)

    def quantile(self, probability: float) -> float:
        """Return the smallest value whose cumulative probability reaches ``p``.

        Args:
            probability: Level in ``(0, 1)``, relative to the carried mass.

        Returns:
            The weighted quantile (the inverse of the empirical CDF).

        References:
            [EQ-MEAS-CAL-011].

        """
        target = _check_level(probability) * self.total
        acc = 0.0
        for v, w in zip(self.values, self.probabilities, strict=True):
            acc += w
            if acc >= target:
                return v
        return self.values[-1]

    def robust_sd(self) -> float:
        """Return ``1.4826 * MAD`` about the weighted median.

        Returns:
            The robust scale of the bootstrap distribution.

        References:
            [EQ-MEAS-CAL-011].

        """
        med = self.quantile(0.5)
        dev = sorted(
            (abs(v - med), w)
            for v, w in zip(self.values, self.probabilities, strict=True)
        )
        target, acc = 0.5 * self.total, 0.0
        for d, w in dev:
            acc += w
            if acc >= target:
                return 1.4826 * d
        return 1.4826 * dev[-1][0]

    def probability_between(self, lower: float, upper: float) -> float:
        """Return the probability that the ratio lies in ``[lower, upper]``.

        Args:
            lower: Lower end.
            upper: Upper end.

        Returns:
            The probability, relative to the carried mass.

        References:
            [EQ-MEAS-CAL-011].

        """
        inside = math.fsum(
            w
            for v, w in zip(self.values, self.probabilities, strict=True)
            if lower <= v <= upper
        )
        return inside / self.total


@dataclass(frozen=True)
class LogisticRatioFit:
    """Logistic regression ``logit p = a + b x`` and its ratio ``-a / b``.

    Args:
        intercept: ``a``.
        slope: ``b``.
        covariance: ``(v_aa, v_ab, v_bb)``, the inverse Fisher information.
        ratio: ``-a / b``, for example the velocity of 50 % penetration.
        u_ratio: Delta-method standard uncertainty of the ratio.
        z_slope: ``b / sqrt(v_bb)``.
        log_likelihood: Maximized log-likelihood.
        x: The covariate values.
        y: The outcomes.

    References:
        [EQ-MEAS-CAL-011], [REF-FIELLER-1954], [REF-MCCULLAGH-NELDER-1989].

    """

    intercept: float
    slope: float
    covariance: tuple[float, float, float]
    ratio: float
    u_ratio: float
    z_slope: float
    log_likelihood: float
    x: tuple[float, ...]
    y: tuple[int, ...]

    def fieller(self, level: float = 0.95) -> FiellerSet:
        """Return Fieller's set for the ratio at a normal quantile.

        A set that is not a bounded interval means that the data do not
        bound the ratio at this level; it is not a failure.

        Args:
            level: Two-sided coverage in ``(0, 1)``.

        Returns:
            The exact set.

        References:
            [EQ-MEAS-CAL-011], [EQ-MEAS-DET-003], [REF-FIELLER-1954].

        """
        t = _STANDARD.inv_cdf(0.5 * (1.0 + _check_level(level)))
        v_aa, v_ab, v_bb = self.covariance
        return fieller_set(-self.intercept, self.slope, v_aa, v_bb, -v_ab, t)

    def constant_model_log_likelihood(self) -> float:
        """Return the log-likelihood of the model with no covariate.

        Returns:
            ``k ln(k / n) + (n - k) ln(1 - k / n)`` for ``k`` events.

        References:
            [EQ-MEAS-CAL-011].

        """
        n, k = len(self.y), sum(self.y)
        if k in (0, n):
            return 0.0
        return k * math.log(k / n) + (n - k) * math.log1p(-k / n)

    def profile_drop(self, ratio: float) -> float:
        """Return the log-likelihood drop when the ratio is fixed.

        The model ``logit p = b (x - ratio)`` is maximized over ``b``.

        Args:
            ratio: Value of ``-a / b`` to fix.

        Returns:
            ``l(a, b) - max_b l(b, ratio)``, never negative.

        References:
            [EQ-MEAS-CAL-011].

        """
        v = require_finite_real(ratio, name="ratio")
        d = [xi - v for xi in self.x]
        b = 0.0
        for _ in range(200):
            g = h = 0.0
            for di, yi in zip(d, self.y, strict=True):
                p = _sigmoid(b * di)
                g += (yi - p) * di
                h += p * (1.0 - p) * di * di
            if h <= 1e-300:
                break
            db = g / h
            move = max(abs(db * di) for di in d)
            step = min(1.0, 5.0 / move) if move > 0.0 else 1.0
            b += step * db
            if move < 1e-11:
                break
        best = _logistic_loglik([b * di for di in d], self.y)
        return max(self.log_likelihood - best, 0.0)

    def profile_set(
        self,
        level: float = 0.95,
        *,
        scan: Sequence[float],
    ) -> ProfileRatioSet:
        """Decide whether the profile-likelihood set of the ratio is bounded.

        The set ``{r : drop(r) <= c}`` is unbounded exactly when the drop at
        the constant model, the limit as ``|r| -> infinity``, stays below
        ``c``. The drops on ``scan`` are reported as supporting evidence.

        Args:
            level: Nominal coverage.
            scan: Ratios at which to evaluate the drop.

        Returns:
            The decision and the numbers behind it.

        References:
            [EQ-MEAS-CAL-011].

        """
        p = _check_level(level)
        crit = 0.5 * _chi_square_quantile_1(p)
        limit = self.log_likelihood - self.constant_model_log_likelihood()
        top = max((self.profile_drop(r) for r in scan), default=0.0)
        return ProfileRatioSet(limit >= crit, p, crit, limit, top)

    def exact_bootstrap(self, *, max_points: int = 16) -> ExactRatioBootstrap:
        """Enumerate the parametric bootstrap over all outcome patterns.

        Args:
            max_points: Largest ``n`` allowed (``2**n`` patterns are fitted).

        Returns:
            The exact distribution of the refitted ratio.

        Raises:
            ValueError: If there are more than ``max_points`` observations.

        References:
            [EQ-MEAS-CAL-011], [REF-EFRON-1979].

        """
        n = len(self.x)
        if n > int(max_points):
            raise ValueError("too many observations to enumerate the bootstrap")
        c = math.fsum(self.x) / n
        xc = [xi - c for xi in self.x]
        a_c = self.intercept + self.slope * c
        probs = [_sigmoid(a_c + self.slope * xi) for xi in xc]
        pairs: list[tuple[float, float]] = []
        separated = undefined = 0.0
        for code in range(2**n):
            ys = [(code >> i) & 1 for i in range(n)]
            pr = 1.0
            for p, yi in zip(probs, ys, strict=True):
                pr *= p if yi else 1.0 - p
            if pr < 1e-300:
                continue
            a, b, _cov, ok = _logistic_newton(xc, ys, (a_c, self.slope), 60)
            if not ok:
                separated += pr
            if b == 0.0 or not math.isfinite(a) or not math.isfinite(b):
                undefined += pr
                continue
            pairs.append((c - a / b, pr))
        pairs.sort()
        return ExactRatioBootstrap(
            tuple(v for v, _ in pairs),
            tuple(w for _, w in pairs),
            separated,
            undefined,
        )


def logistic_ratio_fit(x: Sequence[float], y: Sequence[int]) -> LogisticRatioFit:
    """Fit a logistic regression and report the ratio ``-a / b``.

    Args:
        x: Covariate values (for example impact velocities).
        y: Zero-one outcomes with both values present.

    Returns:
        The fit, with the delta-method uncertainty of the ratio.

    Raises:
        ValueError: If the data are invalid or the maximum-likelihood
            estimate does not exist (separation) or the slope is zero.

    References:
        [EQ-MEAS-CAL-011], [REF-MCCULLAGH-NELDER-1989], [REF-FIELLER-1954].

    """
    xs = _reals(x, "x")
    ys = tuple(int(v) for v in y)
    if len(xs) != len(ys) or len(xs) < 3 or any(v not in (0, 1) for v in ys):
        raise ValueError("x and y must have equal length and y must be zero or one")
    if len(set(ys)) < 2:
        raise ValueError("both outcomes must occur")
    c = math.fsum(xs) / len(xs)
    xc = [xi - c for xi in xs]
    a_c, b, cov_c, ok = _logistic_newton(xc, ys, (0.0, 0.0), 100)
    if not ok or b == 0.0:
        raise ValueError("no finite maximum-likelihood estimate (separation?)")
    a = a_c - b * c
    v_cc, v_cb, v_bb = cov_c
    v_aa = v_cc + c * c * v_bb - 2.0 * c * v_cb
    v_ab = v_cb - c * v_bb
    ratio = -a / b
    var_ratio = v_aa / b**2 + a * a * v_bb / b**4 - 2.0 * a * v_ab / b**3
    ll = _logistic_loglik([a_c + b * xi for xi in xc], ys)
    return LogisticRatioFit(
        a,
        b,
        (v_aa, v_ab, v_bb),
        ratio,
        math.sqrt(var_ratio),
        b / math.sqrt(v_bb),
        ll,
        xs,
        ys,
    )


# ---------------------------------------------------------------------------
# Bootstrap of a slope statistic over resampled pairs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BootstrapSummary:
    """Summary of a pairs bootstrap.

    Args:
        estimate: The statistic on the original data.
        standard_deviation: Sample standard deviation of the replicates.
        interval: Percentile interval at ``level``.
        level: Coverage of ``interval``.
        replicates: Number of valid replicates.
        skipped: Number of resamples for which the statistic failed.

    References:
        [REF-EFRON-1979], [REF-POSSOLO-2015].

    """

    estimate: float
    standard_deviation: float
    interval: tuple[float, float]
    level: float
    replicates: int
    skipped: int


def bootstrap_pairs(
    statistic: Callable[[Sequence[float], Sequence[float]], float],
    x: Sequence[float],
    z: Sequence[float],
    *,
    replicates: int = 2000,
    level: float = 0.95,
    seed: int | RandomStream | None = 0,
) -> BootstrapSummary:
    """Resample ``(x, z)`` pairs with replacement and recompute a statistic.

    Args:
        statistic: Function of ``(x, z)`` returning a float, for example the
            slope of :func:`uncertis.measurement.deming_line`. A
            ``ValueError`` from it skips that resample.
        x: First coordinate.
        z: Second coordinate.
        replicates: Number of resamples (at least 100).
        level: Coverage of the percentile interval.
        seed: Seed or stream; ``None`` is not reproducible.

    Returns:
        The estimate, the replicate standard deviation and the interval.

    Raises:
        ValueError: If the inputs are invalid or too many resamples fail.

    References:
        [REF-EFRON-1979], [REF-POSSOLO-2015].

    """
    xs, zs = _reals(x, "x"), _reals(z, "z")
    if len(xs) != len(zs) or len(xs) < 3 or int(replicates) < 100:
        raise ValueError("equal lengths, three points and 100 replicates are required")
    p = _check_level(level)
    gen = resolve_stream(seed).generator()
    n = len(xs)
    values: list[float] = []
    skipped = 0
    for _ in range(int(replicates)):
        idx = [gen.randrange(n) for _ in range(n)]
        try:
            values.append(statistic([xs[i] for i in idx], [zs[i] for i in idx]))
        except ValueError:
            skipped += 1
    if len(values) < 2:
        raise ValueError("the statistic failed on almost every resample")
    m = math.fsum(values) / len(values)
    sd = math.sqrt(math.fsum((v - m) ** 2 for v in values) / (len(values) - 1))
    return BootstrapSummary(
        statistic(xs, zs),
        sd,
        (quantile(values, 0.5 * (1.0 - p)), quantile(values, 0.5 * (1.0 + p))),
        p,
        len(values),
        skipped,
    )


# ---------------------------------------------------------------------------
# Calibration with ratios that enter through a Student-t term
# ---------------------------------------------------------------------------


def boxplot_rule(
    values: Sequence[float], whisker: float = 1.5
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Split values by the boxplot rule with linearly interpolated quartiles.

    A value outside ``[Q1 - w IQR, Q3 + w IQR]`` is flagged. Removing values
    is part of the measurement procedure and must be recorded with the
    result; the function returns what it removed.

    Args:
        values: At least four finite values.
        whisker: Positive whisker multiplier ``w`` (1.5 by convention).

    Returns:
        ``(kept, removed)`` in the original order.

    Raises:
        ValueError: If fewer than four values or a non-positive whisker.

    References:
        [REF-POSSOLO-2015], [REF-HYNDMAN-FAN-1996].

    """
    v = _reals(values, "values")
    w = require_finite_real(whisker, name="whisker")
    if len(v) < 4 or w <= 0.0:
        raise ValueError("at least four values and a positive whisker are required")
    q1, q3 = quantile(v, 0.25), quantile(v, 0.75)
    lo, hi = q1 - w * (q3 - q1), q3 + w * (q3 - q1)
    kept = tuple(a for a in v if lo <= a <= hi)
    removed = tuple(a for a in v if not lo <= a <= hi)
    return kept, removed


@dataclass(frozen=True)
class GuentherPossoloFit:
    """Calibration ``c = b_0 + b_1 rho`` with Student-t ratio terms.

    Args:
        intercept: ``b_0``.
        slope: ``b_1``.
        true_ratios: Fitted true ratios ``rho_i``.
        objective: Minimized criterion.
        ratio_dof: Degrees of freedom ``nu`` of the ratio uncertainties.
        converged: Whether the optimizer met its tolerance.

    References:
        [EQ-MEAS-CAL-012], [REF-POSSOLO-2015].

    """

    intercept: float
    slope: float
    true_ratios: tuple[float, ...]
    objective: float
    ratio_dof: float
    converged: bool

    def amount_fraction(self, ratio: float) -> float:
        """Return ``b_0 + b_1 ratio`` for a measured ratio.

        Args:
            ratio: Measured ratio of an unknown mixture.

        Returns:
            The assigned amount fraction.

        References:
            [EQ-MEAS-CAL-012].

        """
        return self.intercept + self.slope * require_finite_real(ratio, name="ratio")


def guenther_possolo_fit(
    amounts: Sequence[float],
    u_amounts: Sequence[float],
    ratio_means: Sequence[float],
    u_ratio_means: Sequence[float],
    ratio_dof: float,
    *,
    start: GuentherPossoloFit | None = None,
) -> GuentherPossoloFit:
    """Fit the Guenther-Possolo calibration criterion by BFGS.

    The criterion is ``sum_i (c_i - b_0 - b_1 rho_i)^2 / u(c_i)^2 +
    (nu + 1) ln(1 + (r_i - rho_i)^2 / (nu u(r_i)^2))`` over ``b_0``, ``b_1``
    and the true ratios ``rho_i``: the amounts are Gaussian and the ratios
    have a Student-t error whose scale was estimated with ``nu`` degrees of
    freedom.

    Args:
        amounts: Amount fractions ``c_i`` of the standards.
        u_amounts: Their positive standard uncertainties.
        ratio_means: Mean measured ratios ``r_i``.
        u_ratio_means: Positive standard uncertainties of those means.
        ratio_dof: Degrees of freedom ``nu`` of the ratio uncertainties.
        start: Optional starting fit (used by the Monte Carlo refits).

    Returns:
        The fit.

    Raises:
        ValueError: If the inputs differ in length or are not positive.

    References:
        [EQ-MEAS-CAL-012], [REF-POSSOLO-2015].

    """
    c, uc = _reals(amounts, "amounts"), _positive(u_amounts, "u_amounts")
    r = _reals(ratio_means, "ratio_means")
    ur = _positive(u_ratio_means, "u_ratio_means")
    nu = require_finite_real(ratio_dof, name="ratio_dof")
    n = len(c)
    if not len(uc) == len(r) == len(ur) == n or n < 3 or nu <= 0.0:
        raise ValueError("equal lengths, three standards and positive dof are required")

    def objective(th: Sequence[float]) -> float:
        """Return the criterion at ``(b_0, b_1, rho_1 ... rho_n)``.

        References:
            [EQ-MEAS-CAL-012].

        """
        b0, b1 = th[0], th[1]
        return math.fsum(
            ((c[i] - b0 - b1 * th[2 + i]) / uc[i]) ** 2
            + (nu + 1.0) * math.log1p((r[i] - th[2 + i]) ** 2 / (nu * ur[i] ** 2))
            for i in range(n)
        )

    def gradient(th: Sequence[float]) -> list[float]:
        """Return the gradient of the criterion.

        References:
            [EQ-MEAS-CAL-012].

        """
        b0, b1 = th[0], th[1]
        res = [(c[i] - b0 - b1 * th[2 + i]) / uc[i] ** 2 for i in range(n)]
        g = [
            -2.0 * math.fsum(res),
            -2.0 * math.fsum(res[i] * th[2 + i] for i in range(n)),
        ]
        for i in range(n):
            d = r[i] - th[2 + i]
            g.append(
                -2.0 * b1 * res[i] - 2.0 * (nu + 1.0) * d / (nu * ur[i] ** 2 + d * d)
            )
        return g

    if start is None:
        line = ols_line(r, c)
        x0 = [line.intercept, line.slope, *r]
    else:
        x0 = [start.intercept, start.slope, *start.true_ratios]
    scale = [max(abs(x0[0]), 1.0), max(abs(x0[1]), 1.0), *[max(u, 1e-12) for u in ur]]
    res = minimize_bfgs(
        objective, x0, gradient=gradient, typical_scale=scale, gradient_tolerance=1e-7
    )
    return GuentherPossoloFit(
        res.x[0], res.x[1], tuple(res.x[2:]), res.value, nu, res.converged
    )


@dataclass(frozen=True)
class GuentherPossoloMonteCarlo:
    """Monte Carlo uncertainty of an amount assigned by a calibration.

    Args:
        calibration_sd: Standard deviation of the assigned amount from the
            calibration standards and the unknown's ratio alone.
        total_sd: The same with the stability term added.
        interval: Equal-tailed interval of the total at ``level``.
        level: Coverage of ``interval``.
        replicates: Number of simulated calibrations.

    References:
        [EQ-MEAS-CAL-012], [REF-POSSOLO-2015].

    """

    calibration_sd: float
    total_sd: float
    interval: tuple[float, float]
    level: float
    replicates: int


def guenther_possolo_monte_carlo(
    fit: GuentherPossoloFit,
    u_amounts: Sequence[float],
    u_ratio_means: Sequence[float],
    unknown_ratio: float,
    u_unknown_ratio: float,
    u_stability: float,
    *,
    replicates: int = 300,
    level: float = 0.95,
    seed: int | RandomStream | None = 0,
) -> GuentherPossoloMonteCarlo:
    """Simulate the calibration around the fitted true values.

    Each replicate perturbs every ratio uncertainty by ``sqrt(chi2_nu / nu)``,
    draws the standards' amounts from ``N(b_0 + b_1 rho_i, u(c_i)^2)`` and
    their ratios from ``N(rho_i, u*(r_i)^2)``, refits, draws the unknown's
    ratio from ``N(r, u(r)^2)`` and assigns ``b_0* + b_1* r*``. A Gaussian
    stability term is added for the total.

    Args:
        fit: The fitted calibration.
        u_amounts: Standard uncertainties of the standards' amounts.
        u_ratio_means: Standard uncertainties of the standards' mean ratios.
        unknown_ratio: Measured ratio of the unknown mixture.
        u_unknown_ratio: Its standard uncertainty.
        u_stability: Standard uncertainty for the stability of the unknown.
        replicates: Number of simulated calibrations (at least 100).
        level: Coverage of the interval.
        seed: Seed or stream; ``None`` is not reproducible.

    Returns:
        The calibration-only and total standard deviations and the interval.

    Raises:
        ValueError: If the lengths or counts are invalid.

    References:
        [EQ-MEAS-CAL-012], [REF-POSSOLO-2015].

    """
    uc = _positive(u_amounts, "u_amounts")
    ur = _positive(u_ratio_means, "u_ratio_means")
    n = len(fit.true_ratios)
    if len(uc) != n or len(ur) != n or int(replicates) < 100:
        raise ValueError("lengths must match the fit and replicates must be >= 100")
    p = _check_level(level)
    us = require_finite_real(u_stability, name="u_stability")
    gen = resolve_stream(seed).generator()
    nu = fit.ratio_dof
    cal: list[float] = []
    for _ in range(int(replicates)):
        ur_star = [u * math.sqrt(gen.gammavariate(0.5 * nu, 2.0) / nu) for u in ur]
        c_star = [
            fit.intercept + fit.slope * rho + u * gen.gauss(0.0, 1.0)
            for rho, u in zip(fit.true_ratios, uc, strict=True)
        ]
        r_star = [
            rho + u * gen.gauss(0.0, 1.0)
            for rho, u in zip(fit.true_ratios, ur_star, strict=True)
        ]
        refit = guenther_possolo_fit(c_star, uc, r_star, ur, nu, start=fit)
        r0 = unknown_ratio + u_unknown_ratio * gen.gauss(0.0, 1.0)
        cal.append(refit.amount_fraction(r0))
    total = [v + us * gen.gauss(0.0, 1.0) for v in cal]

    def spread(values: list[float]) -> float:
        """Return the sample standard deviation.

        References:
            [REF-JCGM-100-2008]. No other equation is evaluated.

        """
        m = math.fsum(values) / len(values)
        return math.sqrt(math.fsum((v - m) ** 2 for v in values) / (len(values) - 1))

    return GuentherPossoloMonteCarlo(
        spread(cal),
        spread(total),
        (quantile(total, 0.5 * (1.0 - p)), quantile(total, 0.5 * (1.0 + p))),
        p,
        len(total),
    )


# ---------------------------------------------------------------------------
# The line through the origin: least squares and a Bayesian posterior
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OriginLineFit:
    """Slope of ``Y = beta x`` by weighted least squares with propagation.

    Args:
        weighting: ``"observations"`` (weight ``n_i``, ordinary least squares
            on the individual indications) or ``"inverse-variance"``
            (weight ``1 / u^2(y_i)``).
        slope: ``beta``.
        standard_uncertainty: ``u(beta)`` by the law of propagation.
        effective_dof: Welch-Satterthwaite degrees of freedom.

    References:
        [EQ-MEAS-CAL-013], [REF-JCGM-GUM-5-2026], [REF-WELCH-1947],
        [REF-SATTERTHWAITE-1946].

    """

    weighting: str
    slope: float
    standard_uncertainty: float
    effective_dof: float

    def interval(
        self, level: float = 0.95, *, dof: float | None = None
    ) -> tuple[float, float]:
        """Return the Student-t interval ``beta -/+ t u(beta)``.

        Args:
            level: Two-sided coverage.
            dof: Degrees of freedom of the quantile; the effective degrees
                of freedom when omitted. A published interval may have used
                a rounded value, which then has to be passed here.

        Returns:
            The lower and upper end.

        References:
            [EQ-MEAS-CAL-013], [REF-WELCH-1947].

        """
        nu = self.effective_dof if dof is None else require_finite_real(dof, name="dof")
        t = student_t_quantile(0.5 * (1.0 + _check_level(level)), nu)
        return (
            self.slope - t * self.standard_uncertainty,
            self.slope + t * self.standard_uncertainty,
        )


def origin_line_fit(
    x: Sequence[float],
    mean_response: Sequence[float],
    repeat_sd: Sequence[float],
    repeats: Sequence[int],
    *,
    weighting: str = "observations",
) -> OriginLineFit:
    """Fit ``Y = beta x`` to level means with repeat standard deviations.

    The uncertainty of each mean is ``s_i / sqrt(n_i)`` with ``n_i - 1``
    degrees of freedom; ``u(beta)`` follows from the sensitivity
    coefficients ``c_i = w_i x_i / sum w x^2`` and the effective degrees of
    freedom from the Welch-Satterthwaite formula. The choice of weighting is
    part of the measurement model and is recorded in the result.

    Args:
        x: Reference values (exact).
        mean_response: Mean indication at each level.
        repeat_sd: Positive repeat standard deviations.
        repeats: Number of indications per level (at least two).
        weighting: ``"observations"`` or ``"inverse-variance"``.

    Returns:
        The slope, its standard uncertainty and effective degrees of freedom.

    Raises:
        ValueError: If the inputs are inconsistent or the weighting unknown.

    References:
        [EQ-MEAS-CAL-013], [REF-JCGM-GUM-5-2026], [REF-WELCH-1947],
        [REF-SATTERTHWAITE-1946].

    """
    xs, ys = _reals(x, "x"), _reals(mean_response, "mean_response")
    sd = _positive(repeat_sd, "repeat_sd")
    ns = [int(k) for k in repeats]
    if not len(xs) == len(ys) == len(sd) == len(ns) or len(xs) < 2 or min(ns) < 2:
        raise ValueError("equal lengths, two levels and two repeats each are required")
    u = [s / math.sqrt(k) for s, k in zip(sd, ns, strict=True)]
    if weighting == "observations":
        w = [float(k) for k in ns]
    elif weighting == "inverse-variance":
        w = [1.0 / (a * a) for a in u]
    else:
        raise ValueError("weighting must be 'observations' or 'inverse-variance'")
    sxx = math.fsum(wi * a * a for wi, a in zip(w, xs, strict=True))
    beta = math.fsum(wi * a * b for wi, a, b in zip(w, xs, ys, strict=True)) / sxx
    coef = [wi * a / sxx for wi, a in zip(w, xs, strict=True)]
    var = math.fsum((ci * ui) ** 2 for ci, ui in zip(coef, u, strict=True))
    denom = math.fsum(
        (ci * ui) ** 4 / (k - 1) for ci, ui, k in zip(coef, u, ns, strict=True)
    )
    return OriginLineFit(weighting, beta, math.sqrt(var), var * var / denom)


@dataclass(frozen=True)
class ScalarPosterior:
    """Summary of a one-dimensional posterior computed by quadrature.

    Args:
        mean: Posterior mean.
        sd: Posterior standard deviation.
        interval: Equal-tailed credible interval.
        level: Credibility of ``interval``.

    References:
        [EQ-MEAS-CAL-014], [REF-JCGM-GUM-5-2026].

    """

    mean: float
    sd: float
    interval: tuple[float, float]
    level: float


def origin_line_posterior(
    x: Sequence[float],
    mean_response: Sequence[float],
    repeat_sd: Sequence[float],
    repeats: Sequence[int],
    *,
    prior_mean: float,
    prior_sd: float,
    variance_prior_shape: float | None = None,
    variance_prior_scale_factor: float = 2.0,
    level: float = 0.95,
) -> ScalarPosterior:
    """Return the marginal posterior of the slope of ``Y = beta x``.

    Each level ``i`` has indications ``N(beta x_i, sigma_i^2)``. With an
    inverse-gamma prior ``(a, b_i)`` on ``sigma_i^2``, integrating
    ``sigma_i^2`` out gives the posterior of ``beta`` proportional to
    ``prior(beta) prod_i (b_i + Q_i / 2)^-(a + n_i / 2)`` with
    ``Q_i = (n_i - 1) s_i^2 + n_i (ybar_i - beta x_i)^2``. Without a variance
    prior the prior ``1 / sigma_i^2`` gives ``prod_i Q_i^(-n_i / 2)``. The
    one-dimensional integrals are done by adaptive quadrature.

    Args:
        x: Reference values.
        mean_response: Mean indication per level.
        repeat_sd: Positive repeat standard deviations.
        repeats: Indications per level (at least two).
        prior_mean: Mean of the normal prior of ``beta``.
        prior_sd: Positive standard deviation of that prior.
        variance_prior_shape: Shape ``a`` of the inverse-gamma prior on the
            variances, or ``None`` for the non-informative prior.
        variance_prior_scale_factor: ``b_i = factor * s_i^2``. Taking the
            prior scale from the observed data double counts them; the
            argument exists to reproduce a published illustration.
        level: Credibility of the interval.

    Returns:
        Mean, standard deviation and equal-tailed interval.

    Raises:
        ValueError: If the inputs are inconsistent or the posterior is not
            contained in the integration window.

    References:
        [EQ-MEAS-CAL-014], [REF-JCGM-GUM-5-2026].

    """
    xs, ys = _reals(x, "x"), _reals(mean_response, "mean_response")
    sd = _positive(repeat_sd, "repeat_sd")
    ns = [int(k) for k in repeats]
    m0 = require_finite_real(prior_mean, name="prior_mean")
    s0 = require_finite_real(prior_sd, name="prior_sd")
    p = _check_level(level)
    if not len(xs) == len(ys) == len(sd) == len(ns) or min(ns) < 2 or s0 <= 0.0:
        raise ValueError("inconsistent inputs")
    shape = None if variance_prior_shape is None else float(variance_prior_shape)

    def log_density(beta: float) -> float:
        """Return the unnormalised log posterior of ``beta``.

        References:
            [EQ-MEAS-CAL-014].

        """
        total = -0.5 * ((beta - m0) / s0) ** 2
        for xi, yi, si, k in zip(xs, ys, sd, ns, strict=True):
            q = (k - 1) * si * si + k * (yi - beta * xi) ** 2
            if shape is None:
                total -= 0.5 * k * math.log(q)
            else:
                b = variance_prior_scale_factor * si * si
                total -= (shape + 0.5 * k) * math.log(b + 0.5 * q)
        return total

    centre = origin_line_fit(xs, ys, sd, ns, weighting="inverse-variance")
    half = 40.0 * centre.standard_uncertainty
    lo, hi = centre.slope - half, centre.slope + half
    ref = log_density(centre.slope)

    def f(beta: float) -> float:
        """Return the unnormalised posterior density relative to the mode.

        References:
            [EQ-MEAS-CAL-014].

        """
        return math.exp(log_density(beta) - ref)

    if f(lo) > 1e-10 or f(hi) > 1e-10:
        raise ValueError("the posterior is not contained in the integration window")

    def mass(a: float, b: float) -> float:
        """Integrate the unnormalised density over ``[a, b]``.

        References:
            [EQ-MEAS-CAL-014].

        """
        return integrate(f, a, b, abs_tol=1e-16, rel_tol=1e-12).value

    z = mass(lo, hi)
    mean = integrate(lambda b: b * f(b), lo, hi, abs_tol=1e-16, rel_tol=1e-12).value / z
    var = (
        integrate(
            lambda b: (b - mean) ** 2 * f(b), lo, hi, abs_tol=1e-16, rel_tol=1e-12
        ).value
        / z
    )

    def cdf_gap(target: float) -> Callable[[float], float]:
        """Return ``t -> CDF(t) - target``.

        References:
            [EQ-MEAS-CAL-014].

        """
        return lambda t: (mass(lo, t) / z if t > lo else 0.0) - target

    left = brent_root(cdf_gap(0.5 * (1.0 - p)), lo, hi, tolerance=1e-14).root
    right = brent_root(cdf_gap(0.5 * (1.0 + p)), lo, hi, tolerance=1e-14).root
    return ScalarPosterior(mean, math.sqrt(var), (left, right), p)
