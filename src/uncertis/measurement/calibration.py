"""Straight-line calibration with uncertain references, and its inversion.

The observation model is fitted in the physical direction, indication
``z`` as a function of the reference value ``x``: ``z = a x + b`` with
slope ``a`` and intercept ``b``. Three fits form a ladder:

* :func:`ols_line`: exact references, independent equal-variance
  indications; the residual scale is estimated.
* :func:`deming_line`: errors in both coordinates with a known ratio
  ``lambda = sigma_z^2 / sigma_x^2`` [EQ-MEAS-CAL-002]; the conjugate form is
  used when ``lambda Sxx`` dominates, and ``lambda = inf`` is the OLS limit.
* :func:`york_line`: per-point standard uncertainties of both coordinates
  and their correlation, by the unified equations of York et al. (2004)
  [EQ-MEAS-CAL-003]. Two standard-error conventions are in use, so the
  result carries both: the York values and the values multiplied by
  ``sqrt(S / (n - 2))`` with ``S`` the minimised objective.

:func:`inverse_prediction` inverts the fitted line for a new indication,
``x = (z - b) / a`` [EQ-MEAS-CAL-004], propagates the coefficient covariance
and the indication uncertainty through :class:`uncertis.uq.UncertaintyBudget`
and, on request, compares the first-order result with Monte Carlo so that
curvature in ``1 / a`` is reported rather than hidden.

References:
    [REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004], [REF-YORK-1966],
    [REF-WILLIAMSON-1968], [REF-CANTRELL-2008],
    [REF-JCGM-100-2008, Section H.3], [REF-JCGM-200-2012, entry 2.39].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis.foundations import RandomStream, require_finite_real, resolve_stream
from uncertis.uq import BudgetEntry, UncertaintyBudget


def _vector(values: Sequence[float], name: str) -> tuple[float, ...]:
    """Return a tuple of finite reals.

    Args:
        values: Sequence of numbers.
        name: Name used in error messages.

    Returns:
        The values as floats.

    References:
        [REF-JCGM-100-2008, Section H.3]. No mathematical equation is
        evaluated.

    """
    return tuple(require_finite_real(v, name=name) for v in values)


def _pairs(
    x: Sequence[float], z: Sequence[float]
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Validate paired coordinates.

    Args:
        x: Reference values.
        z: Indications.

    Returns:
        Both as tuples of floats.

    Raises:
        ValueError: If lengths differ, fewer than three points are given,
            or all reference values are equal.

    References:
        [REF-JCGM-100-2008, Section H.3]. No mathematical equation is
        evaluated.

    """
    xs, zs = _vector(x, "x"), _vector(z, "z")
    if len(xs) != len(zs):
        raise ValueError("x and z must have the same length")
    if len(xs) < 3:
        raise ValueError("a straight-line calibration needs at least three points")
    if max(xs) == min(xs):
        raise ValueError("reference values must not all be equal")
    return xs, zs


def _moments(
    xs: Sequence[float], zs: Sequence[float]
) -> tuple[float, float, float, float, float]:
    """Return means and centred sums of squares and cross-products.

    Args:
        xs: Reference values.
        zs: Indications.

    Returns:
        ``(mean_x, mean_z, Sxx, Szz, Sxz)``.

    References:
        [REF-CANTRELL-2008]. No mathematical equation is evaluated.

    """
    n = len(xs)
    mx, mz = math.fsum(xs) / n, math.fsum(zs) / n
    sxx = math.fsum((v - mx) ** 2 for v in xs)
    szz = math.fsum((v - mz) ** 2 for v in zs)
    sxz = math.fsum((a - mx) * (b - mz) for a, b in zip(xs, zs, strict=True))
    return mx, mz, sxx, szz, sxz


@dataclass(frozen=True)
class StraightLineFit:
    """A fitted calibration line ``z = slope * x + intercept``.

    Args:
        method: ``"ols"``, ``"deming"`` or ``"york"``.
        slope: Fitted slope ``a``.
        intercept: Fitted intercept ``b``.
        covariance: Covariance of ``(slope, intercept)`` under
            ``standard_error_convention``, or ``None`` when the method gives
            no standard errors.
        standard_error_convention: ``"residual-scale"`` (OLS: estimated
            residual variance), ``"york"`` (stated uncertainties taken as
            known) or ``"none"``.
        objective: Minimised objective (residual sum of squares for OLS and
            Deming, the weighted ``S`` for York).
        dof: Residual degrees of freedom ``n - 2``.
        scaled_covariance: York only: ``covariance * S / (n - 2)``, the
            convention printed by Cantrell (2008, Table 2).
        iterations: Iterations used (zero for closed forms).
        converged: Whether the iteration met its tolerance.
        n: Number of points.

    References:
        [REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004], [REF-CANTRELL-2008]. No mathematical
        equation is evaluated.

    """

    method: str
    slope: float
    intercept: float
    covariance: tuple[tuple[float, float], tuple[float, float]] | None
    standard_error_convention: str
    objective: float
    dof: int
    scaled_covariance: tuple[tuple[float, float], tuple[float, float]] | None = None
    iterations: int = 0
    converged: bool = True
    n: int = 0

    @property
    def u_slope(self) -> float | None:
        """Return the standard uncertainty of the slope, if available.

        References:
            [REF-JCGM-100-2008, Section H.3]. No mathematical equation is
            evaluated.

        """
        return None if self.covariance is None else math.sqrt(self.covariance[0][0])

    @property
    def u_intercept(self) -> float | None:
        """Return the standard uncertainty of the intercept, if available.

        References:
            [REF-JCGM-100-2008, Section H.3]. No mathematical equation is
            evaluated.

        """
        return None if self.covariance is None else math.sqrt(self.covariance[1][1])

    @property
    def reduced_chi_square(self) -> float:
        """Return ``objective / (n - 2)``.

        References:
            [REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004]. No mathematical equation
            is evaluated.

        """
        return self.objective / self.dof

    def predict(self, x: float) -> float:
        """Return the fitted indication at a reference value.

        Args:
            x: Finite reference value.

        Returns:
            ``slope * x + intercept``.

        References:
            [EQ-MEAS-CAL-001], [REF-JCGM-100-2008, Section H.3].

        """
        return self.slope * require_finite_real(x, name="x") + self.intercept


def ols_line(x: Sequence[float], z: Sequence[float]) -> StraightLineFit:
    """Fit ``z = a x + b`` by ordinary least squares with exact references.

    Centred sums are used instead of the raw normal equations. The
    covariance uses the residual variance estimate ``s^2 = RSS / (n - 2)``:
    ``var(a) = s^2 / Sxx`` and ``var(b) = s^2 (1/n + mean_x^2 / Sxx)``
    [EQ-MEAS-CAL-001].

    Args:
        x: Reference values (at least three, not all equal).
        z: Indications.

    Returns:
        The fit with ``standard_error_convention="residual-scale"``.

    Raises:
        ValueError: If the data are invalid.

    References:
        [EQ-MEAS-CAL-001], [REF-JCGM-100-2008, Section H.3].

    """
    xs, zs = _pairs(x, z)
    n = len(xs)
    mx, mz, sxx, _szz, sxz = _moments(xs, zs)
    a = sxz / sxx
    b = mz - a * mx
    rss = math.fsum((zi - a * xi - b) ** 2 for xi, zi in zip(xs, zs, strict=True))
    s2 = rss / (n - 2)
    va = s2 / sxx
    cov_ab = -mx * va
    vb = s2 / n + mx * mx * va
    return StraightLineFit(
        "ols", a, b, ((va, cov_ab), (cov_ab, vb)), "residual-scale", rss, n - 2, n=n
    )


def deming_slope(sxx: float, szz: float, sxz: float, variance_ratio: float) -> float:
    """Return the Deming slope from centred sums.

    ``a = (Szz - lam Sxx + sqrt((Szz - lam Sxx)^2 + 4 lam Sxz^2)) / (2 Sxz)``;
    when ``Szz - lam Sxx < 0`` the algebraically equal conjugate form
    ``2 lam Sxz / (sqrt(...) - (Szz - lam Sxx))`` avoids cancellation, and
    ``lam = inf`` returns the OLS slope ``Sxz / Sxx`` [EQ-MEAS-CAL-002].

    Args:
        sxx: Centred sum of squares of the references (positive).
        szz: Centred sum of squares of the indications.
        sxz: Centred cross-product (non-zero).
        variance_ratio: ``lam = sigma_z^2 / sigma_x^2``, positive or
            ``math.inf``.

    Returns:
        The slope.

    Raises:
        ValueError: If ``sxz`` is zero (the slope is not identified) or the
            ratio is not positive.

    References:
        [EQ-MEAS-CAL-002], [REF-CANTRELL-2008].

    """
    lam = float(variance_ratio)
    if math.isnan(lam) or lam <= 0.0:
        raise ValueError("variance_ratio must be positive")
    if sxz == 0.0:
        raise ValueError("zero cross-product: the Deming slope is not identified")
    if math.isinf(lam):
        return sxz / sxx
    d = szz - lam * sxx
    root = math.sqrt(d * d + 4.0 * lam * sxz * sxz)
    if d >= 0.0:
        return (d + root) / (2.0 * sxz)
    return 2.0 * lam * sxz / (root - d)


def deming_line(
    x: Sequence[float], z: Sequence[float], variance_ratio: float
) -> StraightLineFit:
    """Fit ``z = a x + b`` by Deming regression with a known variance ratio.

    The ratio must come from independent repeats or prior knowledge; an
    arbitrary ratio is a model choice that changes the slope. No standard
    errors are returned (``covariance=None``); use :func:`york_line` with
    stated uncertainties when a covariance is needed.

    Args:
        x: Reference values.
        z: Indications.
        variance_ratio: ``sigma_z^2 / sigma_x^2``, positive or ``math.inf``
            (exact references, the OLS limit).

    Returns:
        The fit; ``objective`` is the residual sum of squares of ``z``.

    Raises:
        ValueError: If the data are invalid or the slope is not identified.

    References:
        [EQ-MEAS-CAL-002], [REF-CANTRELL-2008].

    """
    xs, zs = _pairs(x, z)
    mx, mz, sxx, szz, sxz = _moments(xs, zs)
    a = deming_slope(sxx, szz, sxz, variance_ratio)
    b = mz - a * mx
    rss = math.fsum((zi - a * xi - b) ** 2 for xi, zi in zip(xs, zs, strict=True))
    return StraightLineFit("deming", a, b, None, "none", rss, len(xs) - 2, n=len(xs))


def york_line(
    x: Sequence[float],
    z: Sequence[float],
    u_x: Sequence[float],
    u_z: Sequence[float],
    correlation: Sequence[float] | float = 0.0,
    *,
    tolerance: float = 1e-15,
    max_iterations: int = 200,
) -> StraightLineFit:
    """Fit ``z = a x + b`` by York regression with per-point uncertainties.

    Iterates the unified equations of York et al. (2004) [EQ-MEAS-CAL-003]:
    ``W_i = 1 / (u_z,i^2 + a^2 u_x,i^2 - 2 a r_i u_x,i u_z,i)``, weighted
    centres, ``beta_i = W_i (U_i u_z,i^2 + a V_i u_x,i^2 - (a U_i + V_i) r_i
    u_x,i u_z,i)`` and ``a = sum W beta V / sum W beta U``. Standard errors
    are ``var(a) = 1 / sum W u_i^2`` and ``var(b) = 1 / sum W + xbar^2
    var(a)`` on the adjusted points. The result also carries them scaled by
    ``S / (n - 2)``.

    A zero ``u_x`` everywhere reduces the fit to weighted least squares with
    known variances. Correlations between different points are not
    supported by this per-point method.

    Args:
        x: Reference values.
        z: Indications.
        u_x: Non-negative standard uncertainties of the references.
        u_z: Non-negative standard uncertainties of the indications.
        correlation: Per-point correlation of the two errors, in ``[-1, 1]``,
            as one number or a sequence.
        tolerance: Relative change of the slope that stops the iteration.
        max_iterations: Iteration limit.

    Returns:
        The fit with ``standard_error_convention="york"``; ``converged`` is
        false if the limit was reached.

    Raises:
        ValueError: If lengths differ, an uncertainty is negative, a weight
            is undefined, or a correlation is out of range.

    References:
        [EQ-MEAS-CAL-003], [REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004],
        [REF-WILLIAMSON-1968], [REF-YORK-1966], [REF-CANTRELL-2008].

    """
    xs, zs = _pairs(x, z)
    n = len(xs)
    ux, uz = _vector(u_x, "u_x"), _vector(u_z, "u_z")
    if len(ux) != n or len(uz) != n:
        raise ValueError("one u_x and one u_z per point are required")
    if any(v < 0.0 for v in ux + uz):
        raise ValueError("standard uncertainties must be non-negative")
    if isinstance(correlation, int | float):
        r = (require_finite_real(correlation, name="correlation"),) * n
    else:
        r = _vector(correlation, "correlation")
    if len(r) != n or any(abs(v) > 1.0 for v in r):
        raise ValueError("correlations must be one per point and within [-1, 1]")

    def weights(a: float) -> list[float]:
        """Return ``W_i`` for slope ``a``.

        Args:
            a: Current slope.

        Returns:
            The weights.

        Raises:
            ValueError: If a combined variance is not positive.

        References:
            [EQ-MEAS-CAL-003]. No other equation is evaluated.

        """
        out = []
        for i in range(n):
            v = uz[i] ** 2 + a * a * ux[i] ** 2 - 2.0 * a * r[i] * ux[i] * uz[i]
            if v <= 0.0:
                raise ValueError(
                    "a point has zero combined variance; weights are undefined"
                )
            out.append(1.0 / v)
        return out

    a = ols_line(xs, zs).slope
    converged = False
    iterations = 0
    for step in range(1, max_iterations + 1):
        iterations = step
        w = weights(a)
        sw = math.fsum(w)
        xbar = math.fsum(wi * xi for wi, xi in zip(w, xs, strict=True)) / sw
        zbar = math.fsum(wi * zi for wi, zi in zip(w, zs, strict=True)) / sw
        u = [xi - xbar for xi in xs]
        v = [zi - zbar for zi in zs]
        beta = [
            w[i]
            * (
                u[i] * uz[i] ** 2
                + a * v[i] * ux[i] ** 2
                - (a * u[i] + v[i]) * r[i] * ux[i] * uz[i]
            )
            for i in range(n)
        ]
        new = math.fsum(w[i] * beta[i] * v[i] for i in range(n)) / math.fsum(
            w[i] * beta[i] * u[i] for i in range(n)
        )
        done = abs(new - a) <= tolerance * max(1.0, abs(new))
        a = new
        if done:
            converged = True
            break
    w = weights(a)
    sw = math.fsum(w)
    xbar = math.fsum(wi * xi for wi, xi in zip(w, xs, strict=True)) / sw
    zbar = math.fsum(wi * zi for wi, zi in zip(w, zs, strict=True)) / sw
    b = zbar - a * xbar
    u = [xi - xbar for xi in xs]
    v = [zi - zbar for zi in zs]
    beta = [
        w[i]
        * (
            u[i] * uz[i] ** 2
            + a * v[i] * ux[i] ** 2
            - (a * u[i] + v[i]) * r[i] * ux[i] * uz[i]
        )
        for i in range(n)
    ]
    adjusted = [xbar + bi for bi in beta]
    xm = math.fsum(wi * xi for wi, xi in zip(w, adjusted, strict=True)) / sw
    va = 1.0 / math.fsum(
        wi * (xi - xm) ** 2 for wi, xi in zip(w, adjusted, strict=True)
    )
    vb = 1.0 / sw + xm * xm * va
    cab = -xm * va
    s = math.fsum(
        wi * (zi - a * xi - b) ** 2 for wi, xi, zi in zip(w, xs, zs, strict=True)
    )
    k = s / (n - 2)
    return StraightLineFit(
        "york",
        a,
        b,
        ((va, cab), (cab, vb)),
        "york",
        s,
        n - 2,
        scaled_covariance=((va * k, cab * k), (cab * k, vb * k)),
        iterations=iterations,
        converged=converged,
        n=n,
    )


@dataclass(frozen=True)
class InversePrediction:
    """Result of inverting a calibration line for a new indication.

    Args:
        x: Point estimate ``(z - b) / a``.
        u_first_order: First-order standard uncertainty from the budget.
        gradient: ``(dx/dz, dx/db, dx/da) = (1/a, -1/a, -(z - b)/a^2)``.
        budget: The :class:`~uncertis.uq.UncertaintyBudget` with entries
            ``z``, ``intercept`` and ``slope`` and their correlation.
        u_monte_carlo: Standard deviation of ``x`` from Monte Carlo with
            jointly Gaussian ``(a, b)`` and independent Gaussian ``z``, or
            ``None`` when not requested.
        monte_carlo_standard_error: Approximate standard error of
            ``u_monte_carlo``, ``u / sqrt(2 (M - 1))``.
        relative_gap: ``u_monte_carlo / u_first_order - 1``; a gap larger
            than a few standard errors means the first-order result is not
            adequate at this size.
        draws: Number of Monte Carlo draws (zero if none).

    References:
        [EQ-MEAS-CAL-004], [REF-JCGM-100-2008, Section 5.1.2],
        [REF-JCGM-101-2008]. No other equation is evaluated.

    """

    x: float
    u_first_order: float
    gradient: tuple[float, float, float]
    budget: UncertaintyBudget
    u_monte_carlo: float | None = None
    monte_carlo_standard_error: float | None = None
    relative_gap: float | None = None
    draws: int = 0


def inverse_prediction(
    slope: float,
    intercept: float,
    covariance: Sequence[Sequence[float]],
    z: float,
    u_z: float,
    *,
    monte_carlo_draws: int = 0,
    seed: int | RandomStream | None = None,
) -> InversePrediction:
    """Invert ``z = a x + b`` for a new indication with first-order uncertainty.

    The new indication is taken as independent of the fitted coefficients.
    Its uncertainty, the coefficient variances and their covariance enter an
    :class:`~uncertis.uq.UncertaintyBudget` [EQ-UQ-BUDGET-001]. Curvature in
    ``1 / a`` makes the first-order result low when ``u(a) / a`` is not
    small; ``monte_carlo_draws > 0`` measures that gap.

    Args:
        slope: Fitted slope ``a`` (non-zero).
        intercept: Fitted intercept ``b``.
        covariance: 2 by 2 covariance of ``(slope, intercept)``.
        z: New indication.
        u_z: Non-negative standard uncertainty of ``z``.
        monte_carlo_draws: Number of Monte Carlo draws (0 for none; at
            least 1000 otherwise).
        seed: Seed of the Monte Carlo draws; required when draws are
            requested.

    Returns:
        The inverse prediction.

    Raises:
        ValueError: If the slope is zero, the covariance is not a valid 2 by
            2 covariance, or the Monte Carlo request is invalid.

    References:
        [EQ-MEAS-CAL-004], [EQ-UQ-BUDGET-001], [REF-JCGM-100-2008, Section 5.1.2],
        [REF-JCGM-101-2008].

    """
    a = require_finite_real(slope, name="slope")
    b = require_finite_real(intercept, name="intercept")
    zz = require_finite_real(z, name="z")
    uz = require_finite_real(u_z, name="u_z")
    if a == 0.0:
        raise ValueError("a zero slope cannot be inverted")
    if uz < 0.0:
        raise ValueError("u_z must be non-negative")
    rows = [
        tuple(require_finite_real(v, name="covariance") for v in row)
        for row in covariance
    ]
    if len(rows) != 2 or any(len(row) != 2 for row in rows):
        raise ValueError("covariance must be 2 by 2 in (slope, intercept) order")
    vaa, vab, vba, vbb = rows[0][0], rows[0][1], rows[1][0], rows[1][1]
    if abs(vab - vba) > 1e-12 * max(1.0, abs(vab)) or vaa < 0.0 or vbb < 0.0:
        raise ValueError("covariance must be symmetric with non-negative variances")
    if vab * vab > vaa * vbb * (1.0 + 1e-12):
        raise ValueError("covariance is not positive semidefinite")
    x = (zz - b) / a
    grad = (1.0 / a, -1.0 / a, -(zz - b) / (a * a))
    ua, ub = math.sqrt(vaa), math.sqrt(vbb)
    rho = 0.0 if ua == 0.0 or ub == 0.0 else vab / (ua * ub)
    budget = UncertaintyBudget(
        (
            BudgetEntry("z", uz, grad[0], evaluation="A", source="new indication"),
            BudgetEntry("intercept", ub, grad[1], source="calibration fit"),
            BudgetEntry("slope", ua, grad[2], source="calibration fit"),
        ),
        None if rho == 0.0 else ((1.0, 0.0, 0.0), (0.0, 1.0, rho), (0.0, rho, 1.0)),
    )
    u1 = budget.combined_standard_uncertainty()
    if monte_carlo_draws == 0:
        return InversePrediction(x, u1, grad, budget)
    if isinstance(monte_carlo_draws, bool) or not isinstance(monte_carlo_draws, int):
        raise TypeError("monte_carlo_draws must be an integer")
    if monte_carlo_draws < 1000:
        raise ValueError("monte_carlo_draws must be 0 or at least 1000")
    if seed is None:
        raise ValueError("a seed is required for a reproducible Monte Carlo check")
    rng = resolve_stream(seed).child("inverse-prediction").generator()
    l11 = ua
    l21 = 0.0 if ua == 0.0 else vab / ua
    l22 = math.sqrt(max(vbb - l21 * l21, 0.0))
    m = monte_carlo_draws
    values = []
    for _ in range(m):
        e1, e2 = rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)
        aa = a + l11 * e1
        bb = b + l21 * e1 + l22 * e2
        values.append((zz + uz * rng.gauss(0.0, 1.0) - bb) / aa)
    mean = math.fsum(values) / m
    umc = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (m - 1))
    return InversePrediction(
        x,
        u1,
        grad,
        budget,
        u_monte_carlo=umc,
        monte_carlo_standard_error=umc / math.sqrt(2.0 * (m - 1)),
        relative_gap=umc / u1 - 1.0 if u1 > 0.0 else None,
        draws=m,
    )
