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

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, require_finite_real, resolve_stream
from uncertis.core._checks import finite_entries
from uncertis.core.random_streams import check_seed
from uncertis.uq import BudgetEntry, UncertaintyBudget


@_source("REF-JCGM-100-2008", where="Section H.3", relation="background")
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


@_source("REF-JCGM-100-2008", where="Section H.3", relation="background")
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


_ORDINARY_SCALE_LOW = 1e-50
_ORDINARY_SCALE_HIGH = 1e50
_SMALLEST_NORMAL = 2.2250738585072014e-308
_SLOPE_FLOOR = 1e-8
_CANCELLATION_FLOOR = 2.0**-40


class _CoefficientCancellation(ValueError):
    """The coefficient terms of an inverse prediction cancel beyond resolution.

    References:
        [EQ-MEAS-CAL-004]. No mathematical equation is evaluated.

    """


@_source("REF-GOLUB-VANLOAN-2013", where="Section 5.3", relation="background")
def _power_of_two_exponent(values: Sequence[float]) -> int:
    """Return the binary exponent that brings the peak magnitude to ``[0.5, 1)``.

    The exponent is ``0`` when the peak lies in an ordinary range (``1e-50``
    to ``1e50``) or when every value is zero, so ordinary data are not
    rescaled at all. The range leaves room for the fourth powers that the
    quadratic forms of the routines below reach.

    Args:
        values: Real numbers of one physical unit.

    Returns:
        The exponent ``e`` such that ``values * 2**-e`` has peak in
        ``[0.5, 1)``, or zero.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 5.3]. No equation is evaluated.

    """
    peak = max((abs(v) for v in values), default=0.0)
    if peak == 0.0 or _ORDINARY_SCALE_LOW <= peak <= _ORDINARY_SCALE_HIGH:
        return 0
    return math.frexp(peak)[1]


@_source("REF-GOLUB-VANLOAN-2013", where="Section 5.3", relation="background")
def _scale_values(values: Sequence[float], exponent: int) -> tuple[float, ...]:
    """Multiply by ``2**-exponent``; the rescaling is exact.

    Args:
        values: Real numbers.
        exponent: Binary exponent from :func:`_power_of_two_exponent`.

    Returns:
        The rescaled values (the same numbers when the exponent is zero).

    References:
        [REF-GOLUB-VANLOAN-2013, Section 5.3]. No equation is evaluated.

    """
    if exponent == 0:
        return tuple(values)
    return tuple(math.ldexp(v, -exponent) for v in values)


@_source("REF-GOLUB-VANLOAN-2013", where="Section 5.3", relation="background")
def _unscale(
    value: float, exponent: int, name: str, *, location: bool = False
) -> float:
    """Return ``value * 2**exponent`` or refuse a result that is not representable.

    Args:
        value: Quantity computed on rescaled data.
        exponent: Binary exponent to apply.
        name: Name of the quantity, used in the error message.
        location: ``True`` for a position that is added to another one, for
            which underflow to a small number is harmless.

    Returns:
        The quantity in the original unit.

    Raises:
        ValueError: If the result overflows, or (not for a location)
            underflows to zero or to a subnormal number.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 5.3]. No equation is evaluated.

    """
    if exponent == 0 or value == 0.0:
        return value
    try:
        out = math.ldexp(value, exponent)
    except OverflowError:
        out = math.inf
    if not math.isfinite(out) or (not location and abs(out) < _SMALLEST_NORMAL):
        raise ValueError(
            f"{name} is not representable in double precision at the scale of the data"
        )
    return out


@_source("REF-JCGM-100-2008", where="Section H.3", relation="background")
def _representable(value: float, name: str, *, positive: bool = False) -> float:
    """Return ``value`` if it is finite (and a normal positive number if asked).

    Args:
        value: Computed quantity.
        name: Name used in the error message.
        positive: Require a positive normal number (a variance).

    Returns:
        The same value.

    Raises:
        ValueError: If the value overflowed, or a variance underflowed.

    References:
        [REF-JCGM-100-2008, Section H.3]. No equation is evaluated.

    """
    if not math.isfinite(value) or (positive and value < _SMALLEST_NORMAL):
        raise ValueError(
            f"{name} is not representable in double precision at the scale of the data"
        )
    return value


@_source("REF-CANTRELL-2008", where=None, relation="background")
def _offset_split(values: Sequence[float]) -> tuple[float, tuple[float, ...]]:
    """Split values into a correctly rounded mean and the differences from it.

    The differences of nearby doubles are exact, so ``values[i] = c + d[i]``
    holds exactly when the values lie within a factor of two of their mean;
    in general each difference is correctly rounded. Working with ``d`` removes
    an offset common to all values before any square is formed.

    Args:
        values: Real numbers.

    Returns:
        ``(c, d)`` with ``c = fsum(values) / n``.

    References:
        [REF-CANTRELL-2008]. No equation is evaluated.

    """
    c = math.fsum(values) / len(values)
    return c, tuple(v - c for v in values)


@_source("REF-CANTRELL-2008", where=None, relation="background")
def _centred(values: Sequence[float]) -> tuple[float, tuple[float, ...]]:
    """Return the correctly rounded mean and the deviations from the exact mean.

    The rounded mean ``c`` differs from the exact mean by ``m``, which is
    evaluated exactly as ``fsum(values - c) / n``; removing ``m`` as well gives
    deviations that sum to zero up to rounding of the deviations themselves.
    When ``c`` is the exact mean the deviations are the plain differences
    ``values - c``.

    Args:
        values: Real numbers.

    Returns:
        ``(mean, deviations)`` with ``mean = fsum(values) / n``.

    References:
        [REF-CANTRELL-2008]. No equation is evaluated.

    """
    c, d = _offset_split(values)
    m = _mean_residue(values, c)
    return c, tuple(v - m for v in d)


@_source("REF-CANTRELL-2008", where=None, relation="background")
def _mean_residue(values: Sequence[float], c: float) -> float:
    """Return the exact mean of ``values`` minus the rounded mean ``c``.

    Args:
        values: Real numbers.
        c: The correctly rounded mean from :func:`_offset_split`.

    Returns:
        ``fsum(values - c) / n``, the amount by which ``c`` misses the exact mean.

    References:
        [REF-CANTRELL-2008]. No equation is evaluated.

    """
    return math.fsum((*values, *([-c] * len(values)))) / len(values)


@_source("REF-CANTRELL-2008", where=None, relation="background")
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
    mx, mz, sxx, szz, sxz, _u, _v = _centred_moments(xs, zs)
    return mx, mz, sxx, szz, sxz


@_source("REF-CANTRELL-2008", where=None, relation="background")
def _centred_moments(
    xs: Sequence[float], zs: Sequence[float]
) -> tuple[float, float, float, float, float, tuple[float, ...], tuple[float, ...]]:
    """Return means, centred sums and the deviations themselves.

    Args:
        xs: Reference values.
        zs: Indications.

    Returns:
        ``(mean_x, mean_z, Sxx, Szz, Sxz, deviations_x, deviations_z)``; the
        sums are formed from deviations of the exact means, so an offset of
        the references does not cost digits.

    References:
        [REF-CANTRELL-2008]. No mathematical equation is evaluated.

    """
    mx, u = _centred(xs)
    mz, v = _centred(zs)
    sxx = math.fsum(a**2 for a in u)
    szz = math.fsum(b**2 for b in v)
    sxz = math.fsum(a * b for a, b in zip(u, v, strict=True))
    return mx, mz, sxx, szz, sxz, u, v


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
        centre: An abscissa near the reference values (their rounded mean), or
            ``None`` when the fit does not carry the centred description.
        centred_intercept: Value of the fitted line at ``centre``, formed from
            centred quantities; the line is
            ``z = slope * (x - centre) + centred_intercept``.
        centred_covariance: Covariance of ``(slope, centred_intercept)``, or
            ``None`` when ``covariance`` is ``None``. Unlike ``covariance`` its
            entries do not grow with the offset of the reference values; pass
            it to :func:`inverse_prediction` with ``centre=fit.centre`` when
            the references lie far from zero [EQ-MEAS-CAL-004].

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
    centre: float | None = None
    centred_intercept: float | None = None
    centred_covariance: tuple[tuple[float, float], tuple[float, float]] | None = None

    @property
    @_source(
        "REF-JCGM-100-2008",
        where="Section H.3.2",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived open-access copy (www.bipm.org). Earlier "
            "locator: Section H.3."
        ),
    )
    def u_slope(self) -> float | None:
        """Return the standard uncertainty of the slope, if available.

        References:
            [REF-JCGM-100-2008, Section H.3.2]. No mathematical equation is
            evaluated.

        """
        return None if self.covariance is None else math.sqrt(self.covariance[0][0])

    @property
    @_source(
        "REF-JCGM-100-2008",
        where="Section H.3.2",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived open-access copy (www.bipm.org). Earlier "
            "locator: Section H.3."
        ),
    )
    def u_intercept(self) -> float | None:
        """Return the standard uncertainty of the intercept, if available.

        References:
            [REF-JCGM-100-2008, Section H.3.2]. No mathematical equation is
            evaluated.

        """
        return None if self.covariance is None else math.sqrt(self.covariance[1][1])

    @property
    @_source(
        "REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004", where=None, relation="background"
    )
    def reduced_chi_square(self) -> float:
        """Return ``objective / (n - 2)``.

        References:
            [REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004]. No mathematical equation
            is evaluated.

        """
        return self.objective / self.dof

    @_equation("EQ-MEAS-CAL-004")
    @_source("REF-JCGM-100-2008", where="Section 5.1.2", relation="background")
    def inverse_prediction(
        self,
        z: float,
        u_z: float,
        *,
        monte_carlo_draws: int = 0,
        seed: int | RandomStream | None = None,
    ) -> InversePrediction:
        """Return the reference value of a new indication from this fit.

        The coefficients at zero are used while they resolve the answer; the
        result is then that of :func:`inverse_prediction` with ``slope``,
        ``intercept`` and ``covariance``. When their terms cancel, because
        the reference values lie far from zero, the line about ``centre`` is
        used instead (``centred_intercept`` and ``centred_covariance``), whose
        result does not depend on the offset of the references
        [EQ-MEAS-CAL-004].

        Args:
            z: New indication.
            u_z: Non-negative standard uncertainty of ``z``.
            monte_carlo_draws: Monte Carlo draws (0 or at least 1000).
            seed: Seed, required with draws.

        Returns:
            The inverse prediction.

        Raises:
            ValueError: If the fit gives no covariance, an argument is
                invalid, or the coefficients at zero cancel and the fit does
                not carry the centred fields.

        References:
            [EQ-MEAS-CAL-004], [REF-JCGM-100-2008, Section 5.1.2].

        """
        check_seed(seed)
        if self.covariance is None:
            raise ValueError("the fit gives no covariance; use ols_line or york_line")
        try:
            return inverse_prediction(
                self.slope,
                self.intercept,
                self.covariance,
                z,
                u_z,
                monte_carlo_draws=monte_carlo_draws,
                seed=seed,
            )
        except _CoefficientCancellation:
            if (
                self.centre is None
                or self.centred_intercept is None
                or self.centred_covariance is None
            ):
                raise
        return inverse_prediction(
            self.slope,
            self.centred_intercept,
            self.centred_covariance,
            z,
            u_z,
            centre=self.centre,
            monte_carlo_draws=monte_carlo_draws,
            seed=seed,
        )

    @_equation("EQ-MEAS-CAL-001")
    @_source("REF-JCGM-100-2008", where="Section H.3", relation="background")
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


@_equation("EQ-MEAS-CAL-001")
@_source(
    "REF-JCGM-100-2008",
    where="Annex H.3.2, Eqs. (H.13a)-(H.13g)",
    review="equation_read",
    relation="background",
    note=(
        "Least-squares line, residual variance and coefficient uncertainties "
        "are treated in this subsection."
    ),
)
@_scientific_method(
    "uncertis.ols_line", operation="measurement.calibration.straight_line_fit"
)
def ols_line(x: Sequence[float], z: Sequence[float]) -> StraightLineFit:
    """Fit ``z = a x + b`` by ordinary least squares with exact references.

    Centred sums are used instead of the raw normal equations, and the
    residuals are formed from deviations of the exact means, so a large
    common offset of the references does not cost digits in the residual sum
    of squares or the covariance. The covariance uses the residual variance
    estimate ``s^2 = RSS / (n - 2)``:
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
    mx, mz, sxx, _szz, sxz, u, v = _centred_moments(xs, zs)
    a = sxz / sxx
    b = mz - a * mx
    rss = math.fsum((vi - a * ui) ** 2 for ui, vi in zip(u, v, strict=True))
    s2 = rss / (n - 2)
    va = s2 / sxx
    cov_ab = -mx * va
    vb = s2 / n + mx * mx * va
    gap_x = _mean_residue(xs, mx)
    centred_b = mz + _mean_residue(zs, mz) - a * gap_x
    centred_cov_ab = -gap_x * va
    centred_vb = s2 / n + gap_x * gap_x * va
    return StraightLineFit(
        "ols",
        a,
        b,
        ((va, cov_ab), (cov_ab, vb)),
        "residual-scale",
        rss,
        n - 2,
        n=n,
        centre=mx,
        centred_intercept=centred_b,
        centred_covariance=((va, centred_cov_ab), (centred_cov_ab, centred_vb)),
    )


@_equation("EQ-MEAS-CAL-002")
@_source("REF-CANTRELL-2008", where=None, relation="background")
@_scientific_method(
    "uncertis.deming_slope",
    operation="measurement.calibration.errors_in_variables_slope",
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
    finite_entries((sxx, szz, sxz), "the sums of squares and products")
    lam = float(variance_ratio)
    if math.isnan(lam) or lam <= 0.0:
        raise ValueError("variance_ratio must be positive")
    if sxz == 0.0:
        raise ValueError("zero cross-product: the Deming slope is not identified")
    if math.isinf(lam):
        return sxz / sxx
    if lam > 1.0:  # divided by the ratio: the square of a large one overflows
        d = szz / lam - sxx
        root = math.hypot(d, 2.0 * sxz / math.sqrt(lam))
        if d >= 0.0:
            return lam * (d + root) / (2.0 * sxz)
        return 2.0 * sxz / (root - d)
    d = szz - lam * sxx
    root = math.hypot(d, 2.0 * math.sqrt(lam) * sxz)
    if d >= 0.0:
        return (d + root) / (2.0 * sxz)
    return 2.0 * lam * sxz / (root - d)


@_equation("EQ-MEAS-CAL-002")
@_source("REF-CANTRELL-2008", where=None, relation="background")
@_scientific_method(
    "uncertis.deming_line", operation="measurement.calibration.straight_line_fit"
)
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
    mx, mz, sxx, szz, sxz, u, v = _centred_moments(xs, zs)
    a = deming_slope(sxx, szz, sxz, variance_ratio)
    b = mz - a * mx
    rss = math.fsum((vi - a * ui) ** 2 for ui, vi in zip(u, v, strict=True))
    centred_b = mz + _mean_residue(zs, mz) - a * _mean_residue(xs, mx)
    return StraightLineFit(
        "deming",
        a,
        b,
        None,
        "none",
        rss,
        len(xs) - 2,
        n=len(xs),
        centre=mx,
        centred_intercept=centred_b,
    )


@_equation("EQ-MEAS-CAL-003")
@_source(
    "REF-CANTRELL-2008",
    where="Eq. (5)",
    review="locator_checked",
    relation="background",
    note=(
        "Locator read in the archived open-access copy (acp.copernicus.org). Earlier "
        "locator: Equations (5)–(9), Tables 2 and 3."
    ),
)
@_source("REF-WILLIAMSON-1968", where=None, relation="background")
@_source("REF-YORK-1966", where=None, relation="background")
@_source("REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004", where=None, relation="background")
@_scientific_method(
    "uncertis.york_line", operation="measurement.calibration.straight_line_fit"
)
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

    The iteration runs on references and indications centred at their means
    (an offset costs no digits) and, when either unit lies outside the range
    ``1e-50`` to ``1e50``, on data rescaled by an exact power of two; the
    reported quantities are scaled back.

    Args:
        x: Reference values.
        z: Indications.
        u_x: Non-negative standard uncertainties of the references.
        u_z: Non-negative standard uncertainties of the indications.
        correlation: Per-point correlation of the two errors, in ``[-1, 1]``,
            as one number or a sequence.
        tolerance: Relative change of the slope that stops the iteration.
            The change is measured against ``max(|a|, 1e-8 sd(z) / sd(x))``,
            so the test does not depend on the units of ``x`` or ``z`` and
            a slope of exactly zero is judged on the scale of the data.
        max_iterations: Iteration limit.

    Returns:
        The fit with ``standard_error_convention="york"``; ``converged`` is
        false if the limit was reached.

    Raises:
        ValueError: If lengths differ, an uncertainty is negative, a weight
            is undefined, a correlation is out of range, or a reported
            quantity is not representable in double precision at the scale of
            the data.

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

    cx, dx = _offset_split(xs)
    cz, dz = _offset_split(zs)
    ex = _power_of_two_exponent(dx + ux)
    ez = _power_of_two_exponent(dz + uz)
    dx, ux = _scale_values(dx, ex), _scale_values(ux, ex)
    dz, uz = _scale_values(dz, ez), _scale_values(uz, ez)
    _mx, _mz, sxx0, szz0, sxz0 = _moments(dx, dz)
    a = sxz0 / sxx0
    slope_scale = math.sqrt(szz0 / sxx0)
    converged = False
    iterations = 0
    for step in range(1, max_iterations + 1):
        iterations = step
        w = weights(a)
        sw = math.fsum(w)
        xbar = math.fsum(wi * xi for wi, xi in zip(w, dx, strict=True)) / sw
        zbar = math.fsum(wi * zi for wi, zi in zip(w, dz, strict=True)) / sw
        u = [xi - xbar for xi in dx]
        v = [zi - zbar for zi in dz]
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
        done = abs(new - a) <= tolerance * max(abs(new), _SLOPE_FLOOR * slope_scale)
        a = new
        if done:
            converged = True
            break
    w = weights(a)
    sw = math.fsum(w)
    xbar = math.fsum(wi * xi for wi, xi in zip(w, dx, strict=True)) / sw
    zbar = math.fsum(wi * zi for wi, zi in zip(w, dz, strict=True)) / sw
    u = [xi - xbar for xi in dx]
    v = [zi - zbar for zi in dz]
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
    s = math.fsum(wi * (vi - a * ui) ** 2 for wi, ui, vi in zip(w, u, v, strict=True))
    slope = _unscale(a, ez - ex, "slope")
    var_slope = _representable(
        _unscale(va, 2 * (ez - ex), "variance of the slope"),
        "variance of the slope",
        positive=True,
    )
    var_mean = _unscale(1.0 / sw, 2 * ez, "variance of the weighted mean level")
    xm_total = cx + _unscale(xm, ex, "weighted mean reference", location=True)
    xbar_total = cx + _unscale(xbar, ex, "weighted mean reference", location=True)
    zbar_total = cz + _unscale(zbar, ez, "weighted mean indication", location=True)
    b = _representable(zbar_total - slope * xbar_total, "intercept")
    vb = _representable(
        var_mean + xm_total * xm_total * var_slope,
        "variance of the intercept",
        positive=True,
    )
    cab = _representable(-xm_total * var_slope, "covariance of slope and intercept")
    xm_gap = _unscale(xm, ex, "weighted mean reference", location=True)
    centred_b = _representable(
        cz
        + (
            _unscale(zbar, ez, "weighted mean indication", location=True)
            - slope * _unscale(xbar, ex, "weighted mean reference", location=True)
        ),
        "centred intercept",
    )
    centred_vb = _representable(
        var_mean + xm_gap * xm_gap * var_slope,
        "variance of the centred intercept",
        positive=True,
    )
    centred_cab = _representable(
        -xm_gap * var_slope, "covariance of slope and centred intercept"
    )
    k = s / (n - 2)
    scaled = (
        (var_slope * k, cab * k),
        (cab * k, vb * k),
    )
    if k > 0.0:
        _representable(scaled[0][0], "scaled variance of the slope", positive=True)
        _representable(scaled[1][1], "scaled variance of the intercept", positive=True)
    _representable(scaled[0][1], "scaled covariance of slope and intercept")
    return StraightLineFit(
        "york",
        slope,
        b,
        ((var_slope, cab), (cab, vb)),
        "york",
        s,
        n - 2,
        scaled_covariance=scaled,
        iterations=iterations,
        converged=converged,
        n=n,
        centre=cx,
        centred_intercept=centred_b,
        centred_covariance=((var_slope, centred_cab), (centred_cab, centred_vb)),
    )


@dataclass(frozen=True)
class InversePrediction:
    """Result of inverting a calibration line for a new indication.

    Args:
        x: Point estimate ``c + (z - b) / a`` (``c = 0`` unless ``centre`` is given).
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


@_equation("EQ-MEAS-CAL-004")
@_equation("EQ-UQ-BUDGET-001")
@_source(
    "REF-JCGM-100-2008",
    where="Sections 5.1.2 and 5.2.2, Eqs. (10), (16)",
    review="equation_read",
    relation="background",
    note=(
        "First-order inverse-calibration sensitivities enter the independent or "
        "correlated uncertainty sum."
    ),
)
@_source(
    "REF-JCGM-101-2008",
    where="Section 5.8.1",
    review="locator_checked",
    relation="background",
    note=(
        "No matching linear calibration inversion passage was established in this "
        "Monte Carlo supplement. Locator read in the archived open-access copy "
        "(www.bipm.org)."
    ),
)
@_scientific_method(
    "uncertis.calibration.inverse_prediction",
    operation="measurement.calibration.inverse_prediction_uncertainty",
)
def inverse_prediction(
    slope: float,
    intercept: float,
    covariance: Sequence[Sequence[float]],
    z: float,
    u_z: float,
    *,
    monte_carlo_draws: int = 0,
    seed: int | RandomStream | None = None,
    centre: float = 0.0,
) -> InversePrediction:
    """Invert ``z = a (x - c) + b`` for a new indication with first-order uncertainty.

    The new indication is taken as independent of the fitted coefficients.
    Its uncertainty, the coefficient variances and their covariance enter an
    :class:`~uncertis.uq.UncertaintyBudget` [EQ-UQ-BUDGET-001]. Curvature in
    ``1 / a`` makes the first-order result low when ``u(a) / a`` is not
    small; ``monte_carlo_draws > 0`` measures that gap.

    With the default ``centre = 0`` the line is ``z = a x + b`` and
    ``x = (z - b) / a`` [EQ-MEAS-CAL-004]. When the reference values lie far
    from zero the intercept at zero and its covariance carry terms of the
    size of the offset, and the propagated variance is a difference of large
    numbers. Give the intercept and covariance at an abscissa ``c`` near the
    references instead (the fields ``centred_intercept`` and
    ``centred_covariance`` of the fit, with ``centre=fit.centre``): the
    estimate is ``c + (z - b) / a`` and no digits are lost.

    Args:
        slope: Fitted slope ``a`` (non-zero).
        intercept: Fitted intercept ``b``: the value of the line at
            ``centre``.
        covariance: 2 by 2 covariance of ``(slope, intercept)``, the
            intercept being the one at ``centre``.
        z: New indication.
        u_z: Non-negative standard uncertainty of ``z``.
        monte_carlo_draws: Number of Monte Carlo draws (0 for none; at
            least 1000 otherwise).
        seed: Seed of the Monte Carlo draws; required when draws are
            requested.
        centre: Finite abscissa at which ``intercept`` and ``covariance``
            are given; ``0.0`` for the line ``z = a x + b``.

    Returns:
        The inverse prediction. ``x`` is the estimate in the units of the
        references; the Monte Carlo spread is formed about ``centre``, so it
        does not depend on the offset.

    Raises:
        ValueError: If the slope is zero, the covariance is not a valid 2 by
            2 covariance, the Monte Carlo request is invalid, or the
            coefficient part of the variance (the terms ``g' C g`` over slope
            and intercept) is not positive or is smaller than ``2**-40`` of
            the sum of their magnitudes: the terms cancel so far that the
            result cannot be resolved, and the intercept and covariance at a
            centre near the references must be passed with ``centre``.

    References:
        [EQ-MEAS-CAL-004], [EQ-UQ-BUDGET-001], [REF-JCGM-100-2008, Section 5.1.2],
        [REF-JCGM-101-2008, Section 5.8.1].

    """
    check_seed(seed)
    a = require_finite_real(slope, name="slope")
    b = require_finite_real(intercept, name="intercept")
    zz = require_finite_real(z, name="z")
    uz = require_finite_real(u_z, name="u_z")
    c0 = require_finite_real(centre, name="centre")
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
    rel = (zz - b) / a
    x = rel if c0 == 0.0 else c0 + rel
    grad = (1.0 / a, -1.0 / a, -(zz - b) / (a * a))
    ua, ub = math.sqrt(vaa), math.sqrt(vbb)
    rho = 0.0 if ua == 0.0 or ub == 0.0 else vab / (ua * ub)
    # The test is on a ratio. The two contributions are divided by the
    # larger one first, so that their squares stay in range whatever the
    # unit of the references and of the indications.
    slope_part, intercept_part = grad[2] * ua, grad[1] * ub
    largest = max(abs(slope_part), abs(intercept_part))
    if 0.0 < largest < math.inf:
        p, q = slope_part / largest, intercept_part / largest
        terms = (p * p, q * q, 2.0 * p * q * rho)
        remaining = math.fsum(terms) / math.fsum(abs(t) for t in terms)
        if not remaining > _CANCELLATION_FLOOR:
            raise _CoefficientCancellation(
                "the coefficient terms of the variance cancel to a fraction "
                f"{remaining:.3g} of the sum of their magnitudes; the "
                "result cannot be resolved. Pass the intercept and covariance at "
                "an abscissa near the reference values and give it as centre "
                "(the centred fields of the fit)"
            )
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
