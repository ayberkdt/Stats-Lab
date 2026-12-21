"""Polynomial calibration functions by QR least squares, with an extrapolation flag.

The indication is modelled as a polynomial in the centred reference value,
``z = sum_k beta_k (x - x_0)^k``. Columns are scaled to unit norm before a
Householder QR factorization, so the solve sees ``kappa(A)`` of the scaled
design rather than ``kappa(A)^2`` of the normal equations [EQ-MEAS-CAL-005].
With weights ``w_i = 1/u_i^2`` the covariance can be taken either from the
stated uncertainties or scaled by the residual variance; the convention is
named in the result.

A prediction outside the calibrated range of reference values is returned
with its uncertainty and flagged: the data say nothing about the curve there,
and the uncertainty does not include that ignorance.

References:
    [REF-JCGM-100-2008, Section H.3], [REF-NIST-STRD-LLS].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.numerics.linalg import householder_qr


@dataclass(frozen=True)
class CalibrationPrediction:
    """Value of a fitted calibration function at one reference value.

    Args:
        x: Reference value.
        value: Fitted indication ``f(x)``.
        standard_uncertainty: Standard uncertainty of ``f(x)`` from the
            coefficient covariance (not of a new indication).
        extrapolated: Whether ``x`` lies outside the calibrated range.

    References:
        [EQ-MEAS-CAL-005], [REF-JCGM-100-2008, Section H.3].

    """

    x: float
    value: float
    standard_uncertainty: float
    extrapolated: bool


@dataclass(frozen=True)
class PolynomialCalibration:
    """A fitted polynomial calibration function.

    Args:
        degree: Polynomial degree.
        center: Centre ``x_0`` of the powers.
        coefficients: ``beta_0 ... beta_degree``.
        covariance: Covariance of the coefficients under
            ``standard_error_convention``.
        standard_error_convention: ``"residual-scale"`` or
            ``"stated-uncertainty"``.
        residual_sd: ``sqrt(RSS_w / (n - p))``.
        dof: Residual degrees of freedom ``n - p``.
        x_range: Smallest and largest reference value of the data.

    References:
        [EQ-MEAS-CAL-005], [REF-JCGM-100-2008, Section H.3].

    """

    degree: int
    center: float
    coefficients: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]
    standard_error_convention: str
    residual_sd: float
    dof: int
    x_range: tuple[float, float]

    @property
    @_equation("EQ-MEAS-CAL-005")
    def standard_errors(self) -> tuple[float, ...]:
        """Return the standard uncertainties of the coefficients.

        References:
            [EQ-MEAS-CAL-005]. No other equation is evaluated.

        """
        return tuple(math.sqrt(self.covariance[k][k]) for k in range(self.degree + 1))

    @_equation("EQ-MEAS-CAL-005")
    def correlation(self, i: int, j: int) -> float:
        """Return the correlation of coefficients ``i`` and ``j``.

        Args:
            i: First coefficient index.
            j: Second coefficient index.

        Returns:
            The correlation coefficient.

        References:
            [EQ-MEAS-CAL-005]. No other equation is evaluated.

        """
        c = self.covariance
        return c[i][j] / math.sqrt(c[i][i] * c[j][j])

    @_equation("EQ-MEAS-CAL-005")
    @_source(
        "REF-JCGM-100-2008",
        where="Section H.3.4",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived open-access copy (www.bipm.org). Earlier "
            "locator: Section H.3."
        ),
    )
    def predict(self, x: float) -> CalibrationPrediction:
        """Evaluate the function and its standard uncertainty at ``x``.

        Args:
            x: Reference value.

        Returns:
            The prediction, flagged when ``x`` is outside the data range.

        References:
            [EQ-MEAS-CAL-005], [REF-JCGM-100-2008, Section H.3.4].

        """
        v = require_finite_real(x, name="x")
        d = v - self.center
        g = [d**k for k in range(self.degree + 1)]
        value = math.fsum(b * gk for b, gk in zip(self.coefficients, g, strict=True))
        var = math.fsum(
            g[i] * self.covariance[i][j] * g[j]
            for i in range(len(g))
            for j in range(len(g))
        )
        lo, hi = self.x_range
        return CalibrationPrediction(
            v, value, math.sqrt(max(var, 0.0)), not lo <= v <= hi
        )


@_equation("EQ-MEAS-CAL-005")
@_source("REF-NIST-STRD-LLS", where=None, relation="background")
def _full_rank_about(
    xs: Sequence[float], sw: Sequence[float], p: int, centre: float
) -> bool:
    """Return whether the scaled design about ``centre`` has full column rank.

    Args:
        xs: Reference values.
        sw: Row weights (square roots of the statistical weights).
        p: Number of coefficients.
        centre: Centre of the powers.

    Returns:
        ``True`` if a Householder QR factorization finds full rank.

    References:
        [EQ-MEAS-CAL-005], [REF-NIST-STRD-LLS].

    """
    raw = [
        [(xi - centre) ** k * w for k in range(p)] for xi, w in zip(xs, sw, strict=True)
    ]
    norms = [math.sqrt(math.fsum(row[k] ** 2 for row in raw)) for k in range(p)]
    if any(v == 0.0 for v in norms):
        return False
    scaled = [[row[k] / norms[k] for k in range(p)] for row in raw]
    return bool(householder_qr(tuple(tuple(row) for row in scaled)).full_rank)


@_equation("EQ-MEAS-CAL-005")
@_source(
    "REF-JCGM-100-2008",
    where="Annex H.3.2",
    review="locator_checked",
    relation="background",
    note=(
        "The straight-line least-squares calibration is background; polynomial "
        "order and weighted inference are local extensions."
    ),
)
@_source("REF-NIST-STRD-LLS", where=None, relation="background")
@_scientific_method(
    "uncertis.polynomial_calibration",
    operation="measurement.calibration.calibration_curve_fit",
)
def polynomial_calibration(
    x: Sequence[float],
    z: Sequence[float],
    degree: int = 1,
    *,
    center: float = 0.0,
    uncertainties: Sequence[float] | None = None,
    residual_scale: bool = True,
) -> PolynomialCalibration:
    """Fit ``z = sum_k beta_k (x - center)^k`` by (weighted) least squares.

    Args:
        x: Reference values.
        z: Indications.
        degree: Polynomial degree (at least 1).
        center: Centre of the powers; the mean of ``x`` removes the
            correlation of a straight line's coefficients. The default of
            zero returns the coefficients about the origin. When the
            reference values are far from the centre relative to their spread
            the columns ``(x - center)^k`` become nearly parallel, the
            coefficients lose about ``log10(|mean(x) - center| / sd(x))``
            digits and a larger distance is refused as rank deficient; a fit
            about the mean of ``x`` is not affected.
        uncertainties: Optional positive standard uncertainties of the
            indications; weights are ``1/u^2``.
        residual_scale: Scale the covariance by the residual variance
            (``True``); with uncertainties given, ``False`` takes them as
            known.

    Returns:
        The fitted function.

    Raises:
        ValueError: If there are not more points than coefficients, the
            design is rank deficient (the message names ``center`` when a
            fit about the mean of ``x`` is not), or an uncertainty is not
            positive.

    References:
        [EQ-MEAS-CAL-005], [REF-JCGM-100-2008, Section H.3], [REF-NIST-STRD-LLS].

    """
    if isinstance(degree, bool) or not isinstance(degree, int) or degree < 1:
        raise ValueError("degree must be a positive integer")
    xs = [require_finite_real(v, name="x") for v in x]
    zs = [require_finite_real(v, name="z") for v in z]
    n, p = len(xs), degree + 1
    if len(zs) != n:
        raise ValueError("x and z must have the same length")
    if n <= p:
        raise ValueError("more points than coefficients are required")
    c0 = require_finite_real(center, name="center")
    if uncertainties is None:
        sw = [1.0] * n
        convention = "residual-scale"
    else:
        us = [require_finite_real(u, name="uncertainty") for u in uncertainties]
        if len(us) != n or any(u <= 0.0 for u in us):
            raise ValueError("one positive uncertainty per point is required")
        sw = [1.0 / u for u in us]
        convention = "residual-scale" if residual_scale else "stated-uncertainty"
    raw = [[(xi - c0) ** k * w for k in range(p)] for xi, w in zip(xs, sw, strict=True)]
    norms = [math.sqrt(math.fsum(row[k] ** 2 for row in raw)) for k in range(p)]
    if any(v == 0.0 for v in norms):
        raise ValueError("a design column is zero")
    scaled = [[row[k] / norms[k] for k in range(p)] for row in raw]
    rhs = [zi * w for zi, w in zip(zs, sw, strict=True)]
    qr = householder_qr(tuple(tuple(row) for row in scaled))
    if not qr.full_rank:
        mean = math.fsum(xs) / n
        if c0 != mean and _full_rank_about(xs, sw, p, mean):
            raise ValueError(
                f"the design is rank deficient about center={c0!r} for this "
                "degree because the reference values are far from the centre "
                "relative to their spread; a fit about their mean "
                f"(center={mean!r}) is full rank, so pass center to fit there"
            )
        raise ValueError("the design is rank deficient for this degree")
    gamma = qr.solve(tuple(rhs))
    beta = tuple(gamma[k] / norms[k] for k in range(p))
    resid = [
        rhs[i] - math.fsum(raw[i][k] * beta[k] for k in range(p)) for i in range(n)
    ]
    dof = n - p
    s2 = math.fsum(r * r for r in resid) / dof
    ginv = qr.gram_inverse()
    factor = s2 if convention == "residual-scale" else 1.0
    cov = tuple(
        tuple(factor * ginv[i][j] / (norms[i] * norms[j]) for j in range(p))
        for i in range(p)
    )
    return PolynomialCalibration(
        degree, c0, beta, cov, convention, math.sqrt(s2), dof, (min(xs), max(xs))
    )
