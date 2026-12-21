"""ARX(na, nb) identification by linear least squares, with checks.

The model is the equation-error form

``y_t + a_1 y_(t-1) + ... + a_na y_(t-na) = b_1 u_(t-k) + ... + b_nb
u_(t-k-nb+1) + e_t``

with the input delay ``k`` (at least 0) and an equation error ``e_t`` that
is white with variance ``sigma^2``. With ``theta = (a_1 .. a_na, b_1 ..
b_nb)`` and the regressor ``phi_t = (-y_(t-1), .., -y_(t-na), u_(t-k), ..,
u_(t-k-nb+1))`` the model is linear in ``theta`` and the least-squares
estimate, residual variance and parameter covariance follow [EQ-MEAS-SIG-029]:

``theta_hat = (Phi^T Phi)^-1 Phi^T y``, ``s^2 = RSS / (n - p)``,
``Cov(theta_hat) = s^2 (Phi^T Phi)^-1``.

Three checks are part of the result and none is silent:

- rank: a regression matrix whose columns are numerically dependent (an
  input without enough excitation, a constant or perfectly predictable
  input, a data record shorter than the parameter count) is refused with the
  names of the dependent columns, because the parameter covariance would be
  meaningless [EQ-MEAS-SIG-030];
- stability: the denominator ``1 + a_1 z^-1 + .. + a_na z^-na`` is tested for
  all roots of ``z^na + a_1 z^(na-1) + .. + a_na`` strictly inside the unit
  circle by the Schur-Cohn step-down recursion of the module
  :mod:`uncertis.measurement.signal.signal` [EQ-MEAS-SIG-031];
- degrees of freedom: at least one residual degree of freedom is required.

The interval half-widths use Student's t on ``n - p`` degrees of freedom.
The estimate is consistent only when the equation error is white; with
coloured disturbance (an output-error or ARMAX structure) the parameters are
biased and the intervals do not cover. The data are used as given: no
differencing, detrending or filtering is applied.

Not provided here: a confidence region for the poles. State-space
identification is in :mod:`uncertis.measurement.dynamics.state_space_id`, ARMAX and
output-error identification are in
:mod:`uncertis.measurement.dynamics.armax`, and order selection for output-error
models is in :mod:`uncertis.measurement.dynamics.output_error_order`.

Complexity: ``O(n p^2)`` time (one Householder QR), ``O(n p)`` memory.

References:
    [REF-GOLUB-VANLOAN-2013], [REF-BROCKWELL-DAVIS-2016].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.measurement.signal.signal import _stable
from uncertis.numerics.linalg import householder_qr
from uncertis.stats.inference import student_t_quantile

__all__ = [
    "ArxFit",
    "arx_denominator_stable",
    "arx_fit",
    "arx_regression",
]


@dataclass(frozen=True)
class ArxFit:
    """A fitted ARX model.

    Attributes:
        na: Number of ``a`` coefficients.
        nb: Number of ``b`` coefficients.
        delay: Input delay ``k`` in samples.
        a: Estimates ``a_1 .. a_na`` of the denominator.
        b: Estimates ``b_1 .. b_nb`` of the numerator.
        covariance: Covariance ``s^2 (Phi^T Phi)^-1`` of
            ``(a_1 .. a_na, b_1 .. b_nb)``.
        residual_variance: ``s^2 = RSS / (n - p)``.
        residuals: Equation errors at the used rows.
        n_rows: Number of regression rows ``n``.
        dof: Residual degrees of freedom ``n - p``.
        min_relative_pivot: Smallest ``|R_jj| / ||phi_j||`` of the QR
            factorization; values near zero mean weak excitation.
        stable: Whether the estimated denominator has all roots inside the
            unit circle.
        names: Parameter names, ``a1 ..`` then ``b1 ..``.

    References:
        [EQ-MEAS-SIG-029], [EQ-MEAS-SIG-031].

    """

    na: int
    nb: int
    delay: int
    a: tuple[float, ...]
    b: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]
    residual_variance: float
    residuals: tuple[float, ...]
    n_rows: int
    dof: int
    min_relative_pivot: float
    stable: bool
    names: tuple[str, ...]

    @property
    @_equation("EQ-MEAS-SIG-029")
    def theta(self) -> tuple[float, ...]:
        """Return the parameter vector ``(a_1 .. a_na, b_1 .. b_nb)``.

        Returns:
            The concatenation of ``a`` and ``b``.

        References:
            [EQ-MEAS-SIG-029]. No mathematical equation is evaluated.

        """
        return self.a + self.b

    @property
    @_equation("EQ-MEAS-SIG-029")
    def standard_errors(self) -> tuple[float, ...]:
        """Return the standard errors, the square roots of the diagonal.

        Returns:
            One standard error per parameter.

        References:
            [EQ-MEAS-SIG-029].

        """
        return tuple(
            math.sqrt(max(self.covariance[i][i], 0.0)) for i in range(len(self.names))
        )

    @_equation("EQ-MEAS-SIG-029")
    def intervals(self, level: float = 0.95) -> tuple[tuple[float, float], ...]:
        """Return Student-t confidence intervals of the parameters.

        Args:
            level: Two-sided confidence level in ``(0, 1)``.

        Returns:
            ``(low, high)`` per parameter, ``theta_j +- t_(n-p) se_j``.

        Raises:
            ValueError: If ``level`` is not in ``(0, 1)``.

        References:
            [EQ-MEAS-SIG-029].

        """
        if not 0.0 < level < 1.0:
            raise ValueError("level must lie strictly between 0 and 1")
        quantile = student_t_quantile(0.5 * (1.0 + level), self.dof)
        return tuple(
            (t - quantile * s, t + quantile * s)
            for t, s in zip(self.theta, self.standard_errors, strict=True)
        )


@_equation("EQ-MEAS-SIG-029")
def _check_orders(na: int, nb: int, delay: int) -> None:
    """Validate the model orders and the delay.

    Args:
        na: Denominator order.
        nb: Numerator coefficient count.
        delay: Input delay.

    Raises:
        ValueError: If an order or the delay is not an integer in range.

    References:
        [EQ-MEAS-SIG-029]. No mathematical equation is evaluated.

    """
    for name, value, low in (("na", na, 0), ("nb", nb, 1), ("delay", delay, 0)):
        if isinstance(value, bool) or not isinstance(value, int) or value < low:
            raise ValueError(f"{name} must be an integer of at least {low}")


@_equation("EQ-MEAS-SIG-029")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where=None,
    review="pending",
    relation="background",
    note=(
        "No ARX lag convention or regression-matrix construction was located in "
        "the matrix-computations text."
    ),
)
@_scientific_method(
    "uncertis.arx_regression", operation="measurement.dynamics.regression_design"
)
def arx_regression(
    y: Sequence[float],
    u: Sequence[float],
    na: int,
    nb: int,
    delay: int = 1,
) -> tuple[tuple[tuple[float, ...], ...], tuple[float, ...]]:
    """Return the regression matrix and the target of an ARX model.

    Row ``t`` is ``(-y_(t-1), .., -y_(t-na), u_(t-delay), ..,
    u_(t-delay-nb+1))`` and the target is ``y_t``, for every ``t`` from
    ``max(na, delay + nb - 1)`` to the end, so that no unknown initial
    condition enters.

    Args:
        y: Output samples.
        u: Input samples, the same length as ``y``.
        na: Denominator order, at least 0.
        nb: Number of numerator coefficients, at least 1.
        delay: Input delay in samples, at least 0.

    Returns:
        ``(Phi, target)`` with ``Phi`` of shape ``n x (na + nb)``.

    Raises:
        ValueError: If the series differ in length, are not finite, the
            orders are invalid, or no row remains.

    Equation:
        [EQ-MEAS-SIG-029].

    References:
        [REF-GOLUB-VANLOAN-2013].

    """
    _check_orders(na, nb, delay)
    ys = [require_finite_real(v, name="y") for v in y]
    us = [require_finite_real(v, name="u") for v in u]
    if len(ys) != len(us):
        raise ValueError("y and u must have the same length")
    first = max(na, delay + nb - 1)
    if len(ys) <= first:
        raise ValueError("the record is too short for these orders")
    rows = []
    target = []
    for t in range(first, len(ys)):
        past_y = [-ys[t - j] for j in range(1, na + 1)]
        past_u = [us[t - delay - j] for j in range(nb)]
        rows.append(tuple(past_y + past_u))
        target.append(ys[t])
    return tuple(rows), tuple(target)


@_equation("EQ-MEAS-SIG-031")
@_source("REF-BROCKWELL-DAVIS-2016", where=None, relation="background")
@_scientific_method(
    "uncertis.arx_denominator_stable", operation="measurement.dynamics.stability_check"
)
def arx_denominator_stable(a: Sequence[float]) -> bool:
    """Return whether ``z^na + a_1 z^(na-1) + .. + a_na`` is Schur stable.

    The polynomial has all roots strictly inside the unit circle exactly when
    ``1 + a_1 w + .. + a_na w^na`` has all roots outside it; the Schur-Cohn
    step-down recursion of the module ``signal`` decides this without
    computing roots. A root on the circle counts as unstable.

    Args:
        a: Denominator coefficients ``a_1 .. a_na``; the empty sequence is
            stable.

    Returns:
        ``True`` when every root is strictly inside the unit circle.

    References:
        [EQ-MEAS-SIG-031], [REF-BROCKWELL-DAVIS-2016].

    """
    coefs = [-require_finite_real(v, name="a") for v in a]
    return _stable(coefs)


@_equation("EQ-MEAS-SIG-029")
@_equation("EQ-MEAS-SIG-030")
@_source("REF-BROCKWELL-DAVIS-2016", where=None, relation="background")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 5.3, Algorithm 5.3.2",
    review="locator_checked",
    relation="background",
    note="Supports the linear fit after lagged regressors have been built.",
)
@_scientific_method(
    "uncertis.arx_fit", operation="measurement.dynamics.linear_model_fit"
)
def arx_fit(
    y: Sequence[float],
    u: Sequence[float],
    na: int,
    nb: int,
    delay: int = 1,
    *,
    rank_tolerance: float = 1e-10,
) -> ArxFit:
    """Fit an ARX(na, nb) model by linear least squares.

    Args:
        y: Output samples.
        u: Input samples, the same length as ``y``.
        na: Denominator order, at least 0.
        nb: Number of numerator coefficients, at least 1.
        delay: Input delay in samples, at least 0.
        rank_tolerance: Relative pivot threshold of the QR factorization
            below which a regressor column counts as dependent.

    Returns:
        An :class:`ArxFit`.

    Raises:
        ValueError: If the regression matrix is rank deficient (the message
            names the dependent columns and says that the data do not
            excite the model), if no residual degree of freedom remains, or
            the data are invalid.

    Equation:
        [EQ-MEAS-SIG-029], [EQ-MEAS-SIG-030].

    References:
        [REF-GOLUB-VANLOAN-2013], [REF-BROCKWELL-DAVIS-2016].

    """
    phi, target = arx_regression(y, u, na, nb, delay)
    n, p = len(phi), na + nb
    if n <= p:
        raise ValueError("more regression rows than parameters are required")
    names = tuple(f"a{j}" for j in range(1, na + 1)) + tuple(
        f"b{j}" for j in range(1, nb + 1)
    )
    qr = householder_qr(phi, rank_tolerance=rank_tolerance)
    if not qr.full_rank:
        bad = ", ".join(names[j] for j in qr.rank_deficient)
        raise ValueError(
            "the regression matrix is rank deficient (columns "
            f"{bad}): the data do not excite this model order"
        )
    theta = qr.solve(target)
    resid = tuple(
        target[i] - math.fsum(phi[i][j] * theta[j] for j in range(p)) for i in range(n)
    )
    dof = n - p
    s2 = math.fsum(r * r for r in resid) / dof
    ginv = qr.gram_inverse()
    cov = tuple(tuple(s2 * ginv[i][j] for j in range(p)) for i in range(p))
    pivots = [
        abs(qr.r[j][j]) / qr.column_norms[j] if qr.column_norms[j] > 0.0 else 0.0
        for j in range(p)
    ]
    a_hat = tuple(theta[:na])
    return ArxFit(
        na=na,
        nb=nb,
        delay=delay,
        a=a_hat,
        b=tuple(theta[na:]),
        covariance=cov,
        residual_variance=s2,
        residuals=resid,
        n_rows=n,
        dof=dof,
        min_relative_pivot=min(pivots),
        stable=arx_denominator_stable(a_hat),
        names=names,
    )
