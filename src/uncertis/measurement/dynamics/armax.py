"""ARMAX and output-error identification, and cascades of second-order sections.

Two identification structures that the equation-error model of
:mod:`uncertis.measurement.dynamics.arx` cannot represent, and the frequency response
of high-order IIR filters with uncertain coefficients.

**ARMAX(na, nb, nc).** With ``A(q) = 1 + a_1 q^-1 + .. + a_na q^-na``,
``B(q) = b_1 + .. + b_nb q^-(nb-1)`` and ``C(q) = 1 + c_1 q^-1 + .. + c_nc
q^-nc`` the model is ``A(q) y_t = q^-k B(q) u_t + C(q) e_t`` with white
``e``. It is fitted by extended least squares (pseudolinear regression): the
unobservable innovations in the regressor ``phi_t = (-y_(t-1) .. -y_(t-na),
u_(t-k) .. u_(t-k-nb+1), e_(t-1) .. e_(t-nc))`` are replaced by the
prediction errors computed with the current estimate, the linear problem is
solved, and the two steps repeat until the largest parameter change is below
a stated tolerance [EQ-MEAS-SIG-050]. Innovations before the first
regression row are set to zero (conditional least squares). The iteration is
refused when it does not converge, when an iterate has a ``C`` polynomial
that is not minimum phase (the innovation recursion would diverge) or when
the data are so close to noise free that the innovations carry no
information [EQ-MEAS-SIG-051]. The parameter covariance is the sandwich
``s^2 (Phi^T Psi)^-1 (Phi^T Phi) (Psi^T Phi)^-1`` built from the final
regressors ``Phi`` and the final Jacobian ``Psi`` of the prediction error
[EQ-MEAS-SIG-051].

**Output error OE(nb, nf).** The model is ``y_t = q^-k B(q) / F(q) u_t +
e_t`` with ``F(q) = 1 + f_1 q^-1 + .. + f_nf q^-nf`` and white measurement
error ``e``. The simulated output ``w_t`` starts from rest at ``t = 0``; the
first ``discard`` samples can be left out of the criterion to remove the
start-up transient. Gauss-Newton with step halving minimizes the simulation
error ``sum (y_t - w_t)^2`` from an ARX start [EQ-MEAS-SIG-052]; the
covariance is ``s^2 (J^T J)^-1`` with the sensitivity matrix ``J`` of the
simulated output at the final estimate [EQ-MEAS-SIG-053]. A rank-deficient
``J`` (an input without excitation, or a numerator and denominator with a
common factor) and a lack of convergence are refused.

**Second-order sections.** A filter above second order is a cascade of
sections ``(b_0 + b_1 z^-1 + b_2 z^-2) / (1 + a_1 z^-1 + a_2 z^-2)``.
Because ``H`` is the product of the section responses, the derivative of the
magnitude and the phase with respect to every coefficient has a closed form,
and a coefficient covariance gives the first-order covariance of the
magnitude and phase at any set of frequencies [EQ-MEAS-SIG-054]. Sections can
be built from zeros, poles and a gain [EQ-MEAS-SIG-055]. No filter is
stabilized and no root is moved.

All estimates are first-order, asymptotic statements: the intervals use
Student's t with ``n - p`` degrees of freedom as a finite-sample convention.

Complexity: ``O(iterations n p^2)`` time and ``O(n p)`` memory for the
identification; ``O(F S)`` per frequency set for the cascade, ``F`` frequencies
and ``S`` sections, plus ``O(F (5S)^2)`` for the covariance.

References:
    [REF-GOLUB-VANLOAN-2013], [REF-LINK-ELSTER-2009].

"""

from __future__ import annotations

import cmath
import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.measurement.dynamics.arx import arx_fit
from uncertis.measurement.dynamics.dynamic_calibration import _iir_run, _poles
from uncertis.measurement.signal.signal import _stable
from uncertis.numerics.linalg import HouseholderQR, householder_qr, lu_solve
from uncertis.stats.inference import student_t_quantile

__all__ = [
    "ArmaxFit",
    "CascadeResponse",
    "OutputErrorFit",
    "SecondOrderSection",
    "armax_fit",
    "cascade_filter",
    "cascade_frequency_response",
    "cascade_polynomials",
    "output_error_fit",
    "sections_from_zpk",
]

_NOISE_FREE = 1e-9
_DIVERGED = 1e100


@_equation("EQ-MEAS-SIG-051")
def _intervals(
    theta: Sequence[float],
    errors: Sequence[float],
    dof: int,
    level: float,
) -> tuple[tuple[float, float], ...]:
    """Return Student-t intervals ``theta_j +- t se_j``.

    Args:
        theta: Estimates.
        errors: Standard errors.
        dof: Degrees of freedom of the t quantile.
        level: Two-sided confidence level in ``(0, 1)``.

    Returns:
        ``(low, high)`` per parameter.

    Raises:
        ValueError: If ``level`` is not in ``(0, 1)``.

    References:
        [EQ-MEAS-SIG-051].

    """
    if not 0.0 < level < 1.0:
        raise ValueError("level must lie strictly between 0 and 1")
    quantile = student_t_quantile(0.5 * (1.0 + level), dof)
    return tuple(
        (t - quantile * s, t + quantile * s) for t, s in zip(theta, errors, strict=True)
    )


@_equation("EQ-MEAS-SIG-051")
def _standard_errors(covariance: Sequence[Sequence[float]]) -> tuple[float, ...]:
    """Return the square roots of the diagonal of a covariance matrix.

    Args:
        covariance: Square covariance matrix.

    Returns:
        One standard error per parameter.

    References:
        [EQ-MEAS-SIG-051].

    """
    return tuple(math.sqrt(max(covariance[i][i], 0.0)) for i in range(len(covariance)))


@dataclass(frozen=True)
class ArmaxFit:
    """A fitted ARMAX model.

    Attributes:
        na: Number of ``a`` coefficients.
        nb: Number of ``b`` coefficients.
        nc: Number of ``c`` coefficients.
        delay: Input delay ``k`` in samples.
        a: Estimates ``a_1 .. a_na``.
        b: Estimates ``b_1 .. b_nb``.
        c: Estimates ``c_1 .. c_nc``.
        covariance: Sandwich covariance of ``(a, b, c)``.
        residual_variance: ``s^2 = sum e^2 / (n - p)`` of the prediction
            errors.
        residuals: Prediction errors at the used rows.
        n_rows: Number of regression rows ``n``.
        dof: ``n - p``.
        iterations: Number of least-squares solves until convergence.
        last_change: Largest parameter change of the last iteration.
        stable: Whether ``A`` has all roots inside the unit circle.
        minimum_phase: Whether ``C`` has all roots inside the unit circle.
        min_relative_pivot: Smallest ``|R_jj| / ||phi_j||`` of the last QR.
        names: Parameter names ``a1 ..``, ``b1 ..``, ``c1 ..``.

    References:
        [EQ-MEAS-SIG-050], [EQ-MEAS-SIG-051].

    """

    na: int
    nb: int
    nc: int
    delay: int
    a: tuple[float, ...]
    b: tuple[float, ...]
    c: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]
    residual_variance: float
    residuals: tuple[float, ...]
    n_rows: int
    dof: int
    iterations: int
    last_change: float
    stable: bool
    minimum_phase: bool
    min_relative_pivot: float
    names: tuple[str, ...]

    @property
    @_equation("EQ-MEAS-SIG-050")
    def theta(self) -> tuple[float, ...]:
        """Return the parameter vector ``(a, b, c)``.

        Returns:
            The concatenation of ``a``, ``b`` and ``c``.

        References:
            [EQ-MEAS-SIG-050]. No mathematical equation is evaluated.

        """
        return self.a + self.b + self.c

    @property
    @_equation("EQ-MEAS-SIG-051")
    def standard_errors(self) -> tuple[float, ...]:
        """Return the standard errors, the square roots of the diagonal.

        Returns:
            One standard error per parameter.

        References:
            [EQ-MEAS-SIG-051].

        """
        return _standard_errors(self.covariance)

    @_equation("EQ-MEAS-SIG-051")
    def intervals(self, level: float = 0.95) -> tuple[tuple[float, float], ...]:
        """Return Student-t confidence intervals of the parameters.

        Args:
            level: Two-sided confidence level in ``(0, 1)``.

        Returns:
            ``(low, high)`` per parameter.

        Raises:
            ValueError: If ``level`` is not in ``(0, 1)``.

        References:
            [EQ-MEAS-SIG-051].

        """
        return _intervals(self.theta, self.standard_errors, self.dof, level)


@dataclass(frozen=True)
class OutputErrorFit:
    """A fitted output-error model.

    Attributes:
        nb: Number of ``b`` coefficients.
        nf: Number of ``f`` coefficients.
        delay: Input delay ``k`` in samples.
        b: Estimates ``b_1 .. b_nb``.
        f: Estimates ``f_1 .. f_nf``.
        covariance: ``s^2 (J^T J)^-1`` of ``(b, f)``.
        residual_variance: ``s^2 = SSE / (n - p)``.
        residuals: Simulation errors ``y - w`` at the used samples.
        n_rows: Number of samples in the criterion.
        dof: ``n - p``.
        iterations: Number of Gauss-Newton iterations.
        last_change: Largest parameter change of the last iteration.
        stable: Whether ``F`` has all roots inside the unit circle.
        min_relative_pivot: Smallest ``|R_jj| / ||J_j||`` of the last QR.
        names: Parameter names ``b1 ..`` then ``f1 ..``.

    References:
        [EQ-MEAS-SIG-052], [EQ-MEAS-SIG-053].

    """

    nb: int
    nf: int
    delay: int
    b: tuple[float, ...]
    f: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]
    residual_variance: float
    residuals: tuple[float, ...]
    n_rows: int
    dof: int
    iterations: int
    last_change: float
    stable: bool
    min_relative_pivot: float
    names: tuple[str, ...]

    @property
    @_equation("EQ-MEAS-SIG-052")
    def theta(self) -> tuple[float, ...]:
        """Return the parameter vector ``(b, f)``.

        Returns:
            The concatenation of ``b`` and ``f``.

        References:
            [EQ-MEAS-SIG-052]. No mathematical equation is evaluated.

        """
        return self.b + self.f

    @property
    @_equation("EQ-MEAS-SIG-053")
    def standard_errors(self) -> tuple[float, ...]:
        """Return the standard errors, the square roots of the diagonal.

        Returns:
            One standard error per parameter.

        References:
            [EQ-MEAS-SIG-053].

        """
        return _standard_errors(self.covariance)

    @_equation("EQ-MEAS-SIG-053")
    def intervals(self, level: float = 0.95) -> tuple[tuple[float, float], ...]:
        """Return Student-t confidence intervals of the parameters.

        Args:
            level: Two-sided confidence level in ``(0, 1)``.

        Returns:
            ``(low, high)`` per parameter.

        Raises:
            ValueError: If ``level`` is not in ``(0, 1)``.

        References:
            [EQ-MEAS-SIG-053].

        """
        return _intervals(self.theta, self.standard_errors, self.dof, level)


@_equation("EQ-MEAS-SIG-050")
def _check_orders(
    counts: Sequence[tuple[str, int, int]], delay: int, tolerance: float, limit: int
) -> None:
    """Validate orders, the delay, the tolerance and the iteration limit.

    Args:
        counts: ``(name, value, lowest allowed)`` triples.
        delay: Input delay.
        tolerance: Convergence tolerance.
        limit: Maximum number of iterations.

    Raises:
        ValueError: If an order, the delay or the limit is not an integer in
            range, or the tolerance is not positive and finite.

    References:
        [EQ-MEAS-SIG-050]. No mathematical equation is evaluated.

    """
    for name, value, low in (*counts, ("delay", delay, 0), ("max_iter", limit, 1)):
        if isinstance(value, bool) or not isinstance(value, int) or value < low:
            raise ValueError(f"{name} must be an integer of at least {low}")
    if not (math.isfinite(tolerance) and tolerance > 0.0):
        raise ValueError("tolerance must be positive and finite")


@_equation("EQ-MEAS-SIG-050")
def _series(values: Sequence[float], name: str) -> list[float]:
    """Return a finite float list.

    Args:
        values: Samples.
        name: Name used in the error message.

    Returns:
        The samples as floats.

    References:
        [EQ-MEAS-SIG-050]. No mathematical equation is evaluated.

    """
    return [require_finite_real(v, name=name) for v in values]


@_equation("EQ-MEAS-SIG-050")
def _armax_innovations(
    y: Sequence[float],
    u: Sequence[float],
    a: Sequence[float],
    b: Sequence[float],
    c: Sequence[float],
    delay: int,
    first: int,
) -> list[float]:
    """Return the prediction errors of an ARMAX model, zero before ``first``.

    The recursion is ``e_t = y_t + sum a_j y_(t-j) - sum b_j u_(t-k-j+1) -
    sum c_j e_(t-j)`` with samples before index 0 and innovations before
    ``first`` equal to zero.

    Args:
        y: Output samples.
        u: Input samples.
        a: ``a_1 .. a_na``.
        b: ``b_1 .. b_nb``.
        c: ``c_1 .. c_nc``.
        delay: Input delay.
        first: Index of the first regression row.

    Returns:
        ``e_0 .. e_(N-1)``.

    Raises:
        ValueError: If the recursion diverges (``C`` not minimum phase).

    Equation:
        [EQ-MEAS-SIG-050].

    References:
        [EQ-MEAS-SIG-050].

    """
    n = len(y)
    e = [0.0] * n
    na, nb, nc = len(a), len(b), len(c)
    for t in range(first, n):
        value = y[t]
        for j in range(min(na, t)):
            value += a[j] * y[t - j - 1]
        for j in range(nb):
            if t - delay - j >= 0:
                value -= b[j] * u[t - delay - j]
        for j in range(min(nc, t)):
            value -= c[j] * e[t - j - 1]
        if not abs(value) < _DIVERGED:
            raise ValueError(
                "the innovation recursion diverged: the C polynomial is not "
                "minimum phase"
            )
        e[t] = value
    return e


@_equation("EQ-MEAS-SIG-050")
def _armax_rows(
    y: Sequence[float],
    u: Sequence[float],
    e: Sequence[float],
    orders: tuple[int, int, int],
    delay: int,
    first: int,
) -> tuple[tuple[float, ...], ...]:
    """Return the pseudolinear regressors ``phi_t`` for ``t >= first``.

    Args:
        y: Output samples.
        u: Input samples.
        e: Innovations from :func:`_armax_innovations`.
        orders: ``(na, nb, nc)``.
        delay: Input delay.
        first: Index of the first regression row.

    Returns:
        One row ``(-y_(t-1) .., u_(t-k) .., e_(t-1) ..)`` per ``t``.

    References:
        [EQ-MEAS-SIG-050]. No mathematical equation is evaluated.

    """
    na, nb, nc = orders
    rows = []
    for t in range(first, len(y)):
        row = [-y[t - j] for j in range(1, na + 1)]
        row += [u[t - delay - j] for j in range(nb)]
        row += [e[t - j] if t - j >= 0 else 0.0 for j in range(1, nc + 1)]
        rows.append(tuple(row))
    return tuple(rows)


@_equation("EQ-MEAS-SIG-051")
def _filtered_rows(
    rows: Sequence[Sequence[float]], c: Sequence[float]
) -> tuple[tuple[float, ...], ...]:
    """Return ``psi_t = phi_t - sum c_l psi_(t-l)``, the rows divided by ``C``.

    Args:
        rows: Regressor rows ``phi_t``.
        c: ``c_1 .. c_nc``.

    Returns:
        The filtered rows, the negative Jacobian of the prediction error.

    Equation:
        [EQ-MEAS-SIG-051].

    References:
        [EQ-MEAS-SIG-051].

    """
    out: list[tuple[float, ...]] = []
    for t, row in enumerate(rows):
        values = list(row)
        for lag, coefficient in enumerate(c, start=1):
            if t - lag >= 0:
                previous = out[t - lag]
                for m in range(len(values)):
                    values[m] -= coefficient * previous[m]
        out.append(tuple(values))
    return tuple(out)


@_equation("EQ-MEAS-SIG-050")
def _names(*groups: tuple[str, int]) -> tuple[str, ...]:
    """Return parameter names such as ``a1, a2, b1``.

    Args:
        *groups: ``(prefix, count)`` pairs.

    Returns:
        The names in order.

    References:
        [EQ-MEAS-SIG-050]. No mathematical equation is evaluated.

    """
    return tuple(f"{p}{j}" for p, n in groups for j in range(1, n + 1))


@_equation("EQ-MEAS-SIG-051")
@_equation("EQ-MEAS-SIG-053")
def _check_rank(qr: HouseholderQR, names: Sequence[str], what: str) -> None:
    """Refuse a factorization with dependent columns.

    Args:
        qr: A ``HouseholderQR`` result.
        names: Parameter names.
        what: Description of the matrix for the message.

    Raises:
        ValueError: If a column is numerically dependent.

    References:
        [EQ-MEAS-SIG-051], [EQ-MEAS-SIG-053]. No equation is evaluated.

    """
    if not qr.full_rank:
        bad = ", ".join(names[j] for j in qr.rank_deficient)
        raise ValueError(
            f"the {what} is rank deficient (columns {bad}): the data do not "
            "excite this model"
        )


@_equation("EQ-MEAS-SIG-050")
@_equation("EQ-MEAS-SIG-051")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 5.3, Algorithm 5.3.2",
    review="locator_checked",
    relation="background",
    note=(
        "Supports each linear least-squares solve. The ARMAX residual recursion "
        "and extended iteration are outside this attribution."
    ),
)
@_scientific_method(
    "uncertis.armax_fit", operation="measurement.dynamics.model_identification"
)
def armax_fit(
    y: Sequence[float],
    u: Sequence[float],
    na: int,
    nb: int,
    nc: int,
    delay: int = 1,
    *,
    tolerance: float = 1e-10,
    max_iter: int = 200,
    rank_tolerance: float = 1e-10,
) -> ArmaxFit:
    """Fit an ARMAX(na, nb, nc) model by extended least squares.

    The start is the ARX(na, nb) estimate with ``c = 0``. Each iteration
    computes the prediction errors with the current parameters, solves the
    linear regression on ``phi_t`` that contains them and compares the new
    parameters with the old; the iteration stops when the largest absolute
    change is at most ``tolerance``. With ``nc = 0`` the result is the ARX fit.
    The covariance is the sandwich of [EQ-MEAS-SIG-051], which allows for the
    fact that the regressors contain estimated innovations.

    Args:
        y: Output samples.
        u: Input samples, the same length as ``y``.
        na: Number of ``a`` coefficients, at least 0.
        nb: Number of ``b`` coefficients, at least 1.
        nc: Number of ``c`` coefficients, at least 0.
        delay: Input delay in samples, at least 0.
        tolerance: Largest accepted parameter change at convergence.
        max_iter: Maximum number of least-squares solves.
        rank_tolerance: Relative pivot threshold of the QR factorization.

    Returns:
        An :class:`ArmaxFit`.

    Raises:
        ValueError: If the data or orders are invalid, the regressor is rank
            deficient, the innovations are numerically zero while ``nc > 0``
            (noise-free data), an iterate has a ``C`` polynomial that is not
            minimum phase, no residual degree of freedom remains, or the
            iteration has not converged after ``max_iter`` solves.

    Equation:
        [EQ-MEAS-SIG-050], [EQ-MEAS-SIG-051].

    References:
        [REF-GOLUB-VANLOAN-2013].

    """
    _check_orders(
        (("na", na, 0), ("nb", nb, 1), ("nc", nc, 0)), delay, tolerance, max_iter
    )
    ys, us = _series(y, "y"), _series(u, "u")
    if len(ys) != len(us):
        raise ValueError("y and u must have the same length")
    first = max(na, delay + nb - 1)
    p = na + nb + nc
    n = len(ys) - first
    if n <= p:
        raise ValueError("more regression rows than parameters are required")
    start = arx_fit(ys, us, na, nb, delay, rank_tolerance=rank_tolerance)
    scale = math.sqrt(math.fsum(v * v for v in ys[first:]) / n)
    if nc > 0 and math.sqrt(start.residual_variance) <= _NOISE_FREE * scale:
        raise ValueError(
            "the equation error is numerically zero: with noise-free data the "
            "innovations carry no information and c is not identifiable"
        )
    names = _names(("a", na), ("b", nb), ("c", nc))
    theta = list(start.theta) + [0.0] * nc
    orders = (na, nb, nc)
    iterations, change = 0, math.inf
    while change > tolerance:
        if iterations >= max_iter:
            raise ValueError(
                f"extended least squares did not converge in {max_iter} "
                f"iterations (last change {change:.3g})"
            )
        c = theta[na + nb :]
        if nc and not _stable([-v for v in c]):
            raise ValueError("the C polynomial is not minimum phase")
        e = _armax_innovations(ys, us, theta[:na], theta[na : na + nb], c, delay, first)
        phi = _armax_rows(ys, us, e, orders, delay, first)
        qr = householder_qr(phi, rank_tolerance=rank_tolerance)
        _check_rank(qr, names, "regression matrix")
        new = list(qr.solve(tuple(ys[first:])))
        change = max(abs(x - z) for x, z in zip(new, theta, strict=True))
        theta = new
        iterations += 1
    a_hat, b_hat, c_hat = theta[:na], theta[na : na + nb], theta[na + nb :]
    if nc and not _stable([-v for v in c_hat]):
        raise ValueError("the C polynomial is not minimum phase")
    e = _armax_innovations(ys, us, a_hat, b_hat, c_hat, delay, first)
    phi = _armax_rows(ys, us, e, orders, delay, first)
    psi = _filtered_rows(phi, c_hat)
    resid = tuple(e[first:])
    dof = n - p
    s2 = math.fsum(r * r for r in resid) / dof
    qr = householder_qr(phi, rank_tolerance=rank_tolerance)
    _check_rank(qr, names, "regression matrix")
    cross = [
        [math.fsum(phi[t][i] * psi[t][j] for t in range(n)) for j in range(p)]
        for i in range(p)
    ]
    gram = [
        [math.fsum(phi[t][i] * phi[t][j] for t in range(n)) for j in range(p)]
        for i in range(p)
    ]
    # inv(Phi^T Psi) by solving against unit vectors, then
    # s2 inv(Phi^T Psi) (Phi^T Phi) inv(Phi^T Psi)^T.
    columns = [
        lu_solve(
            tuple(map(tuple, cross)), tuple(1.0 if i == j else 0.0 for i in range(p))
        )
        for j in range(p)
    ]
    ainv = [[columns[j][i] for j in range(p)] for i in range(p)]
    mid = [
        [math.fsum(ainv[i][k] * gram[k][j] for k in range(p)) for j in range(p)]
        for i in range(p)
    ]
    raw = [
        [s2 * math.fsum(mid[i][k] * ainv[j][k] for k in range(p)) for j in range(p)]
        for i in range(p)
    ]
    cov = tuple(
        tuple(0.5 * (raw[i][j] + raw[j][i]) for j in range(p)) for i in range(p)
    )
    pivots = [
        abs(qr.r[j][j]) / qr.column_norms[j] if qr.column_norms[j] > 0.0 else 0.0
        for j in range(p)
    ]
    return ArmaxFit(
        na=na,
        nb=nb,
        nc=nc,
        delay=delay,
        a=tuple(a_hat),
        b=tuple(b_hat),
        c=tuple(c_hat),
        covariance=cov,
        residual_variance=s2,
        residuals=resid,
        n_rows=n,
        dof=dof,
        iterations=iterations,
        last_change=change,
        stable=_stable([-v for v in a_hat]),
        minimum_phase=_stable([-v for v in c_hat]),
        min_relative_pivot=min(pivots),
        names=names,
    )


@_equation("EQ-MEAS-SIG-052")
def _oe_simulate(
    u: Sequence[float],
    theta: Sequence[float],
    nb: int,
    delay: int,
    *,
    sensitivities: bool,
) -> tuple[list[float], list[list[float]]]:
    """Simulate ``w = q^-k B / F u`` from rest and optionally its sensitivities.

    ``w_t = sum_j b_j u_(t-k-j) - sum_i f_i w_(t-i)`` (``j`` from 0), and
    the derivative with respect to each parameter follows the same recursion
    with the direct term ``u_(t-k-j)`` for ``b_j`` and ``-w_(t-i)`` for
    ``f_i``.

    Args:
        u: Input samples.
        theta: ``(b_1 .. b_nb, f_1 .. f_nf)``.
        nb: Number of ``b`` coefficients.
        delay: Input delay.
        sensitivities: Whether to return ``dw_t / d theta``.

    Returns:
        ``(w, J)``; ``J`` is empty when ``sensitivities`` is false.

    Equation:
        [EQ-MEAS-SIG-052].

    References:
        [EQ-MEAS-SIG-052].

    """
    b, f = theta[:nb], theta[nb:]
    nf, n, p = len(f), len(u), len(theta)
    w = [0.0] * n
    jac: list[list[float]] = []
    for t in range(n):
        value = 0.0
        for j in range(nb):
            if t - delay - j >= 0:
                value += b[j] * u[t - delay - j]
        for i in range(min(nf, t)):
            value -= f[i] * w[t - i - 1]
        w[t] = value
        if sensitivities:
            row = [0.0] * p
            for m in range(nb):
                if t - delay - m >= 0:
                    row[m] = u[t - delay - m]
            for i in range(nf):
                if t - i - 1 >= 0:
                    row[nb + i] = -w[t - i - 1]
            for lag in range(min(nf, t)):
                previous, coefficient = jac[t - lag - 1], f[lag]
                for m in range(p):
                    row[m] -= coefficient * previous[m]
            jac.append(row)
    return w, jac


@_equation("EQ-MEAS-SIG-052")
@_equation("EQ-MEAS-SIG-053")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 5.3, Algorithm 5.3.2",
    review="locator_checked",
    relation="background",
    note=(
        "Supports solving the linearized least-squares subproblem. The "
        "predictor, Jacobian and Gauss-Newton outer loop have separate "
        "attribution."
    ),
)
@_scientific_method(
    "uncertis.output_error_fit", operation="measurement.dynamics.nonlinear_model_fit"
)
def output_error_fit(
    y: Sequence[float],
    u: Sequence[float],
    nb: int,
    nf: int,
    delay: int = 1,
    *,
    discard: int = 0,
    initial: Sequence[float] | None = None,
    tolerance: float = 1e-10,
    max_iter: int = 100,
    rank_tolerance: float = 1e-10,
) -> OutputErrorFit:
    """Fit an output-error OE(nb, nf) model by Gauss-Newton.

    The criterion is ``sum (y_t - w_t)^2`` over ``t >= discard`` with ``w``
    the response of ``q^-k B / F`` to ``u`` from rest at ``t = 0``. The
    Gauss-Newton step solves ``J delta = y - w`` by Householder QR and is
    halved until the criterion does not increase and ``F`` stays stable. The
    start is the ARX(nf, nb) estimate unless ``initial`` is given; a start with
    an unstable ``F`` is refused.

    Args:
        y: Output samples.
        u: Input samples, the same length as ``y``.
        nb: Number of ``b`` coefficients, at least 1.
        nf: Number of ``f`` coefficients, at least 0.
        delay: Input delay in samples, at least 0.
        discard: Number of leading samples left out of the criterion.
        initial: Optional start ``(b_1 .. b_nb, f_1 .. f_nf)``.
        tolerance: Largest accepted Gauss-Newton step at convergence.
        max_iter: Maximum number of Gauss-Newton iterations.
        rank_tolerance: Relative pivot threshold of the QR factorization.

    Returns:
        An :class:`OutputErrorFit`.

    Raises:
        ValueError: If the data or orders are invalid, the sensitivity matrix
            is rank deficient, the start or an accepted iterate has an
            unstable ``F``, no step decreases the criterion, or the iteration
            has not converged after ``max_iter`` iterations.

    Equation:
        [EQ-MEAS-SIG-052], [EQ-MEAS-SIG-053].

    References:
        [REF-GOLUB-VANLOAN-2013].

    """
    _check_orders(
        (("nb", nb, 1), ("nf", nf, 0), ("discard", discard, 0)),
        delay,
        tolerance,
        max_iter,
    )
    ys, us = _series(y, "y"), _series(u, "u")
    if len(ys) != len(us):
        raise ValueError("y and u must have the same length")
    p, n = nb + nf, len(ys) - discard
    if n <= p:
        raise ValueError("more samples than parameters are required")
    names = _names(("b", nb), ("f", nf))
    if initial is None:
        arx = arx_fit(ys, us, nf, nb, delay, rank_tolerance=rank_tolerance)
        theta = list(arx.b) + list(arx.a)
    else:
        theta = _series(initial, "initial")
        if len(theta) != p:
            raise ValueError("initial must have nb + nf entries")
    if not _stable([-v for v in theta[nb:]]):
        raise ValueError("the starting F polynomial is not stable; pass `initial`")

    def criterion(candidate: Sequence[float]) -> float:
        """Return the sum of squared simulation errors.

        Args:
            candidate: Parameter vector ``(b, f)``.

        Returns:
            ``sum (y_t - w_t)^2`` over the used samples.

        References:
            [EQ-MEAS-SIG-052].

        """
        w, _ = _oe_simulate(us, candidate, nb, delay, sensitivities=False)
        return math.fsum((ys[t] - w[t]) ** 2 for t in range(discard, len(ys)))

    sse = criterion(theta)
    iterations, change = 0, math.inf
    while change > tolerance:
        if iterations >= max_iter:
            raise ValueError(
                f"Gauss-Newton did not converge in {max_iter} iterations "
                f"(last step {change:.3g})"
            )
        w, jac = _oe_simulate(us, theta, nb, delay, sensitivities=True)
        qr = householder_qr(
            tuple(tuple(r) for r in jac[discard:]), rank_tolerance=rank_tolerance
        )
        _check_rank(qr, names, "sensitivity matrix")
        delta = qr.solve(tuple(ys[t] - w[t] for t in range(discard, len(ys))))
        step = 1.0
        while True:
            cand = [x + step * d for x, d in zip(theta, delta, strict=True)]
            if _stable([-v for v in cand[nb:]]):
                cand_sse = criterion(cand)
                if cand_sse <= sse * (1.0 + 1e-14):
                    break
            step *= 0.5
            if step < 2.0**-30:
                raise ValueError("no Gauss-Newton step decreases the criterion")
        change = step * max(abs(d) for d in delta)
        theta, sse = cand, cand_sse
        iterations += 1
    w, jac = _oe_simulate(us, theta, nb, delay, sensitivities=True)
    qr = householder_qr(
        tuple(tuple(r) for r in jac[discard:]), rank_tolerance=rank_tolerance
    )
    _check_rank(qr, names, "sensitivity matrix")
    resid = tuple(ys[t] - w[t] for t in range(discard, len(ys)))
    dof = n - p
    s2 = math.fsum(r * r for r in resid) / dof
    ginv = qr.gram_inverse()
    pivots = [
        abs(qr.r[j][j]) / qr.column_norms[j] if qr.column_norms[j] > 0.0 else 0.0
        for j in range(p)
    ]
    return OutputErrorFit(
        nb=nb,
        nf=nf,
        delay=delay,
        b=tuple(theta[:nb]),
        f=tuple(theta[nb:]),
        covariance=tuple(tuple(s2 * ginv[i][j] for j in range(p)) for i in range(p)),
        residual_variance=s2,
        residuals=resid,
        n_rows=n,
        dof=dof,
        iterations=iterations,
        last_change=change,
        stable=_stable([-v for v in theta[nb:]]),
        min_relative_pivot=min(pivots),
        names=names,
    )


@dataclass(frozen=True)
class SecondOrderSection:
    """One section ``(b_0 + b_1 z^-1 + b_2 z^-2) / (1 + a_1 z^-1 + a_2 z^-2)``.

    Attributes:
        b: Numerator ``(b_0, b_1, b_2)``.
        a: Denominator tail ``(a_1, a_2)``.

    References:
        [EQ-MEAS-SIG-054].

    """

    b: tuple[float, float, float]
    a: tuple[float, float]

    @property
    @_equation("EQ-MEAS-SIG-054")
    def poles(self) -> tuple[complex, ...]:
        """Return the roots of ``z^2 + a_1 z + a_2``.

        Returns:
            The two poles.

        References:
            [EQ-MEAS-SIG-054].

        """
        return _poles(self.a)

    @property
    @_equation("EQ-MEAS-SIG-054")
    def stable(self) -> bool:
        """Return whether both poles lie strictly inside the unit circle.

        Returns:
            ``True`` when the section is stable.

        References:
            [EQ-MEAS-SIG-054].

        """
        return all(abs(p) < 1.0 for p in self.poles)


@_equation("EQ-MEAS-SIG-054")
def _section_parts(
    section: SecondOrderSection, z_inv: complex
) -> tuple[complex, complex]:
    """Return the numerator and denominator of a section at ``z^-1``.

    Args:
        section: The section.
        z_inv: ``e^(-j omega)``.

    Returns:
        ``(N, D)``.

    References:
        [EQ-MEAS-SIG-054].

    """
    b0, b1, b2 = section.b
    a1, a2 = section.a
    return (
        b0 + z_inv * (b1 + z_inv * b2),
        1.0 + z_inv * (a1 + z_inv * a2),
    )


@dataclass(frozen=True)
class CascadeResponse:
    """Frequency response of a cascade with first-order uncertainty.

    Attributes:
        frequencies_hz: Evaluation frequencies.
        response: Complex ``H(e^(j omega))``.
        magnitude: ``|H|``.
        phase: Sum of the principal phases of the sections, in radians.
        magnitude_se: First-order standard uncertainty of ``|H|``.
        phase_se: First-order standard uncertainty of the phase.
        covariance: Per frequency ``(var |H|, cov(|H|, phase), var phase)``.
        stable: Whether every section is stable.
        poles: Poles of all sections.

    References:
        [EQ-MEAS-SIG-054].

    """

    frequencies_hz: tuple[float, ...]
    response: tuple[complex, ...]
    magnitude: tuple[float, ...]
    phase: tuple[float, ...]
    magnitude_se: tuple[float, ...]
    phase_se: tuple[float, ...]
    covariance: tuple[tuple[float, float, float], ...]
    stable: bool
    poles: tuple[complex, ...]


@_equation("EQ-MEAS-SIG-054")
def _check_sections(
    sections: Sequence[SecondOrderSection],
) -> tuple[SecondOrderSection, ...]:
    """Validate a section list.

    Args:
        sections: Sections.

    Returns:
        The sections as a tuple.

    Raises:
        ValueError: If the list is empty or a coefficient is not finite.

    References:
        [EQ-MEAS-SIG-054]. No mathematical equation is evaluated.

    """
    if not sections:
        raise ValueError("at least one section is required")
    for s in sections:
        for v in (*s.b, *s.a):
            require_finite_real(v, name="coefficient")
    return tuple(sections)


@_equation("EQ-MEAS-SIG-054")
@_source("REF-LINK-ELSTER-2009", where=None, relation="background")
@_scientific_method(
    "uncertis.cascade_frequency_response",
    operation="measurement.dynamics.frequency_response",
)
def cascade_frequency_response(
    sections: Sequence[SecondOrderSection],
    frequencies_hz: Sequence[float],
    sample_rate_hz: float,
    covariance: Sequence[Sequence[float]] | None = None,
) -> CascadeResponse:
    """Return the response of a cascade and its first-order uncertainty.

    With ``H = prod_s N_s / D_s`` the derivatives of the response are
    ``z^-m / D_s`` times the other sections for ``b_(s,m)`` and ``-N_s z^-m /
    D_s^2`` times the other sections for ``a_(s,m)``; the magnitude has
    derivative ``Re(conj(H) dH) / |H|`` and the phase ``Im(dH / H)``, which
    do not depend on the branch of the phase. The
    covariance is the matrix of the coefficients in the order ``(b_0, b_1,
    b_2, a_1, a_2)`` of section 0, then section 1, and so on.

    Args:
        sections: The sections.
        frequencies_hz: Frequencies in hertz, in ``[0, fs / 2]``.
        sample_rate_hz: Sample rate ``fs`` in hertz.
        covariance: Optional ``5 S`` by ``5 S`` covariance of the
            coefficients; without it the uncertainties are zero.

    Returns:
        A :class:`CascadeResponse`.

    Raises:
        ValueError: If the sections, frequencies, sample rate or covariance
            are invalid, the covariance is not symmetric with a non-negative
            diagonal, or a section has a zero numerator or denominator at a
            frequency.

    Equation:
        [EQ-MEAS-SIG-054].

    References:
        [REF-LINK-ELSTER-2009].

    """
    secs = _check_sections(sections)
    fs = require_finite_real(sample_rate_hz, name="sample_rate_hz")
    if fs <= 0.0:
        raise ValueError("sample_rate_hz must be positive")
    freqs = tuple(require_finite_real(f, name="frequency") for f in frequencies_hz)
    if any(f < 0.0 or f > 0.5 * fs for f in freqs):
        raise ValueError("frequencies must lie in [0, fs / 2]")
    dim = 5 * len(secs)
    cov = None
    if covariance is not None:
        cov = [list(map(float, row)) for row in covariance]
        if len(cov) != dim or any(len(row) != dim for row in cov):
            raise ValueError(f"covariance must be {dim} by {dim}")
        for i in range(dim):
            if cov[i][i] < 0.0 or any(
                abs(cov[i][j] - cov[j][i]) > 1e-12 * (abs(cov[i][j]) + 1e-300)
                for j in range(i)
            ):
                raise ValueError(
                    "covariance must be symmetric with a non-negative diagonal"
                )
    out_h, out_m, out_p, out_ms, out_ps, out_c = [], [], [], [], [], []
    for f in freqs:
        z_inv = cmath.exp(-2j * math.pi * f / fs)
        parts = [_section_parts(s, z_inv) for s in secs]
        if any(den == 0 for _, den in parts):
            raise ValueError("a pole of a section lies on the frequency")
        ratios = [num / den for num, den in parts]
        h = complex(math.prod(ratios))
        phase = math.fsum(cmath.phase(r) for r in ratios)
        mag = abs(h)
        vm = vp = cmp = 0.0
        if cov is not None:
            if h == 0:
                raise ValueError(
                    "the response is zero at the frequency: the derivative of "
                    "the magnitude and phase is undefined"
                )
            dh: list[complex] = []
            for k, (num, den) in enumerate(parts):
                others = math.prod(r for q, r in enumerate(ratios) if q != k)
                dh += [others * z_inv**m / den for m in range(3)]
                dh += [-others * num * z_inv**m / den**2 for m in (1, 2)]
            gm = [(h.conjugate() * d).real / mag for d in dh]
            gp = [(d / h).imag for d in dh]
            for i in range(dim):
                for j in range(dim):
                    vm += gm[i] * cov[i][j] * gm[j]
                    vp += gp[i] * cov[i][j] * gp[j]
                    cmp += gm[i] * cov[i][j] * gp[j]
        out_h.append(h)
        out_m.append(mag)
        out_p.append(phase)
        out_ms.append(math.sqrt(max(vm, 0.0)))
        out_ps.append(math.sqrt(max(vp, 0.0)))
        out_c.append((vm, cmp, vp))
    return CascadeResponse(
        frequencies_hz=freqs,
        response=tuple(out_h),
        magnitude=tuple(out_m),
        phase=tuple(out_p),
        magnitude_se=tuple(out_ms),
        phase_se=tuple(out_ps),
        covariance=tuple(out_c),
        stable=all(s.stable for s in secs),
        poles=tuple(p for s in secs for p in s.poles),
    )


@_equation("EQ-MEAS-SIG-054")
@_source("REF-LINK-ELSTER-2009", where=None, relation="background")
@_scientific_method(
    "uncertis.cascade_filter", operation="measurement.dynamics.cascade_filtering"
)
def cascade_filter(
    sections: Sequence[SecondOrderSection], x: Sequence[float]
) -> tuple[float, ...]:
    """Run a signal through the cascade from rest, section after section.

    Each section uses the transposed direct form II recursion of
    :mod:`uncertis.measurement.dynamics.dynamic_calibration`.

    Args:
        sections: The sections.
        x: Input samples.

    Returns:
        The output samples.

    Equation:
        [EQ-MEAS-SIG-054].

    References:
        [REF-LINK-ELSTER-2009].

    """
    secs = _check_sections(sections)
    signal = tuple(_series(x, "x"))
    for s in secs:
        signal, _ = _iir_run(s.b, s.a, signal, (0.0, 0.0))
    return signal


@_equation("EQ-MEAS-SIG-054")
@_scientific_method(
    "uncertis.cascade_polynomials",
    operation="measurement.dynamics.cascade_polynomial_form",
)
def cascade_polynomials(
    sections: Sequence[SecondOrderSection],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the product polynomials ``B(z^-1)`` and ``A(z^-1)`` of a cascade.

    Args:
        sections: The sections.

    Returns:
        ``(b, a)`` with ``a[0] = 1``, the numerator and denominator
        coefficients in powers of ``z^-1``.

    Equation:
        [EQ-MEAS-SIG-054].

    References:
        [EQ-MEAS-SIG-054].

    """
    secs = _check_sections(sections)

    def multiply(left: list[float], right: Sequence[float]) -> list[float]:
        """Return the product of two polynomials.

        Args:
            left: Coefficients of the first factor.
            right: Coefficients of the second factor.

        Returns:
            The coefficients of the product.

        References:
            [EQ-MEAS-SIG-054].

        """
        out = [0.0] * (len(left) + len(right) - 1)
        for i, p in enumerate(left):
            for j, q in enumerate(right):
                out[i + j] += p * q
        return out

    num, den = [1.0], [1.0]
    for s in secs:
        num = multiply(num, s.b)
        den = multiply(den, (1.0, *s.a))
    return tuple(num), tuple(den)


@_equation("EQ-MEAS-SIG-055")
def _pair_roots(roots: Sequence[complex], what: str) -> list[tuple[float, float]]:
    """Group roots into real quadratics ``(x^2 + p x + q)`` as ``(p, q)``.

    Complex roots must come in conjugate pairs; real roots are paired in the
    order of descending modulus and a single leftover becomes a first-order
    factor ``(x + p)`` returned with ``q = 0``.

    Args:
        roots: The roots.
        what: ``"zero"`` or ``"pole"`` for the messages.

    Returns:
        ``(p, q)`` per factor.

    Raises:
        ValueError: If a complex root has no conjugate partner.

    References:
        [EQ-MEAS-SIG-055].

    """
    tol = 1e-9
    pending = [complex(r) for r in roots]
    real = sorted(
        (r.real for r in pending if abs(r.imag) <= tol), key=lambda v: -abs(v)
    )
    cplx = [r for r in pending if abs(r.imag) > tol and r.imag > 0.0]
    lower = [r for r in pending if abs(r.imag) > tol and r.imag < 0.0]
    if len(cplx) != len(lower):
        raise ValueError(f"complex {what}s must come in conjugate pairs")
    for r in cplx:
        match = min(lower, key=lambda v: abs(v - r.conjugate()), default=None)
        if match is None or abs(match - r.conjugate()) > 1e-8 * max(1.0, abs(r)):
            raise ValueError(f"complex {what}s must come in conjugate pairs")
        lower.remove(match)
    out = [(-2.0 * r.real, abs(r) ** 2) for r in sorted(cplx, key=lambda v: -abs(v))]
    for i in range(0, len(real) - 1, 2):
        out.append((-(real[i] + real[i + 1]), real[i] * real[i + 1]))
    if len(real) % 2:
        out.append((-real[-1], 0.0))
    return out


@_equation("EQ-MEAS-SIG-055")
@_scientific_method(
    "uncertis.sections_from_zpk", operation="measurement.dynamics.section_construction"
)
def sections_from_zpk(
    zeros: Sequence[complex], poles: Sequence[complex], gain: float = 1.0
) -> tuple[SecondOrderSection, ...]:
    """Build second-order sections from zeros, poles and a gain.

    ``H(z) = gain prod (1 - z_i z^-1) / prod (1 - p_i z^-1)``. Conjugate
    pairs and pairs of real roots form the quadratics; the factor lists are
    sorted by modulus and matched in order (largest pole modulus with the
    largest zero modulus), padding with unit factors; the gain multiplies the
    first section. With fewer zeros than poles no delay factor ``z^-(P-Z)`` is
    added. Poles are not moved and stability is not enforced.

    Args:
        zeros: Zeros; complex ones in conjugate pairs.
        poles: Poles; complex ones in conjugate pairs.
        gain: Real gain.

    Returns:
        The sections, at least one.

    Raises:
        ValueError: If complex roots do not come in conjugate pairs or a gain
            or root is not finite.

    Equation:
        [EQ-MEAS-SIG-055].

    References:
        [EQ-MEAS-SIG-055].

    """
    g = require_finite_real(gain, name="gain")
    for r in (*zeros, *poles):
        if not (math.isfinite(complex(r).real) and math.isfinite(complex(r).imag)):
            raise ValueError("zeros and poles must be finite")
    zf = _pair_roots(zeros, "zero")
    pf = _pair_roots(poles, "pole")
    count = max(len(zf), len(pf), 1)
    zf += [(0.0, 0.0)] * (count - len(zf))
    pf += [(0.0, 0.0)] * (count - len(pf))
    out = []
    for k, ((zp, zq), (pp, pq)) in enumerate(zip(zf, pf, strict=True)):
        scale = g if k == 0 else 1.0
        out.append(SecondOrderSection((scale, scale * zp, scale * zq), (pp, pq)))
    return tuple(out)
