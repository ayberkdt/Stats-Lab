"""Order selection for ARX and ARMAX models by AIC, BIC and final prediction error.

Each candidate order is fitted by the existing least-squares routines
(:func:`uncertis.measurement.dynamics.arx.arx_fit`,
:func:`uncertis.measurement.dynamics.armax.armax_fit`)
and scored by three classical criteria computed from the residual sum of
squares ``RSS`` of ``n`` residuals and ``p`` estimated coefficients (the noise
variance is not counted in ``p``; an additive constant that is the same for
every candidate is dropped) [EQ-MEAS-SIG-073]:

- ``AIC = n ln(RSS / n) + 2 p`` (Akaike's information criterion for Gaussian
  errors);
- ``BIC = n ln(RSS / n) + p ln n`` (the Bayesian or Schwarz criterion);
- ``FPE = (RSS / n) (n + p) / (n - p)`` (Akaike's final prediction error).

These are the standard textbook definitions; they are stated here, not copied
from a source read in this run, and the tests check the values against a direct
computation from the residual sum of squares with an independent least-squares
solve. The candidate with the smallest value of a criterion is the selection of
that criterion; ties go to the smaller ``p``. By a Taylor expansion (derived
here) ``n ln FPE = AIC + O(p^3 / n^2)``, so the two rank candidates alike in
large samples.

Common sample. Fitting orders of different size on their own regression rows
would compare criteria computed from different numbers of residuals. The
selection therefore drops the leading rows of the smaller models so that every
candidate uses the same ``n = N - max(first row)`` residuals, the rows from
``max over candidates of max(na, delay + nb - 1)`` to the end of the record
[EQ-MEAS-SIG-074]. For ARX this is exact (the same rows and targets); for ARMAX
the conditional start of the innovation recursion moves with the first row, so
each candidate is fitted to the record starting at its own offset and the
innovations before the common first row are zero, as in
:func:`uncertis.measurement.dynamics.armax.armax_fit`.

A candidate whose fit is refused (rank deficiency, non-minimum-phase ``C``,
non-convergence, no residual degree of freedom) is recorded with the message of
the refusal in ``failures`` and does not take part; nothing is skipped
silently, and the selection fails if no candidate remains.

Scope. The criteria compare structures of one data record under Gaussian
equation or prediction errors; they do not test the fitted model (use residual
whiteness checks for that), the asymptotic selection rates of AIC (it overfits
with positive probability) and BIC (consistent) are properties of large samples,
and ARMAX candidates are as good as the extended least-squares fit allows.
The delay is fixed by the caller and is not searched.

Complexity: one fit per candidate, ``O(n p^2)`` for ARX and ``O(iterations n p^2)``
for ARMAX.

References:
    [EQ-MEAS-SIG-073], [EQ-MEAS-SIG-074].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.measurement.dynamics._shared import grid as _grid
from uncertis.measurement.dynamics.armax import ArmaxFit, armax_fit
from uncertis.measurement.dynamics.arx import ArxFit, arx_fit

__all__ = [
    "OrderCriteria",
    "OrderCandidate",
    "OrderSelection",
    "order_criteria",
    "select_armax_order",
    "select_arx_order",
]


@dataclass(frozen=True)
class OrderCriteria:
    """AIC, BIC and the final prediction error of one fit.

    Attributes:
        n: Number of residuals.
        p: Number of estimated coefficients.
        rss: Residual sum of squares.
        aic: ``n ln(RSS / n) + 2 p``.
        bic: ``n ln(RSS / n) + p ln n``.
        fpe: ``(RSS / n) (n + p) / (n - p)``.

    References:
        [EQ-MEAS-SIG-073].

    """

    n: int
    p: int
    rss: float
    aic: float
    bic: float
    fpe: float


@dataclass(frozen=True)
class OrderCandidate:
    """One fitted candidate order with its criteria.

    Attributes:
        orders: ``(na, nb)`` for ARX or ``(na, nb, nc)`` for ARMAX.
        criteria: The criteria on the common sample.
        fit: The fitted model.

    References:
        [EQ-MEAS-SIG-073], [EQ-MEAS-SIG-074].

    """

    orders: tuple[int, ...]
    criteria: OrderCriteria
    fit: ArxFit | ArmaxFit


@dataclass(frozen=True)
class OrderSelection:
    """The result of an order search.

    Attributes:
        model: ``"arx"`` or ``"armax"``.
        delay: The input delay used for every candidate.
        n_rows: Number of residuals of the common sample.
        first_row: Index of the first regression row of the common sample.
        candidates: The fitted candidates in grid order.
        failures: ``(orders, message)`` of every refused candidate.
        best_aic: Candidate with the smallest AIC.
        best_bic: Candidate with the smallest BIC.
        best_fpe: Candidate with the smallest final prediction error.

    References:
        [EQ-MEAS-SIG-073], [EQ-MEAS-SIG-074].

    """

    model: str
    delay: int
    n_rows: int
    first_row: int
    candidates: tuple[OrderCandidate, ...]
    failures: tuple[tuple[tuple[int, ...], str], ...]
    best_aic: OrderCandidate
    best_bic: OrderCandidate
    best_fpe: OrderCandidate

    @_equation("EQ-MEAS-SIG-073")
    def selected(self, criterion: str) -> tuple[int, ...]:
        """Return the orders chosen by one criterion.

        Args:
            criterion: ``"aic"``, ``"bic"`` or ``"fpe"``.

        Returns:
            The orders of the best candidate.

        Raises:
            ValueError: If the criterion is unknown.

        References:
            [EQ-MEAS-SIG-073]. No mathematical equation is evaluated.

        """
        best = {"aic": self.best_aic, "bic": self.best_bic, "fpe": self.best_fpe}
        if criterion not in best:
            raise ValueError("criterion must be 'aic', 'bic' or 'fpe'")
        return best[criterion].orders


@_equation("EQ-MEAS-SIG-073")
@_scientific_method(
    "uncertis.order_criteria", operation="measurement.dynamics.order_selection_criteria"
)
def order_criteria(rss: float, n: int, p: int) -> OrderCriteria:
    """Return AIC, BIC and FPE from a residual sum of squares.

    Args:
        rss: Residual sum of squares, positive.
        n: Number of residuals, greater than ``p``.
        p: Number of estimated coefficients, at least 0.

    Returns:
        An :class:`OrderCriteria`.

    Raises:
        ValueError: If ``rss`` is not positive and finite, ``p`` is negative
            or ``n <= p``.

    Equation:
        [EQ-MEAS-SIG-073].

    References:
        [EQ-MEAS-SIG-073].

    """
    rss = require_finite_real(rss, name="rss")
    if not rss > 0.0:
        raise ValueError("the residual sum of squares must be positive")
    if p < 0 or n <= p:
        raise ValueError("n must exceed p and p must be non-negative")
    base = n * math.log(rss / n)
    return OrderCriteria(
        n=n,
        p=p,
        rss=rss,
        aic=base + 2.0 * p,
        bic=base + p * math.log(n),
        fpe=(rss / n) * (n + p) / (n - p),
    )


@_equation("EQ-MEAS-SIG-073")
def _pick(candidates: Sequence[OrderCandidate], criterion: str) -> OrderCandidate:
    """Return the candidate with the smallest value of one criterion.

    Args:
        candidates: Fitted candidates.
        criterion: ``"aic"``, ``"bic"`` or ``"fpe"``.

    Returns:
        The minimizer, ties broken by fewer coefficients and then grid order.

    References:
        [EQ-MEAS-SIG-073]. No mathematical equation is evaluated.

    """
    return min(
        candidates,
        key=lambda c: (getattr(c.criteria, criterion), c.criteria.p),
    )


@_equation("EQ-MEAS-SIG-073")
@_equation("EQ-MEAS-SIG-074")
def _search(
    model: str,
    y: Sequence[float],
    u: Sequence[float],
    grid: Sequence[tuple[int, ...]],
    delay: int,
    tolerance: float = 1e-10,
    max_iter: int = 200,
) -> OrderSelection:
    """Fit every orders tuple of a grid on a common sample and select.

    Args:
        model: ``"arx"`` or ``"armax"``.
        y: Output samples.
        u: Input samples.
        grid: Orders to fit, ``(na, nb)`` or ``(na, nb, nc)``.
        delay: Input delay.
        tolerance: Convergence tolerance of the ARMAX iteration.
        max_iter: Iteration cap of the ARMAX iteration.

    Returns:
        The selection.

    Raises:
        ValueError: If the series are invalid or no candidate can be fitted.

    Equation:
        [EQ-MEAS-SIG-073], [EQ-MEAS-SIG-074].

    References:
        [EQ-MEAS-SIG-073], [EQ-MEAS-SIG-074].

    """
    ys = [require_finite_real(v, name="y") for v in y]
    us = [require_finite_real(v, name="u") for v in u]
    if len(ys) != len(us):
        raise ValueError("y and u must have the same length")
    if not grid:
        raise ValueError("the order grid is empty")
    firsts = {o: max(o[0], delay + o[1] - 1) for o in grid}
    common = max(firsts.values())
    n = len(ys) - common
    candidates: list[OrderCandidate] = []
    failures: list[tuple[tuple[int, ...], str]] = []
    for orders in grid:
        offset = common - firsts[orders]
        ys_k, us_k = ys[offset:], us[offset:]
        try:
            fit: ArxFit | ArmaxFit
            if model == "arx":
                fit = arx_fit(ys_k, us_k, orders[0], orders[1], delay)
            else:
                fit = armax_fit(
                    ys_k,
                    us_k,
                    orders[0],
                    orders[1],
                    orders[2],
                    delay,
                    tolerance=tolerance,
                    max_iter=max_iter,
                )
            rss = math.fsum(r * r for r in fit.residuals)
            p = len(fit.theta)
            if len(fit.residuals) != n:
                raise ValueError("the fit did not use the common sample")
            crit = order_criteria(rss, n, p)
        except ValueError as exc:
            failures.append((orders, str(exc)))
            continue
        candidates.append(OrderCandidate(orders=orders, criteria=crit, fit=fit))
    if not candidates:
        raise ValueError("no candidate order could be fitted: " + failures[0][1])
    return OrderSelection(
        model=model,
        delay=delay,
        n_rows=n,
        first_row=common,
        candidates=tuple(candidates),
        failures=tuple(failures),
        best_aic=_pick(candidates, "aic"),
        best_bic=_pick(candidates, "bic"),
        best_fpe=_pick(candidates, "fpe"),
    )


@_equation("EQ-MEAS-SIG-073")
@_equation("EQ-MEAS-SIG-074")
@_scientific_method(
    "uncertis.select_arx_order", operation="measurement.dynamics.model_order_selection"
)
def select_arx_order(
    y: Sequence[float],
    u: Sequence[float],
    na_max: int,
    nb_max: int,
    delay: int = 1,
    *,
    na_min: int = 0,
    nb_min: int = 1,
) -> OrderSelection:
    """Select the orders ``(na, nb)`` of an ARX model by AIC, BIC and FPE.

    Every pair with ``na_min <= na <= na_max`` and ``nb_min <= nb <= nb_max``
    is fitted by :func:`uncertis.measurement.dynamics.arx.arx_fit` on the common sample
    of the module description and scored.

    Args:
        y: Output samples.
        u: Input samples, the same length as ``y``.
        na_max: Largest denominator order.
        nb_max: Largest number of numerator coefficients.
        delay: Input delay in samples, at least 0.
        na_min: Smallest denominator order.
        nb_min: Smallest number of numerator coefficients, at least 1.

    Returns:
        An :class:`OrderSelection`.

    Raises:
        ValueError: If the bounds or series are invalid or no candidate can
            be fitted.

    Equation:
        [EQ-MEAS-SIG-073], [EQ-MEAS-SIG-074].

    References:
        [EQ-MEAS-SIG-073], [EQ-MEAS-SIG-074].

    """
    if nb_min < 1:
        raise ValueError("nb_min must be at least 1")
    grid = [
        (a, b) for a in _grid(na_min, na_max, "na") for b in _grid(nb_min, nb_max, "nb")
    ]
    return _search("arx", y, u, grid, delay)


@_equation("EQ-MEAS-SIG-073")
@_equation("EQ-MEAS-SIG-074")
@_scientific_method(
    "uncertis.select_armax_order",
    operation="measurement.dynamics.model_order_selection",
)
def select_armax_order(
    y: Sequence[float],
    u: Sequence[float],
    na_max: int,
    nb_max: int,
    nc_max: int,
    delay: int = 1,
    *,
    na_min: int = 0,
    nb_min: int = 1,
    nc_min: int = 0,
    tolerance: float = 1e-10,
    max_iter: int = 200,
) -> OrderSelection:
    """Select the orders ``(na, nb, nc)`` of an ARMAX model.

    Every triple in the box is fitted by
    :func:`uncertis.measurement.dynamics.armax.armax_fit` on the common sample and
    scored; refused fits are listed in ``failures``.

    Args:
        y: Output samples.
        u: Input samples, the same length as ``y``.
        na_max: Largest denominator order.
        nb_max: Largest number of numerator coefficients.
        nc_max: Largest moving-average order.
        delay: Input delay in samples, at least 0.
        na_min: Smallest denominator order.
        nb_min: Smallest number of numerator coefficients, at least 1.
        nc_min: Smallest moving-average order.
        tolerance: Convergence tolerance of the extended least squares.
        max_iter: Iteration cap of the extended least squares.

    Returns:
        An :class:`OrderSelection`.

    Raises:
        ValueError: If the bounds or series are invalid or no candidate can
            be fitted.

    Equation:
        [EQ-MEAS-SIG-073], [EQ-MEAS-SIG-074].

    References:
        [EQ-MEAS-SIG-073], [EQ-MEAS-SIG-074].

    """
    if nb_min < 1:
        raise ValueError("nb_min must be at least 1")
    grid = [
        (a, b, c)
        for a in _grid(na_min, na_max, "na")
        for b in _grid(nb_min, nb_max, "nb")
        for c in _grid(nc_min, nc_max, "nc")
    ]
    return _search("armax", y, u, grid, delay, tolerance, max_iter)
