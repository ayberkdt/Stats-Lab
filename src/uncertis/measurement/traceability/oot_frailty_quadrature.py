"""Gamma shared frailty for groups of narrow intervals, by quadrature.

A companion of :mod:`uncertis.measurement.traceability.oot_frailty_imperfect`, whose
closed form of the marginal likelihood of a group is a signed sum of ``2^m`` terms
(``m`` the number of finite-interval records) and loses its digits when the intervals
are narrow or the group is large (practical limit about seven records). Here the
likelihood of a group is computed as the expectation over the frailty
``L_g = E_Z[ prod_j (S(a_j | Z) - S(b_j | Z)) ]`` of the product of the conditional
record terms, by a Gauss quadrature for the gamma law, so that no signed sum is formed,
and the size of a group is limited by the order of the quadrature, which grows with the
number of finite intervals. Given a gamma frailty ``Z`` of mean one and variance
``theta`` the times of a group are independent Weibull with the cumulative hazard
``Z H(t)``, ``H(t) = (t / eta)^beta``. A record says that the crossing lies in
``(L, R]`` (``R = inf``: still in tolerance at ``L``; ``L = R``: an exactly known time).

What is derived here (and checked), what is classical and not read, and what
each test checks:

- Classical, not read: the generalized Gauss-Laguerre rule for the weight
  ``x^(a - 1) exp(-x)``, whose nodes are the eigenvalues of the Jacobi
  matrix with diagonal ``2 i + a`` and off-diagonal ``sqrt(i (i + a - 1))``
  and whose normalized weights are the squared first components of the unit
  eigenvectors (Golub and Welsch), and the implicit QL iteration used here
  for the eigenvalues of a symmetric tridiagonal matrix. With ``a = 1 /
  theta`` and ``z = x / a`` it is a rule for ``E f(Z)`` with ``Z`` gamma of
  mean one and variance ``theta``, exact for polynomials of degree up to
  ``2 m - 1`` [EQ-MEAS-TRC-130]. The tests check it against the moments ``E
  Z^j = prod_(i<j) (1 + i theta)`` of the gamma law up to degree 8, against
  the Laplace transform ``(1 + theta s)^(-1/theta)`` and, for the
  eigenvalue routine, against a matrix whose eigenvalues are known.
- Derived here: the conditional record terms in a form that does not
  cancel, ``S(a)(1 - exp(-Z (H(b) - H(a))))`` with ``expm1`` for an
  interval, ``exp(-Z H(L))`` for a right-censored record and
  ``Z h(t) exp(-Z H(t))`` for an exact time, and a reduction of the
  integral over the frailty. The factors of the exact and right-censored
  records and the lower ends of the intervals combine with the gamma density
  into a gamma density of shape ``1/theta + n`` (``n`` exact records) and rate
  ``1/theta + s`` (``s`` the sum of their cumulative hazards), so that
  ``L_g = prod h_i prod_(j<n) (1 + j theta) (1 + theta s)^(-1/theta - n)
  E[G(Z')]`` with ``G(z) = prod_j (1 - exp(-z delta_j))`` over the finite
  intervals and ``Z'`` of that gamma law. Only ``G`` is integrated, by the rule
  of that shape scaled to the group (a scaled variable, ``z = u (1 + n theta)
  / (1 + theta s)``). The factors of the finite intervals are not absorbed:
  each behaves like ``z delta_j``, so ``G`` is close to a polynomial of
  degree equal to the number of finite intervals and the order needed grows
  with it (16 to 32 nodes for 8 to 20 narrow intervals, 64 for 40, 128 for
  80, 256 for 320 and a refusal at the default ``max_order`` for 400)
  [EQ-MEAS-TRC-131]. Tests: the closed form
  :func:`uncertis.measurement.traceability.oot_frailty_imperfect.frailty_weibull_loglikelihood`
  on groups that it accepts (largest difference against the error estimate),
  an adaptive integral over the frailty written in the test with the
  standard library only (for groups of 8 to 20 narrow intervals that the
  closed form refuses), the single-record closed forms, and the
  interval-censored Weibull likelihood for a vanishing variance.
- Derived here: an error estimate from two orders, the difference of the
  group log-likelihoods of the rules of ``m`` and ``2 m`` nodes summed over
  the groups; the order doubles until it is below the tolerance, and the
  function refuses when it is not at the largest order. It is an estimate of
  the error of the rule of ``m`` nodes, not a bound on that of the rule of
  ``2 m`` nodes that is returned, and it can be wrong for an integrand that
  both rules resolve equally badly (the tests compare it with an integral
  for the groups they use) [EQ-MEAS-TRC-131].
- Derived here: the scores in ``(log eta, log beta)`` by the same
  quadrature (the weighted mean of the derivative of the logarithm of the
  product, a posterior mean over the nodes, because the frailty density does
  not depend on them). The score in ``log theta`` is
  not analytic: it is the five-point central difference of the quadrature
  log-likelihood in ``log theta`` with step 0.005, whose truncation error is
  of the order of ``h^4`` times the fifth derivative divided by 30 and is
  reported by the tests against the analytic score of the closed form
  [EQ-MEAS-TRC-132].
- Derived here: the slope of the log-likelihood in ``theta`` at ``theta = 0``,
  ``sum_g (phi_g'' + phi_g'^2) / 2`` at ``z = 1`` with ``phi_g`` the log of
  the product of the conditional record terms (from ``E f(Z) = f(1) + theta
  f''(1) / 2 + O(theta^2)``), which depends on the frailty law only through
  its mean and variance. It confirms or refutes a boundary and is checked
  against the difference quotient of the quadrature likelihood and of the
  closed-form likelihood and the interval-censored likelihood at small
  variances [EQ-MEAS-TRC-133].
- :func:`fit_quadrature_frailty` maximizes the likelihood from three starts
  by the Newton iteration with a ridge of
  :mod:`uncertis.measurement.traceability.oot_frailty_inverse_gaussian`, reports the
  boundary ``theta = 0``, and says ``converged`` only if every score is
  below ``1e-6``, the information is positive definite, the variance is not
  within ``1e-3`` (in the log) of an edge of ``[1e-5, 1e3]`` and the error
  estimate of the quadrature at the solution is below its tolerance; at the
  boundary the fit without frailty must have converged and the slope must not
  be positive. A vanishing step is not convergence [EQ-MEAS-TRC-134].

Assumptions:
    Independent groups; within a group the times are conditionally
    independent given a gamma frailty of mean one that does not depend on the
    checks; the Weibull baseline of
    :mod:`uncertis.measurement.traceability.oot_frailty_imperfect`.

Common pitfalls:
    - The error estimate is the difference of two orders. The order
      needed grows with the number of finite intervals (orders 16 to 32 for groups of 8
      to 20 narrow intervals in the tests, 64 for 40, 128 for 80, 256 for 320; a group
      of 400 is refused at the default ``max_order``), and wide intervals converge
      slowly: a group of four such as ``(0, 6]`` and ``(1, 5]`` at ``theta = 0.6`` needs
      128 nodes, and two groups of two and three of them at ``theta = 50`` leave the
      estimate above ``1e-10`` at 256 nodes, so the function refuses; the closed form of
      :mod:`uncertis.measurement.traceability.oot_frailty_imperfect` is the better tool
      for such small groups of wide intervals.
    - The score in ``log theta`` is a difference quotient of the
      quadrature log-likelihood with the order held fixed, so it is as smooth
      as the rule is. The fit starts at 16 nodes and, only if the iteration
      ended at a sound solution (scores below ``1e-6``, a variance away from
      the edges) whose estimate is above the tolerance, doubles the order and
      iterates again from the solution (at most three times); otherwise it
      reports the estimate and does not converge.
    - The shape and scale are conditional on the frailty, as in
      :mod:`uncertis.measurement.traceability.oot_frailty_imperfect`.
    - With groups of one record the variance is identified only through the
      shape of the marginal law (a Burr XII law for the Weibull baseline),
      weakly and by the parametric form; groups of two or more records
      identify it through the dependence within a group. A boundary maximum
      ``theta = 0`` says that the data show no shared frailty, not that the
      fit failed.

References:
    [REF-KLEIN-MOESCHBERGER-2003], [EQ-MEAS-TRC-030], [EQ-MEAS-TRC-070],
    [EQ-MEAS-TRC-071], [EQ-MEAS-TRC-130], [EQ-MEAS-TRC-131],
    [EQ-MEAS-TRC-132], [EQ-MEAS-TRC-133], [EQ-MEAS-TRC-134].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core._checks import non_negative_real as _non_negative
from uncertis.core._checks import positive_real as _positive
from uncertis.measurement.traceability.oot_covariates_modes import (
    _central_hessian,
    _covariance,
)
from uncertis.measurement.traceability.oot_frailty_inverse_gaussian import _multistart
from uncertis.measurement.traceability.oot_interval_brownian import (
    IntervalOotRecord,
    IntervalWeibullFit,
    fit_interval_weibull,
)

__all__ = [
    "GammaFrailtyRule",
    "QuadratureFrailtyFit",
    "QuadratureLikelihood",
    "fit_quadrature_frailty",
    "frailty_variance_slope",
    "gamma_frailty_rule",
    "quadrature_frailty_loglikelihood",
    "quadrature_frailty_scores",
]

_BIG = 700.0
_LAMBDA_LOW = math.log(1e-5)
_LAMBDA_HIGH = math.log(1e3)
_EDGE = 1e-3
_SCORE_TOLERANCE = 1e-6
_FIRST_ORDER = 8
_DEFAULT_MAX_ORDER = 256
_DEFAULT_TOLERANCE = 1e-10
_STEP = 0.005
_CHUNK = 16
_ESCALATIONS = 3
_TINY = 1e-280

Matrix = tuple[tuple[float, ...], ...]


# ------------------------------------------------------------ the rule


@_equation("EQ-MEAS-TRC-130")
def _tridiagonal_first_row(
    diag: list[float], off: list[float]
) -> tuple[list[float], list[float]]:
    """Return the eigenvalues of a tridiagonal matrix and first eigenvector entries.

    Implicit QL iteration with Wilkinson shifts (classical, not read), with
    the rotations applied to the first row of the identity only.

    Args:
        diag: Diagonal, length ``n``.
        off: Off-diagonal, length ``n - 1``.

    Returns:
        ``(values, first)`` with ``first[i]`` the first component of the
        eigenvector of ``values[i]``; the order is that of the iteration.

    Raises:
        ValueError: If an eigenvalue does not converge in 60 iterations.

    References:
        [EQ-MEAS-TRC-130]. Implicit QL iteration (classical, not read).

    """
    n = len(diag)
    d = list(diag)
    e = list(off) + [0.0]
    z = [0.0] * n
    z[0] = 1.0
    for low in range(n):
        iterations = 0
        while True:
            m = low
            while m < n - 1:
                scale = abs(d[m]) + abs(d[m + 1])
                if abs(e[m]) <= 2.3e-16 * scale:
                    break
                m += 1
            if m == low:
                break
            iterations += 1
            if iterations > 60:
                raise ValueError("the eigenvalue iteration did not converge")
            g = (d[low + 1] - d[low]) / (2.0 * e[low])
            r = math.hypot(g, 1.0)
            g = d[m] - d[low] + e[low] / (g + math.copysign(r, g))
            s = c = 1.0
            p = 0.0
            underflow = False
            for i in range(m - 1, low - 1, -1):
                f = s * e[i]
                b = c * e[i]
                r = math.hypot(f, g)
                e[i + 1] = r
                if r == 0.0:
                    d[i + 1] -= p
                    e[m] = 0.0
                    underflow = True
                    break
                s = f / r
                c = g / r
                g = d[i + 1] - p
                r = (d[i] - g) * s + 2.0 * c * b
                p = s * r
                d[i + 1] = g + p
                g = c * r - b
                f = z[i + 1]
                z[i + 1] = s * z[i] + c * f
                z[i] = c * z[i] - s * f
            if underflow:
                continue
            d[low] -= p
            e[low] = g
            e[m] = 0.0
    return d, z


@dataclass(frozen=True)
class GammaFrailtyRule:
    """Gauss quadrature rule for a gamma frailty of mean one.

    Args:
        theta: Variance of the frailty.
        order: Number of nodes kept: the requested number, less the nodes
            whose weight underflows to zero (about 239 of 256 at ``theta =
            1``).
        nodes: Positive nodes ``z_i`` in increasing order.
        weights: Weights ``w_i`` that sum to one, so that ``sum w_i f(z_i)``
            approximates ``E f(Z)``; exact for polynomials of degree up to
            ``2 order - 1``.

    References:
        [EQ-MEAS-TRC-130]. No mathematical equation is evaluated.

    """

    theta: float
    order: int
    nodes: tuple[float, ...]
    weights: tuple[float, ...]


@lru_cache(maxsize=1024)
@_equation("EQ-MEAS-TRC-130")
def _unit_rule(shape: float, order: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the rule for a gamma law of the given shape and mean one.

    The generalized Gauss-Laguerre rule for the weight ``x^(shape - 1)
    exp(-x)`` has as nodes the eigenvalues ``x`` of the Jacobi matrix with
    diagonal ``2 i + shape`` and off-diagonal ``sqrt(i (i + shape - 1))``; it
    is shifted by ``shape`` (diagonal ``2 i``) so that a large shape does not
    lose the nodes against a large diagonal, and the nodes returned are
    ``u = x / shape = 1 + y / shape`` for the eigenvalues ``y`` of the
    shifted matrix (derived here), the nodes of a gamma law of mean one.

    Args:
        shape: Positive shape.
        order: Number of nodes, at least one.

    Returns:
        ``(nodes, weights)`` with the nodes increasing and the weights
        summing to one.

    References:
        [EQ-MEAS-TRC-130].

    """
    diag = [2.0 * i for i in range(order)]
    off = [math.sqrt(i * (i + shape - 1.0)) for i in range(1, order)]
    values, first = _tridiagonal_first_row(diag, off)
    pairs = sorted(
        (1.0 + y / shape, f * f)
        for y, f in zip(values, first, strict=True)
        if f * f > 0.0
    )
    total = math.fsum(w for _, w in pairs)
    nodes = tuple(max(u, 1e-300) for u, _ in pairs)
    weights = tuple(w / total for _, w in pairs)
    return nodes, weights


@_equation("EQ-MEAS-TRC-130")
@_scientific_method(
    "uncertis.gamma_frailty_rule", operation="numerics.quadrature.frailty_gauss_rule"
)
def gamma_frailty_rule(theta: float, order: int) -> GammaFrailtyRule:
    """Return the Gauss rule of a gamma frailty of mean one and variance theta.

    The rule is the generalized Gauss-Laguerre rule for the weight
    ``x^(1/theta - 1) exp(-x)`` in the variable ``z = theta x``, whose nodes
    are the eigenvalues of the Jacobi matrix (classical, not read), so that
    ``sum_i w_i f(z_i)`` equals ``E f(Z)`` for every polynomial ``f`` of
    degree at most ``2 order - 1``.

    Args:
        theta: Positive, finite variance of the frailty.
        order: Requested number of nodes, from 1 to 2000; nodes whose weight
            underflows to zero are dropped and ``order`` of the result is the
            number kept.

    Returns:
        The rule, with nodes in increasing order and weights summing to one.

    Raises:
        ValueError: If ``theta`` is not positive and finite or ``order`` is
            outside ``1..2000``.

    References:
        [EQ-MEAS-TRC-130].

    """
    var = _positive(theta, "theta")
    if isinstance(order, bool) or not isinstance(order, int):
        raise ValueError("order must be an integer")
    if not 1 <= order <= 2000:
        raise ValueError("order must lie in 1..2000")
    nodes, weights = _unit_rule(1.0 / var, order)
    return GammaFrailtyRule(var, len(nodes), nodes, weights)


# --------------------------------------------------------------- groups


@dataclass(frozen=True)
class _Group:
    """One group with the logarithms of its record bounds.

    Args:
        exact: Natural logs of the exactly known times.
        lowers: Natural logs of the positive lower bounds of right-censored
            records and of intervals.
        intervals: ``(log L, log R)`` of the finite intervals, ``log L``
            being ``-inf`` for ``L = 0``.
        n_records: Number of records of the group.

    References:
        [EQ-MEAS-TRC-131]. No mathematical equation is evaluated.

    """

    exact: tuple[float, ...]
    lowers: tuple[float, ...]
    intervals: tuple[tuple[float, float], ...]
    n_records: int


@_equation("EQ-MEAS-TRC-131")
def _prepare(groups: Sequence[Sequence[IntervalOotRecord]]) -> list[_Group]:
    """Validate the groups and take the logarithms of their bounds.

    Args:
        groups: One sequence of interval records per group.

    Returns:
        One prepared group per input group.

    Raises:
        ValueError: If there are no groups, a group is empty, an entry is not
            an interval record, or the bounds of a record are NaN, negative
            or out of order (a record whose fields were changed after its
            construction is checked again).

    References:
        [EQ-MEAS-TRC-131]. No mathematical equation is evaluated.

    """
    if not groups:
        raise ValueError("at least one group is required")
    out: list[_Group] = []
    for index, group in enumerate(groups):
        if not group:
            raise ValueError(f"group {index} is empty")
        exact: list[float] = []
        lowers: list[float] = []
        intervals: list[tuple[float, float]] = []
        for rec in group:
            if not isinstance(rec, IntervalOotRecord):
                raise ValueError("every record must be an IntervalOotRecord")
            lo = float(rec.lower)
            hi = float(rec.upper)
            if math.isnan(lo) or math.isnan(hi) or math.isinf(lo) or lo < 0.0:
                raise ValueError("the bounds of a record must not be NaN or negative")
            if hi < lo:
                raise ValueError("upper must not be smaller than lower")
            if hi == lo:
                if lo == 0.0:
                    raise ValueError("an exact time must be positive")
                exact.append(math.log(lo))
            elif math.isinf(hi):
                if lo == 0.0:
                    raise ValueError("a record with bounds (0, inf) is empty")
                lowers.append(math.log(lo))
            else:
                log_lo = math.log(lo) if lo > 0.0 else -math.inf
                if lo > 0.0:
                    lowers.append(log_lo)
                intervals.append((log_lo, math.log(hi)))
        out.append(_Group(tuple(exact), tuple(lowers), tuple(intervals), len(group)))
    return out


@_equation("EQ-MEAS-TRC-131")
def _flat_records(
    groups: Sequence[Sequence[IntervalOotRecord]],
) -> list[IntervalOotRecord]:
    """Return all the records of the groups.

    Args:
        groups: One sequence of interval records per group.

    Returns:
        The records in group order.

    References:
        [EQ-MEAS-TRC-131]. No mathematical equation is evaluated.

    """
    return [rec for group in groups for rec in group]


@dataclass(frozen=True)
class _Terms:
    """The parts of the log of the product of the conditional record terms.

    ``log F(z) = n_exact log z + log_h - z s + sum_j log(1 - exp(-z delta_j))``
    (derived here); the other fields serve the scores.

    Args:
        n_exact: Number of exact records.
        log_h: Sum of the log hazards of the exact records.
        s: Sum of the cumulative hazards of the exact and the lower bounds.
        deltas: Cumulative-hazard increments ``H(R) - H(L)`` of the intervals.
        sw: Sum of ``w H`` over the same terms as ``s`` with
            ``w = log t - log eta``.
        drs: ``d delta_j / d log beta`` of the intervals.
        c_rho: Sum of ``1 + beta w`` over the exact records.
        chunks: The negated increments ``-delta_j`` in chunks of at most 16,
            for the product of the interval factors.

    References:
        [EQ-MEAS-TRC-131]. No mathematical equation is evaluated.

    """

    n_exact: int
    log_h: float
    s: float
    deltas: tuple[float, ...]
    sw: float
    drs: tuple[float, ...]
    c_rho: float
    chunks: tuple[tuple[float, ...], ...]


@_equation("EQ-MEAS-TRC-131")
def _terms(group: _Group, mu: float, beta: float) -> _Terms:
    """Return the parameter-dependent parts of a group.

    With ``H(t) = exp(beta (log t - mu))`` (``mu = log eta``) the hazard of
    an exact time is ``h = beta exp(-beta mu) t^(beta - 1)`` and an interval
    ``(L, R]`` has the increment ``H(R) - H(L) = H(L) expm1(beta log(R/L))``
    (``H(R)`` for ``L = 0``), the form that does not cancel (derived here).
    The derivative of ``H`` in ``log beta`` is ``beta w H`` with
    ``w = log t - mu``.

    Args:
        group: The prepared group.
        mu: ``log eta``.
        beta: Shape.

    Returns:
        The parts of the group at the parameters.

    References:
        [EQ-MEAS-TRC-131].

    """
    log_beta = math.log(beta)
    s = sw = log_h = c_rho = 0.0
    for lt in group.exact:
        w = lt - mu
        a = math.exp(min(beta * w, _BIG))
        s += a
        sw += w * a
        log_h += log_beta - beta * mu + (beta - 1.0) * lt
        c_rho += 1.0 + beta * w
    for ll in group.lowers:
        w = ll - mu
        a = math.exp(min(beta * w, _BIG))
        s += a
        sw += w * a
    deltas: list[float] = []
    drs: list[float] = []
    for ll, lr in group.intervals:
        w_r = lr - mu
        a_r = math.exp(min(beta * w_r, _BIG))
        if math.isinf(ll):
            deltas.append(a_r)
            drs.append(beta * w_r * a_r)
        else:
            w_l = ll - mu
            a_l = math.exp(min(beta * w_l, _BIG))
            deltas.append(a_l * math.expm1(min(beta * (lr - ll), _BIG)))
            drs.append(beta * (w_r * a_r - w_l * a_l))
    if any(d < 1e-280 for d in deltas):
        raise ValueError("an interval is too narrow to resolve its hazard increment")
    neg = [-d for d in deltas]
    chunks = tuple(tuple(neg[i : i + _CHUNK]) for i in range(0, len(neg), _CHUNK))
    return _Terms(
        len(group.exact), log_h, s, tuple(deltas), sw, tuple(drs), c_rho, chunks
    )


@_equation("EQ-MEAS-TRC-131")
def _log_sum_exp(values: Sequence[float]) -> float:
    """Return ``log sum exp`` of finite or ``-inf`` values.

    Args:
        values: The values.

    Returns:
        The logarithm of the sum of the exponentials, ``-inf`` when all are.

    References:
        [EQ-MEAS-TRC-131].

    """
    top = max(values)
    if top == -math.inf:
        return -math.inf
    return top + math.log(math.fsum(math.exp(v - top) for v in values))


@_equation("EQ-MEAS-TRC-131")
def _log_interval_factors(z: float, chunks: Sequence[Sequence[float]]) -> float:
    """Return ``sum_j log(1 - exp(-z delta_j))`` from chunks of ``-delta_j``.

    The factors of a chunk are multiplied and the logarithm is taken once
    (a product of at most 16 factors each in ``(0, 1)``); a chunk whose
    product is below ``1e-280`` is summed in logarithms instead.

    Args:
        z: Frailty value, positive.
        chunks: The negated increments in chunks.

    Returns:
        The sum of the logarithms of the interval factors.

    References:
        [EQ-MEAS-TRC-131].

    """
    total = 0.0
    for chunk in chunks:
        p = abs(math.prod(map(math.expm1, [z * nd for nd in chunk])))
        if p < _TINY:
            total += math.fsum(math.log(-math.expm1(z * nd)) for nd in chunk)
        else:
            total += math.log(p)
    return total


@_equation("EQ-MEAS-TRC-131")
def _frame(terms: _Terms, theta: float) -> tuple[float, float, float]:
    """Return the closed-form part of a group and the scale of its rule.

    The exact and the censored factors combine with the gamma density of the
    frailty into a gamma density: with ``k = 1 / theta``, ``n`` exact records
    and ``s`` the sum of the cumulative hazards of the exact times and the
    lower bounds,
    ``L_g = prod h_i (k^k / Gamma(k)) int z^(k + n - 1) exp(-(k + s) z)
    G(z) dz`` with ``G(z) = prod_j (1 - exp(-z delta_j))`` (derived here).
    The integral is ``Gamma(k + n) / (k + s)^(k + n)`` times the mean of ``G``
    over a gamma law of shape ``k + n`` and rate ``k + s``. Written without
    cancellation, ``log L_g = log_h + sum_(j<n) log(1 + j theta) - (k + n)
    log(1 + theta s) + log E[G(Z')]`` with ``Z' = u (1 + n theta) / (1 + theta
    s)`` and ``u`` the nodes of the rule of shape ``k + n`` and mean one.

    Args:
        terms: The parts of the group.
        theta: Positive variance.

    Returns:
        ``(const, scale, shape)``: the closed-form part of ``log L_g``, the
        factor that takes the nodes ``u`` to ``z`` and the shape ``k + n``.

    References:
        [EQ-MEAS-TRC-131].

    """
    n = terms.n_exact
    k = 1.0 / theta
    log_p = math.fsum(math.log1p(j * theta) for j in range(n))
    const = terms.log_h + log_p - (k + n) * math.log1p(theta * terms.s)
    scale = (1.0 + n * theta) / (1.0 + theta * terms.s)
    return const, scale, k + n


@_equation("EQ-MEAS-TRC-131")
def _group_log(terms: _Terms, theta: float, order: int) -> float:
    """Return the marginal log-likelihood of a group at one order.

    Args:
        terms: The parts of the group.
        theta: Positive variance.
        order: Number of nodes of the rule.

    Returns:
        ``const + log sum_i w_i G(z_i)`` of :func:`_frame` (the constant
        alone for a group without finite intervals), ``-inf`` if ``G``
        underflows at every node.

    References:
        [EQ-MEAS-TRC-131].

    """
    const, scale, shape = _frame(terms, theta)
    if not terms.deltas:
        return const
    nodes, weights = _unit_rule(shape, order)
    pieces = [
        math.log(w) + _log_interval_factors(u * scale, terms.chunks)
        for u, w in zip(nodes, weights, strict=True)
    ]
    return const + _log_sum_exp(pieces)


@_equation("EQ-MEAS-TRC-131")
def _logs(
    groups: Sequence[_Group], mu: float, beta: float, theta: float, order: int
) -> list[float]:
    """Return the marginal log-likelihoods of the groups at one order.

    Args:
        groups: Prepared groups.
        mu: ``log eta``.
        beta: Shape.
        theta: Positive variance.
        order: Number of nodes of the rule.

    Returns:
        One log-likelihood per group.

    References:
        [EQ-MEAS-TRC-131].

    """
    return [_group_log(_terms(g, mu, beta), theta, order) for g in groups]


@_equation("EQ-MEAS-TRC-131")
def _pair(
    groups: Sequence[_Group], mu: float, beta: float, theta: float, order: int
) -> tuple[list[float], float]:
    """Return the log-likelihoods at ``2 order`` nodes and the error estimate.

    Args:
        groups: Prepared groups.
        mu: ``log eta``.
        beta: Shape.
        theta: Variance.
        order: The smaller order ``m``.

    Returns:
        ``(logs_2m, estimate)`` with the estimate the sum over the groups of
        ``|log L_g(2m) - log L_g(m)|`` (``inf`` if a group underflows).

    References:
        [EQ-MEAS-TRC-131].

    """
    low = _logs(groups, mu, beta, theta, order)
    high = _logs(groups, mu, beta, theta, 2 * order)
    if any(not math.isfinite(v) for v in low + high):
        return high, math.inf
    return high, math.fsum(abs(a - b) for a, b in zip(high, low, strict=True))


@_equation("EQ-MEAS-TRC-131")
def _adaptive(
    groups: Sequence[_Group],
    mu: float,
    beta: float,
    theta: float,
    tolerance: float,
    max_order: int,
    start_order: int = _FIRST_ORDER,
) -> tuple[list[float], float, int]:
    """Double the order until the error estimate is below the tolerance.

    Args:
        groups: Prepared groups.
        mu: ``log eta``.
        beta: Shape.
        theta: Variance.
        tolerance: Largest accepted error estimate.
        max_order: Largest number of nodes of the rule that is returned,
            at least ``2 start_order``; the returned order is ``16 2^j``
            and never above it.
        start_order: Smallest order ``m`` of the first pair ``(m, 2m)``.

    Returns:
        ``(logs, estimate, order)`` of the last pair evaluated, with
        ``order`` the number of nodes of the returned rule; the estimate may
        be above the tolerance when ``max_order`` is reached.

    References:
        [EQ-MEAS-TRC-131].

    """
    m = start_order
    while True:
        logs, estimate = _pair(groups, mu, beta, theta, m)
        if estimate <= tolerance or 4 * m > max_order:
            return logs, estimate, 2 * m
        m *= 2


@_equation("EQ-MEAS-TRC-131")
def _check_options(tolerance: float, max_order: int) -> tuple[float, int]:
    """Validate the tolerance and the largest order.

    Args:
        tolerance: Requested error estimate.
        max_order: Largest order.

    Returns:
        The validated pair.

    Raises:
        ValueError: If the tolerance is not positive and finite or the
            largest order is not an integer from 16 to 2000. A largest order
            that is not ``16 2^j`` is rounded down to the largest such value
            (100 gives 64).

    References:
        [EQ-MEAS-TRC-131]. No mathematical equation is evaluated.

    """
    tol = _positive(tolerance, "tolerance")
    if isinstance(max_order, bool) or not isinstance(max_order, int):
        raise ValueError("max_order must be an integer")
    if not 16 <= max_order <= 2000:
        raise ValueError("max_order must lie in 16..2000")
    return tol, max_order


@dataclass(frozen=True)
class QuadratureLikelihood:
    """Marginal log-likelihood of groups by quadrature over the frailty.

    Args:
        loglik: The log-likelihood, from the rule of ``order`` nodes.
        error_estimate: Sum over the groups of the absolute difference of the
            group log-likelihoods of the rules of ``order / 2`` and ``order``
            nodes.
        order: Number of nodes of the rule used.
        n_groups: Number of groups.
        n_records: Number of records.

    References:
        [EQ-MEAS-TRC-131]. No mathematical equation is evaluated.

    """

    loglik: float
    error_estimate: float
    order: int
    n_groups: int
    n_records: int


@_equation("EQ-MEAS-TRC-131")
@_scientific_method(
    "uncertis.quadrature_frailty_loglikelihood",
    operation="measurement.traceability.frailty_marginal_loglikelihood",
)
def quadrature_frailty_loglikelihood(
    groups: Sequence[Sequence[IntervalOotRecord]],
    eta: float,
    beta: float,
    theta: float,
    *,
    tolerance: float = _DEFAULT_TOLERANCE,
    max_order: int = _DEFAULT_MAX_ORDER,
) -> QuadratureLikelihood:
    """Return the marginal log-likelihood of groups with a gamma frailty.

    The likelihood of a group is ``E_Z[prod_j (S(a_j | Z) - S(b_j | Z))]``
    for a gamma ``Z`` of mean one and variance ``theta``, computed by the rule
    of :func:`gamma_frailty_rule` with each factor in a form that does not
    cancel (derived here). The order starts at 16 nodes (compared with 8)
    and doubles until the error estimate, the summed difference of the group
    log-likelihoods of two successive orders, is at most ``tolerance``.

    Args:
        groups: One sequence of interval records per group.
        eta: Positive scale.
        beta: Positive shape.
        theta: Positive frailty variance (``theta = 0`` is the likelihood of
            :func:`uncertis.measurement.traceability.oot_interval_brownian.interval_weibull_loglikelihood`
            and is not accepted here).
        tolerance: Largest accepted error estimate, default ``1e-10``.
        max_order: Largest order of the rule that is returned, from 16 to
            2000 (default 256), rounded down to ``16 2^j`` (100 gives 64,
            so the returned order is never above ``max_order``).

    Returns:
        The log-likelihood, its error estimate and the order.

    Raises:
        ValueError: If a parameter is invalid, a group is empty, a record is
            not valid, the likelihood of a group underflows, or the error
            estimate is above the tolerance at ``max_order``.

    References:
        [EQ-MEAS-TRC-131].

    """
    scale = _positive(eta, "eta")
    shape = _positive(beta, "beta")
    var = _positive(theta, "theta")
    tol, top = _check_options(tolerance, max_order)
    prepared = _prepare(groups)
    logs, estimate, order = _adaptive(prepared, math.log(scale), shape, var, tol, top)
    if not math.isfinite(estimate):
        raise ValueError(
            "the likelihood of a group underflows at every node of the rule; "
            "the parameters are far from the data"
        )
    if estimate > tol:
        raise ValueError(
            f"the quadrature error estimate {estimate:.3g} is above the "
            f"tolerance {tol:.3g} at the largest order {order}; raise "
            "max_order or the tolerance"
        )
    return QuadratureLikelihood(
        loglik=math.fsum(logs),
        error_estimate=estimate,
        order=order,
        n_groups=len(prepared),
        n_records=sum(g.n_records for g in prepared),
    )


# --------------------------------------------------------------- scores


@_equation("EQ-MEAS-TRC-132")
def _group_scores(
    terms: _Terms, beta: float, theta: float, order: int
) -> tuple[float, float, float]:
    """Return the log-likelihood and the scores in ``mu`` and ``rho``.

    With ``phi(z) = log F(z)`` the product of the conditional record terms,
    the frailty density does not depend on ``(mu, rho)``, so the score of a
    parameter ``p`` is the mean of ``d phi / d p`` over the law of the
    frailty given the group, which the nodes of :func:`_frame` weighted by
    ``w_i G(z_i)`` approximate (derived here). The terms are ``d phi / d mu =
    -beta n_exact + z beta s - beta sum_j u_j / expm1(u_j)`` and ``d phi / d
    rho = c_rho - z beta sw + z sum_j dr_j / expm1(u_j)`` with ``u_j = z
    delta_j``.

    Args:
        terms: The parts of the group.
        beta: Shape.
        theta: Positive variance.
        order: Number of nodes of the rule.

    Returns:
        ``(log L_g, d log L_g / d mu, d log L_g / d rho)``.

    Raises:
        ValueError: If the likelihood of the group underflows at every node.

    References:
        [EQ-MEAS-TRC-132].

    """
    const, scale, shape = _frame(terms, theta)
    n_exact = terms.n_exact
    if terms.deltas:
        nodes, weights = _unit_rule(shape, order)
    else:
        # no finite interval: G = 1, the frailty given the group is gamma with
        # mean ``scale`` and both derivative terms are linear in z, so the
        # single node u = 1 gives the exact posterior mean
        nodes, weights = (1.0,), (1.0,)
    pieces: list[float] = []
    d_mu: list[float] = []
    d_rho: list[float] = []
    for u, w in zip(nodes, weights, strict=True):
        z = u * scale
        pieces.append(math.log(w) + _log_interval_factors(z, terms.chunks))
        # 1 / expm1(z delta) = -(1 + e) / e with e = expm1(-z delta)
        inv = [-(1.0 + e) / e for e in (math.expm1(-z * d) for d in terms.deltas)]
        s1 = z * math.fsum(d * v for d, v in zip(terms.deltas, inv, strict=True))
        s2 = z * math.fsum(r * v for r, v in zip(terms.drs, inv, strict=True))
        d_mu.append(-beta * n_exact + z * beta * terms.s - beta * s1)
        d_rho.append(terms.c_rho - z * beta * terms.sw + s2)
    top = max(pieces)
    if top == -math.inf:
        raise ValueError("the likelihood of a group underflows at every node")
    p = [math.exp(a - top) for a in pieces]
    total = math.fsum(p)
    ell = const + top + math.log(total)
    s_mu = math.fsum(a * b for a, b in zip(p, d_mu, strict=True)) / total
    s_rho = math.fsum(a * b for a, b in zip(p, d_rho, strict=True)) / total
    return ell, s_mu, s_rho


@_equation("EQ-MEAS-TRC-132")
def _shifted_total(parts: Sequence[_Terms], lam: float, order: int) -> float:
    """Return the quadrature log-likelihood at ``log theta = lam``.

    Args:
        parts: The parts of every group at fixed ``(mu, beta)``.
        lam: ``log theta``.
        order: Number of nodes.

    Returns:
        The summed log-likelihood (``-inf`` if a group underflows).

    References:
        [EQ-MEAS-TRC-132].

    """
    theta = math.exp(lam)
    return math.fsum(_group_log(t, theta, order) for t in parts)


@_equation("EQ-MEAS-TRC-132")
def _total_scores(
    groups: Sequence[_Group], mu: float, beta: float, theta: float, order: int
) -> tuple[float, float, float, float]:
    """Return the log-likelihood and the scores in ``(mu, rho, lambda)``.

    The score in ``lambda = log theta`` is the five-point central difference
    ``(-l(lam + 2h) + 8 l(lam + h) - 8 l(lam - h) + l(lam - 2h)) / (12 h)``
    with ``h = 0.005`` (classical formula, not read), whose truncation error
    is ``h^4 l^(5) / 30``.

    Args:
        groups: Prepared groups.
        mu: ``log eta``.
        beta: Shape.
        theta: Variance.
        order: Number of nodes.

    Returns:
        ``(ell, d ell / d mu, d ell / d rho, d ell / d lambda)``.

    Raises:
        ValueError: If the likelihood of a group underflows.

    References:
        [EQ-MEAS-TRC-132].

    """
    parts = [_terms(g, mu, beta) for g in groups]
    ell = s_mu = s_rho = 0.0
    for t in parts:
        a, b, c = _group_scores(t, beta, theta, order)
        ell += a
        s_mu += b
        s_rho += c
    lam = math.log(theta)
    h = _STEP
    f1 = _shifted_total(parts, lam + h, order)
    f2 = _shifted_total(parts, lam + 2.0 * h, order)
    g1 = _shifted_total(parts, lam - h, order)
    g2 = _shifted_total(parts, lam - 2.0 * h, order)
    s_lam = (-f2 + 8.0 * f1 - 8.0 * g1 + g2) / (12.0 * h)
    return ell, s_mu, s_rho, s_lam


@_equation("EQ-MEAS-TRC-132")
@_scientific_method(
    "uncertis.quadrature_frailty_scores",
    operation="measurement.traceability.frailty_likelihood_scores",
)
def quadrature_frailty_scores(
    groups: Sequence[Sequence[IntervalOotRecord]],
    eta: float,
    beta: float,
    theta: float,
    *,
    tolerance: float = _DEFAULT_TOLERANCE,
    max_order: int = _DEFAULT_MAX_ORDER,
) -> tuple[float, float, float]:
    """Return the scores of the quadrature log-likelihood in log parameters.

    The scores in ``(log eta, log beta)`` are the weighted means over the
    nodes of the derivatives of the logarithm of the product of the record
    terms (derived here); the score in ``log theta`` is a five-point
    difference of the quadrature log-likelihood with step 0.005 and is not
    analytic. The order is the one that
    :func:`quadrature_frailty_loglikelihood` selects at the parameters.

    Args:
        groups: One sequence of interval records per group.
        eta: Positive scale.
        beta: Positive shape.
        theta: Positive frailty variance.
        tolerance: Largest accepted error estimate of the likelihood.
        max_order: Largest order of the rule.

    Returns:
        The scores in ``(log eta, log beta, log theta)``.

    Raises:
        ValueError: As :func:`quadrature_frailty_loglikelihood`.

    References:
        [EQ-MEAS-TRC-132].

    """
    like = quadrature_frailty_loglikelihood(
        groups, eta, beta, theta, tolerance=tolerance, max_order=max_order
    )
    prepared = _prepare(groups)
    _, a, b, c = _total_scores(
        prepared, math.log(eta), float(beta), float(theta), like.order
    )
    return a, b, c


# ---------------------------------------------------- the zero-variance slope


@_equation("EQ-MEAS-TRC-133")
def _group_slope(terms: _Terms) -> float:
    """Return ``(phi'' + phi'^2) / 2`` of one group at ``z = 1``.

    With ``phi(z) = log F(z)``: an exact record gives ``phi' = 1/z - H`` and
    ``phi'' = -1/z^2``, a lower bound ``phi' = -H`` and ``phi'' = 0`` and an
    interval ``phi' = -H(L) + delta / expm1(z delta)`` and ``phi'' = -delta^2
    exp(z delta) / expm1(z delta)^2`` (derived here, the terms of the sums
    being those of :class:`_Terms`).

    Args:
        terms: The parts of the group at the parameters.

    Returns:
        ``f''(1) / (2 f(1))`` for ``f = exp(phi)``.

    References:
        [EQ-MEAS-TRC-133].

    """
    first = terms.n_exact - terms.s
    second = -float(terms.n_exact)
    for delta in terms.deltas:
        if delta > _BIG:
            continue
        e = math.expm1(delta)
        first += delta / e
        second -= delta * delta * math.exp(delta) / (e * e)
    return 0.5 * (second + first * first)


@_equation("EQ-MEAS-TRC-133")
@_scientific_method(
    "uncertis.frailty_variance_slope",
    operation="measurement.traceability.frailty_boundary_slope",
)
def frailty_variance_slope(
    groups: Sequence[Sequence[IntervalOotRecord]], eta: float, beta: float
) -> float:
    """Return the slope of the log-likelihood in theta at theta = 0.

    From ``E f(Z) = f(1) + theta f''(1) / 2 + O(theta^2)`` for a frailty of
    mean one and variance ``theta`` (derived here), the derivative of the
    log-likelihood in ``theta`` at zero is the sum over groups of ``f_g''(1) /
    (2 f_g(1))`` with ``f_g`` the product of the conditional record terms.
    The sign tells whether a positive variance can raise the likelihood at
    fixed ``(eta, beta)``; the slope does not depend on the shape of the
    frailty law, only on its mean and variance.

    Args:
        groups: One sequence of interval records per group.
        eta: Positive scale.
        beta: Positive shape.

    Returns:
        The slope ``d ell / d theta`` at ``theta = 0``.

    Raises:
        ValueError: If a parameter or a record is invalid.

    References:
        [EQ-MEAS-TRC-133].

    """
    scale = _positive(eta, "eta")
    shape = _positive(beta, "beta")
    mu = math.log(scale)
    return math.fsum(_group_slope(_terms(g, mu, shape)) for g in _prepare(groups))


# -------------------------------------------------------------------- fit


@dataclass(frozen=True)
class QuadratureFrailtyFit:
    """Maximum-likelihood Weibull fit with a gamma frailty, by quadrature.

    Args:
        eta: Conditional Weibull scale (given a frailty of one).
        beta: Conditional shape.
        theta: Frailty variance; ``0`` at the boundary.
        loglik: Marginal log-likelihood at the solution.
        covariance: Inverse observed information in ``(log eta, log beta,
            log theta)`` (``2 x 2`` in ``(log eta, log beta)`` when ``theta``
            is held or at the boundary), or ``None`` when it is not positive
            definite.
        loglik_no_frailty: Log-likelihood of the fit without frailty.
        at_boundary: Whether the maximum is at ``theta = 0``.
        theta_held: Whether ``theta`` was given and not estimated.
        n_groups: Number of groups.
        n_records: Number of records.
        gradient_norm: Largest absolute score at the solution (in the
            parameters that were estimated).
        converged: ``True`` only if every score is below ``1e-6``, the
            information is positive definite, the variance is not within
            1e-3 (in the log) of an edge of ``[1e-5, 1e3]`` and the error
            estimate of the quadrature at the solution is below the
            tolerance; at the boundary, if the fit without frailty converged
            and the slope in ``theta`` at zero is not positive.
        order: Number of nodes of the rule at the solution.
        quadrature_error: Error estimate of the quadrature at the solution
            (summed over the groups).
        n_starts: Number of starts that gave a finite log-likelihood.
        n_agree: Number of those starts that reached the best log-likelihood
            within ``1e-6`` (counted in the first run of the starts; a later
            run at a larger order starts from the solution only).
        boundary_slope: At the boundary, the slope of the log-likelihood in
            ``theta`` at zero (:func:`frailty_variance_slope`), else ``None``.
        notes: Plain statements about the fit that a user should read.

    References:
        [EQ-MEAS-TRC-134]. No mathematical equation is evaluated.

    """

    eta: float
    beta: float
    theta: float
    loglik: float
    covariance: Matrix | None
    loglik_no_frailty: float
    at_boundary: bool
    theta_held: bool
    n_groups: int
    n_records: int
    gradient_norm: float
    converged: bool
    order: int
    quadrature_error: float
    n_starts: int
    n_agree: int
    boundary_slope: float | None
    notes: tuple[str, ...]

    @property
    @_equation("EQ-MEAS-TRC-134")
    def lr_statistic(self) -> float:
        """Return twice the log-likelihood gain over the model without frailty.

        Returns:
            ``2 (loglik - loglik_no_frailty)``, never negative.

        References:
            [EQ-MEAS-TRC-134]. No mathematical equation is evaluated.

        """
        return max(2.0 * (self.loglik - self.loglik_no_frailty), 0.0)

    @_equation("EQ-MEAS-TRC-070")
    def survival(self, time: float) -> float:
        """Return the marginal in-tolerance probability of a new instrument.

        Args:
            time: Non-negative time since adjustment.

        Returns:
            ``(1 + theta H(t))^(-1 / theta)`` with ``H = (t / eta)^beta``, and
            ``exp(-H)`` for ``theta = 0`` (the Laplace transform of the gamma
            law, as in :class:`FrailtyWeibullFit`).

        Raises:
            ValueError: If the time is negative or not finite.

        References:
            [EQ-MEAS-TRC-070].

        """
        t = _non_negative(time, "time")
        h = (t / self.eta) ** self.beta
        if self.theta == 0.0:
            return math.exp(-h)
        return math.exp(-math.log1p(self.theta * h) / self.theta)


@_equation("EQ-MEAS-TRC-134")
def _boundary_fit(
    base: IntervalWeibullFit,
    n_groups: int,
    n_records: int,
    held: bool,
    slope: float | None,
    n_starts: int,
    n_agree: int,
) -> QuadratureFrailtyFit:
    """Return the solution ``theta = 0`` from the ordinary fit.

    Args:
        base: The fit of ``fit_interval_weibull`` on all the records.
        n_groups: Number of groups.
        n_records: Number of records.
        held: Whether ``theta = 0`` was requested.
        slope: The slope at zero variance, or ``None``.
        n_starts: Number of starts run.
        n_agree: Number of starts that agree with the best.

    Returns:
        A fit with ``theta = 0``.

    References:
        [EQ-MEAS-TRC-134].

    """
    cov: Matrix | None = None
    if base.covariance is not None:
        cov = tuple(tuple(r) for r in base.covariance)
    ok = base.converged
    notes: list[str] = []
    if not ok:
        notes.append("the fit without frailty did not converge")
    if not held:
        notes.append(
            "the maximum is at the boundary theta = 0: the data show no shared "
            "frailty; the parameters are those of the fit without frailty"
        )
        if slope is None:
            ok = False
            notes.append("the slope in theta at zero could not be evaluated")
        elif slope > 0.0:
            ok = False
            notes.append(
                "the slope of the log-likelihood in theta at zero is positive: "
                "a variance larger than zero may fit better, treat the boundary "
                "as unconfirmed"
            )
    return QuadratureFrailtyFit(
        eta=base.eta,
        beta=base.beta,
        theta=0.0,
        loglik=base.loglik,
        covariance=cov,
        loglik_no_frailty=base.loglik,
        at_boundary=not held,
        theta_held=held,
        n_groups=n_groups,
        n_records=n_records,
        gradient_norm=base.gradient_norm,
        converged=ok,
        order=0,
        quadrature_error=0.0,
        n_starts=n_starts,
        n_agree=n_agree,
        boundary_slope=slope,
        notes=tuple(notes),
    )


@_equation("EQ-MEAS-TRC-134")
def _evaluator_full(
    groups: Sequence[_Group], order: int
) -> Callable[[Sequence[float]], tuple[float, list[float]]]:
    """Return the objective in ``(mu, rho, lambda)`` at a fixed order.

    Args:
        groups: Prepared groups.
        order: Number of nodes of the rule.

    Returns:
        A function from the parameter vector to ``(ell, scores)``; ``-inf``
        outside the search range or when a group underflows.

    References:
        [EQ-MEAS-TRC-134].

    """

    def evaluate(v: Sequence[float]) -> tuple[float, list[float]]:
        """Return the log-likelihood and scores in ``(mu, rho, lambda)``.

        Args:
            v: ``(log eta, log beta, log theta)``.

        Returns:
            ``(ell, scores)``.

        References:
            [EQ-MEAS-TRC-134].

        """
        if not _LAMBDA_LOW <= v[2] <= _LAMBDA_HIGH:
            return -math.inf, [0.0, 0.0, 0.0]
        try:
            ell, a, b, c = _total_scores(
                groups, v[0], math.exp(v[1]), math.exp(v[2]), order
            )
        except (ValueError, OverflowError):
            return -math.inf, [0.0, 0.0, 0.0]
        if not all(math.isfinite(x) for x in (ell, a, b, c)):
            return -math.inf, [0.0, 0.0, 0.0]
        return ell, [a, b, c]

    return evaluate


@_equation("EQ-MEAS-TRC-134")
def _evaluator_held(
    groups: Sequence[_Group], theta: float, order: int
) -> Callable[[Sequence[float]], tuple[float, list[float]]]:
    """Return the objective in ``(mu, rho)`` at a held variance and order.

    Args:
        groups: Prepared groups.
        theta: Held variance.
        order: Number of nodes of the rule.

    Returns:
        A function from ``(log eta, log beta)`` to ``(ell, scores)``.

    References:
        [EQ-MEAS-TRC-134].

    """

    def evaluate(v: Sequence[float]) -> tuple[float, list[float]]:
        """Return the log-likelihood and scores in ``(mu, rho)``.

        Args:
            v: ``(log eta, log beta)``.

        Returns:
            ``(ell, scores)``.

        References:
            [EQ-MEAS-TRC-134].

        """
        beta = math.exp(v[1])
        try:
            ell = s_mu = s_rho = 0.0
            for g in groups:
                a, b, c = _group_scores(_terms(g, v[0], beta), beta, theta, order)
                ell += a
                s_mu += b
                s_rho += c
        except (ValueError, OverflowError):
            return -math.inf, [0.0, 0.0]
        if not all(math.isfinite(x) for x in (ell, s_mu, s_rho)):
            return -math.inf, [0.0, 0.0]
        return ell, [s_mu, s_rho]

    return evaluate


@_equation("EQ-MEAS-TRC-133")
@_equation("EQ-MEAS-TRC-134")
@_scientific_method(
    "uncertis.fit_quadrature_frailty",
    operation="measurement.traceability.frailty_likelihood_fit",
)
def fit_quadrature_frailty(
    groups: Sequence[Sequence[IntervalOotRecord]],
    *,
    theta: float | None = None,
    tolerance: float = _DEFAULT_TOLERANCE,
    max_order: int = _DEFAULT_MAX_ORDER,
) -> QuadratureFrailtyFit:
    """Fit a Weibull law with a shared gamma frailty by quadrature.

    The log-likelihood of :func:`quadrature_frailty_loglikelihood` is
    maximized in ``(log eta, log beta, log theta)`` by Newton iteration with
    a ridge (``_ascend`` of
    :mod:`uncertis.measurement.traceability.oot_frailty_inverse_gaussian`, through its
    multistart)
    on the scores of :func:`quadrature_frailty_scores`, from the fit without
    frailty and three values of ``theta`` (0.02, 0.3 and 1.5), at an order
    held fixed during the iteration and starting at 16 nodes. At the best
    solution the error estimate is computed at that order; if it is above the
    tolerance and the solution is sound (every score below ``1e-6`` and the
    variance away from the edges) the order doubles and the iteration
    continues from the solution (up to three times, up to ``max_order``).
    The variance is searched in ``[1e-5, 1e3]``; if no interior
    point beats the fit without frailty the maximum is reported at the
    boundary ``theta = 0`` with the parameters of
    :func:`uncertis.measurement.traceability.oot_interval_brownian.fit_interval_weibull`
    and the slope of :func:`frailty_variance_slope`. With ``theta`` given it
    is held and only ``(log eta, log beta)`` are estimated.

    Args:
        groups: One sequence of interval records per group.
        theta: Held frailty variance, non-negative, or ``None`` to estimate it.
        tolerance: Largest accepted error estimate of the quadrature.
        max_order: Largest order of the rule, from 16 to 2000.

    Returns:
        The fit; ``covariance`` is the inverse observed information.

    Raises:
        ValueError: If the groups are invalid, ``theta`` is negative, or the
            likelihood cannot be evaluated at any start.

    References:
        [EQ-MEAS-TRC-133], [EQ-MEAS-TRC-134].

    """
    prepared = _prepare(groups)
    held = None if theta is None else _non_negative(theta, "theta")
    tol, top = _check_options(tolerance, max_order)
    records = _flat_records(groups)
    base = fit_interval_weibull(records)
    n_groups = len(prepared)
    n_records = len(records)
    if held == 0.0:
        return _boundary_fit(base, n_groups, n_records, True, None, 1, 1)
    mu0 = math.log(base.eta)
    rho0 = math.log(base.beta)

    if held is not None:
        fixed = held
        order = 2 * _FIRST_ORDER
        notes: list[str] = []
        for attempt in range(_ESCALATIONS + 1):
            run = _evaluator_held(prepared, fixed, order)
            (sol, ell, grad, _), n_run, n_agree = _multistart(run, [[mu0, rho0]])
            _, estimate = _pair(prepared, sol[0], math.exp(sol[1]), fixed, order // 2)
            if (
                estimate <= tol
                or max(abs(g) for g in grad) >= _SCORE_TOLERANCE
                or 2 * order > top
                or attempt == _ESCALATIONS
            ):
                break
            order *= 2
            mu0, rho0 = sol
        cov = _covariance(_central_hessian(run, sol))
        norm = max(abs(g) for g in grad)
        ok = norm < _SCORE_TOLERANCE and cov is not None and estimate <= tol
        if norm >= _SCORE_TOLERANCE:
            notes.append("a score is not below 1e-6: the iteration did not converge")
        if cov is None:
            notes.append("the observed information is not positive definite")
        if estimate > tol:
            notes.append(
                f"the quadrature error estimate {estimate:.3g} at the solution "
                f"is above the tolerance {tol:.3g} at order {order}"
            )
        notes.append(
            "one start (the fit without frailty) for the two parameters at a "
            "held theta: a local maximum is not excluded by a second start"
        )
        return QuadratureFrailtyFit(
            eta=math.exp(sol[0]),
            beta=math.exp(sol[1]),
            theta=fixed,
            loglik=ell,
            covariance=cov,
            loglik_no_frailty=base.loglik,
            at_boundary=False,
            theta_held=True,
            n_groups=n_groups,
            n_records=n_records,
            gradient_norm=norm,
            converged=ok,
            order=order,
            quadrature_error=estimate,
            n_starts=n_run,
            n_agree=n_agree,
            boundary_slope=None,
            notes=tuple(notes),
        )

    starts = [[mu0, rho0, math.log(t0)] for t0 in (0.02, 0.3, 1.5)]
    order = 2 * _FIRST_ORDER
    best: tuple[list[float], float, list[float], bool] | None = None
    n_run = n_agree = 0
    for attempt in range(_ESCALATIONS + 1):
        run = _evaluator_full(prepared, order)
        best, runs, agree = _multistart(run, starts)
        if attempt == 0:
            n_run, n_agree = runs, agree
        sol = best[0]
        _, estimate = _pair(
            prepared, sol[0], math.exp(sol[1]), math.exp(sol[2]), order // 2
        )
        sound = (
            max(abs(g) for g in best[2]) < _SCORE_TOLERANCE
            and _LAMBDA_LOW + _EDGE < sol[2] < _LAMBDA_HIGH - _EDGE
        )
        if estimate <= tol or not sound or 2 * order > top or attempt == _ESCALATIONS:
            break
        order *= 2
        starts = [list(sol)]
    assert best is not None
    sol, ell, grad, _ = best
    slope = frailty_variance_slope(groups, base.eta, base.beta)
    interior = ell > base.loglik + 1e-9 and _LAMBDA_LOW + _EDGE < sol[2]
    if not interior:
        return _boundary_fit(base, n_groups, n_records, False, slope, n_run, n_agree)
    cov = _covariance(_central_hessian(run, sol))
    norm = max(abs(g) for g in grad)
    notes = []
    ok = True
    if norm >= _SCORE_TOLERANCE:
        ok = False
        notes.append("a score is not below 1e-6: the iteration did not converge")
    if cov is None:
        ok = False
        notes.append("the observed information is not positive definite")
    if sol[2] > _LAMBDA_HIGH - _EDGE:
        ok = False
        notes.append("theta is at the upper edge 1e3 of the search range")
    if estimate > tol:
        ok = False
        notes.append(
            f"the quadrature error estimate {estimate:.3g} at the solution is "
            f"above the tolerance {tol:.3g} at order {order}"
        )
    if n_agree < n_run:
        notes.append(
            f"{n_run - n_agree} of {n_run} starts ended at a smaller "
            "log-likelihood than the one reported"
        )
    return QuadratureFrailtyFit(
        eta=math.exp(sol[0]),
        beta=math.exp(sol[1]),
        theta=math.exp(sol[2]),
        loglik=ell,
        covariance=cov,
        loglik_no_frailty=base.loglik,
        at_boundary=False,
        theta_held=False,
        n_groups=n_groups,
        n_records=n_records,
        gradient_norm=norm,
        converged=ok,
        order=order,
        quadrature_error=estimate,
        n_starts=n_run,
        n_agree=n_agree,
        boundary_slope=None,
        notes=tuple(notes),
    )
