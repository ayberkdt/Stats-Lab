"""Sparse-grid propagation of beta and lognormal input posteriors.

:mod:`uncertis.uq.sparse_grid.posteriors` and
:mod:`uncertis.uq.sparse_grid.correlated` combine one-dimensional Gauss rules of
independent normal, uniform, gamma and Student-t inputs by the Smolyak
construction. This module adds two kinds of input and leaves both modules
unchanged. Their classes are reused, so a beta or lognormal input can be
mixed freely with the normal, uniform, gamma and Student-t kinds.

* **Beta inputs** [EQ-MEAS-GUM-130]. A beta law with shapes ``(alpha, beta)``
  on ``[a, b]`` is ``a + (b - a) U`` with ``U`` on ``[0, 1]`` and density
  ``u^(alpha - 1) (1 - u)^(beta - 1) / B(alpha, beta)``. Its Gauss rule (the
  Gauss-Jacobi rule, written here for the probability weight) is the
  eigen-decomposition of the Jacobi matrix of the three-term recurrence of its
  orthogonal polynomials (the Golub-Welsch construction, classical and not
  read). The recurrence coefficients were derived here from the classical
  Jacobi recurrence by the substitution ``u = (1 + t) / 2`` (the classical
  recurrence is not read: the coefficients below were written from it and are
  **checked** in the tests against coefficients computed from the exact
  moments by the Stieltjes procedure in rational arithmetic, which shares
  nothing with them). The ``n``-point rule integrates every polynomial of
  degree at most ``2 n - 1`` exactly; the tests check every monomial against
  the exact moments ``prod_(i < r) (alpha + i) / (alpha + beta + i)``.
* **Lognormal inputs** [EQ-MEAS-GUM-131]. ``X = exp(m + s Z)`` with
  ``Z ~ N(0, 1)``: the Gauss-Hermite rule in the log. The rule is exact for
  every polynomial of total degree at most ``2 L + 1`` in the **log** of the
  inputs, not in the inputs themselves: ``x^r = exp(r m + r s z)`` is not a
  polynomial in ``z``, so the moments ``E[X^r] = exp(r m + r^2 s^2 / 2)`` are
  approximated, with an error that falls with the level and grows with ``r s``
  (a measured table is in ADR-0323 and the tests).
* **The rule and the propagation** [EQ-MEAS-GUM-132]. The Smolyak
  combination of EQ-MEAS-GUM-084 over the latent dimensions (one per input,
  two for a Student-t input), with the nodes mapped to the values of the
  inputs and merged. For beta, normal, uniform and gamma inputs the rule is
  exact for every polynomial in the inputs of total degree at most
  ``2 L + 1``; a lognormal or a Student-t input makes the result an
  approximation. The mean and the variance are the weighted sums of
  EQ-MEAS-GUM-085 (a negative weighted variance is reported as it is, with a
  NaN standard deviation).

What is derived here, what is classical and not read, what was read: the
Smolyak combination, the Golub-Welsch construction and the Jacobi recurrence
are classical and were not read; the substitution to the unit interval, the
latent mapping and the exactness statements are derived here; no source was
read for this module. What the tests check: the recurrence against the
rational Stieltjes procedure, the rule against the exact moments of every
monomial up to degree ``2 n - 1`` (and not exact at ``2 n``), the beta
``(1, 1)`` rule against the existing uniform rule, polynomial models against
closed forms by rational arithmetic, the lognormal moments against
``exp(r m + r^2 s^2 / 2)`` with the error by level, and a non-linear model of
four inputs against a seeded Monte Carlo within four standard errors.

Where the construction loses accuracy (measured, ADR-0323). Over the grid of
shapes ``alpha, beta`` in ``{1e-3, 1e-2, 0.1, 1, 10, 1e2, 1e3, 1e4, 1e5}``
(all 81 pairs) and orders 2, 3, 5, 8, 10, 15, 20, 30, 40, the largest
relative error of the moments of degree 1 to ``2 n - 1`` is 6.9e-12 (at
``alpha = 1e-3``, ``beta = 1e5``, order 20) and that of the variance 1.9e-10
(at ``alpha = 1e5``, ``beta = 1e-3``, order 40). Outside the grid, measured
with the limits below lifted, the loss is one-sided and grows: the variance
error is 0.11 at ``(1e8, 1e-8)`` and 71 at ``(1e9, 1e-9)`` but 3.7e-16 and
1.8e-16 at the mirrored pairs, and 3.5e-14 at ``alpha = beta = 1e7``; the raw
moments of ``alpha = beta = 1e-15`` have error 4.9e-10 at order 40 (``1e-20``:
2.8e-6). The loss appears when ``beta`` is much smaller than ``alpha``: the
nodes then crowd near ``u = 1`` within the standard deviation
``sqrt(alpha beta) / s^1.5`` (1e-12 at ``(1e8, 1e-8)``), where doubles are
spaced 1.1e-16 apart. Against a 60-digit evaluation of the same Jacobi matrix
the largest absolute node error is 1.1e-16 at ``(1e5, 1e-3)`` and
``(1e-3, 1e5)`` (order 20) and 4.2e-15 at ``(1e8, 1e-8)`` (order 12), against
7.5e-18 at the mirror; the present data do not separate the rounding of the
nodes from the error of the eigenvalue solver. The raw moments of a law
concentrated near its mean hide the loss, the variance shows it. The shapes
are refused outside ``[1e-3, 1e5]``: a conservative choice, not a threshold
the data require, since it also refuses accurate pairs such as ``(1e7, 1e7)``
and ``(1e-8, 1e8)`` (variance), and its lower end is about three decades
stricter than the measurements need (``alpha = beta = 1e-6`` gives a raw
error of 8.6e-14 at order 40). :func:`beta_rule_moment_error` reports both
errors for any order and any shape inside the range.

References:
    [EQ-MEAS-GUM-130], [EQ-MEAS-GUM-131], [EQ-MEAS-GUM-132],
    [EQ-MEAS-GUM-084], [EQ-MEAS-GUM-085], [EQ-MEAS-GUM-091].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.numerics.linalg import symmetric_eigen
from uncertis.uq.sparse_grid.correlated import (
    GammaPosterior,
    StudentTPosterior,
    _output,
    gauss_laguerre_rule,
)
from uncertis.uq.sparse_grid.posteriors import (
    _MAX_INPUTS,
    _MAX_POINTS,
    NormalPosterior,
    SparseGridOutput,
    SparseGridRule,
    UniformPosterior,
    _check_level,
    _hermite,
    _indices,
    _legendre,
)

__all__ = [
    "BetaPosterior",
    "LognormalPosterior",
    "beta_gauss_rule",
    "beta_recurrence",
    "beta_rule_moment_error",
    "beta_lognormal_sparse_grid_rule",
    "propagate_beta_lognormal_sparse_grid",
]

_MAX_ORDER = 40
_MAX_LATENT = 12
_MAX_SHAPE = 1e5
_MIN_SHAPE = 1e-3


@dataclass(frozen=True)
class BetaPosterior:
    """A beta posterior of one input on ``[lower, upper]``.

    The density is ``u^(alpha - 1) (1 - u)^(beta - 1) / B(alpha, beta)`` in
    ``u = (x - lower) / (upper - lower)``, with mean
    ``lower + (upper - lower) alpha / (alpha + beta)``.

    Args:
        alpha: First shape, at least ``1e-3`` and at most ``1e5``.
        beta: Second shape, at least ``1e-3`` and at most ``1e5``.
        lower: Lower end of the support (default 0).
        upper: Upper end, at least ``lower`` (default 1; equal ends are the
            constant).

    Raises:
        TypeError: If a value is not a real number (a bool included).
        ValueError: If a value is not finite, a shape is outside
            ``[1e-3, 1e5]``, or ``upper < lower``.

    References:
        [EQ-MEAS-GUM-130]. No mathematical equation is evaluated.

    """

    alpha: float
    beta: float
    lower: float = 0.0
    upper: float = 1.0

    @_equation("EQ-MEAS-GUM-130")
    def __post_init__(self) -> None:
        """Validate the parameters.

        Raises:
            TypeError: If a value is not a real number (a bool included).
            ValueError: If a value is not finite, a shape is outside
                ``[1e-3, 1e5]``, or ``upper < lower``.

        References:
            [EQ-MEAS-GUM-130]. No mathematical equation is evaluated.

        """
        a = require_finite_real(self.alpha, name="alpha")
        b = require_finite_real(self.beta, name="beta")
        lo = require_finite_real(self.lower, name="lower")
        up = require_finite_real(self.upper, name="upper")
        if a <= 0.0 or b <= 0.0:
            raise ValueError("alpha and beta must be positive")
        if a > _MAX_SHAPE or b > _MAX_SHAPE:
            raise ValueError(f"alpha and beta must not exceed {_MAX_SHAPE:g}")
        if a < _MIN_SHAPE or b < _MIN_SHAPE:
            raise ValueError(f"alpha and beta must be at least {_MIN_SHAPE:g}")
        if up < lo:
            raise ValueError("upper must not be below lower")
        object.__setattr__(self, "alpha", a)
        object.__setattr__(self, "beta", b)
        object.__setattr__(self, "lower", lo)
        object.__setattr__(self, "upper", up)


@dataclass(frozen=True)
class LognormalPosterior:
    """A lognormal posterior ``exp(log_mean + log_sd Z)`` of one positive input.

    Args:
        log_mean: Mean ``m`` of the log.
        log_sd: Standard deviation ``s`` of the log, at least zero (zero is
            the constant ``exp(m)``).

    Raises:
        TypeError: If a value is not a real number (a bool included).
        ValueError: If a value is not finite or ``log_sd`` is negative.

    References:
        [EQ-MEAS-GUM-131]. No mathematical equation is evaluated.

    """

    log_mean: float
    log_sd: float

    @_equation("EQ-MEAS-GUM-131")
    def __post_init__(self) -> None:
        """Validate the parameters.

        Raises:
            TypeError: If a value is not a real number (a bool included).
            ValueError: If a value is not finite or ``log_sd`` is negative.

        References:
            [EQ-MEAS-GUM-131]. No mathematical equation is evaluated.

        """
        m = require_finite_real(self.log_mean, name="log_mean")
        s = require_finite_real(self.log_sd, name="log_sd")
        if s < 0.0:
            raise ValueError("log_sd must not be negative")
        object.__setattr__(self, "log_mean", m)
        object.__setattr__(self, "log_sd", s)


BetaLognormalPosterior = (
    NormalPosterior
    | UniformPosterior
    | GammaPosterior
    | StudentTPosterior
    | BetaPosterior
    | LognormalPosterior
)


@_equation("EQ-MEAS-GUM-130")
def _check_order_shapes(order: int, alpha: float, beta: float) -> tuple[float, float]:
    """Validate the arguments of a beta rule.

    Args:
        order: Number of nodes.
        alpha: First shape.
        beta: Second shape.

    Returns:
        The two shapes as finite positive floats.

    Raises:
        TypeError: If a shape is not a real number (a bool included).
        ValueError: If ``order`` is not an integer from 1 to 40 or a shape is
            not a positive finite number.

    References:
        [EQ-MEAS-GUM-130]. No mathematical equation is evaluated.

    """
    if isinstance(order, bool) or not isinstance(order, int):
        raise ValueError("order must be an integer")
    if not 1 <= order <= _MAX_ORDER:
        raise ValueError(f"order must lie between 1 and {_MAX_ORDER}")
    a = require_finite_real(alpha, name="alpha")
    b = require_finite_real(beta, name="beta")
    if a <= 0.0 or b <= 0.0:
        raise ValueError("alpha and beta must be positive")
    if a > _MAX_SHAPE or b > _MAX_SHAPE:
        raise ValueError(f"alpha and beta must not exceed {_MAX_SHAPE:g}")
    if a < _MIN_SHAPE or b < _MIN_SHAPE:
        raise ValueError(f"alpha and beta must be at least {_MIN_SHAPE:g}")
    return a, b


@_equation("EQ-MEAS-GUM-130")
@_scientific_method(
    "uncertis.beta_recurrence",
    operation="uq.sparse_grid.orthogonal_recurrence_coefficients",
)
def beta_recurrence(
    order: int, alpha: float, beta: float
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the recurrence coefficients of the monic beta polynomials.

    For the ``Beta(alpha, beta)`` law on ``[0, 1]`` the monic orthogonal
    polynomials satisfy ``x p_k = p_(k+1) + a_k p_k + c_k p_(k-1)`` with
    ``a_0 = alpha / s`` (the mean), ``s = alpha + beta``, and, for
    ``k >= 1``,
    ``a_k = 1/2 + (alpha - beta) (s - 2) / (2 (2 k + s - 2) (2 k + s))``,
    ``c_1 = alpha beta / (s^2 (s + 1))`` and, for ``k >= 2``,
    ``c_k = k (k + alpha - 1) (k + beta - 1) (k + s - 2) /
    ((2 k + s - 2)^2 (2 k + s - 1) (2 k + s - 3))``.
    They come from the classical Jacobi recurrence on ``[-1, 1]`` (not read)
    by ``u = (1 + t) / 2``, with the cancellation at ``k = 1`` done by hand,
    and are checked in the tests against the Stieltjes procedure on the exact
    moments.

    Args:
        order: Number of coefficients, 1 to 40 (``a_0, ..., a_(order-1)``
            and ``c_1, ..., c_(order-1)``).
        alpha: First shape, positive and finite.
        beta: Second shape, positive and finite.

    Returns:
        ``(a, c)`` with ``a`` of length ``order`` and ``c`` of length
        ``order - 1``.

    Raises:
        TypeError: If a shape is not a real number (a bool included).
        ValueError: If ``order`` is not an integer from 1 to 40 or a shape is
            not a positive finite number.

    Equation:
        [EQ-MEAS-GUM-130].

    References:
        [EQ-MEAS-GUM-130]; classical (Jacobi), not read.

    """
    a_shape, b_shape = _check_order_shapes(order, alpha, beta)
    return _recurrence_coefficients(order, a_shape, b_shape)


@_equation("EQ-MEAS-GUM-130")
def _recurrence_coefficients(
    order: int, alpha: float, beta: float
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Compute the recurrence coefficients of the monic beta polynomials.

    Args:
        order: Number of diagonal coefficients.
        alpha: First shape (validated).
        beta: Second shape (validated).

    Returns:
        The diagonal ``a_k`` and the squared off-diagonal ``c_k``.

    Equation:
        [EQ-MEAS-GUM-130].

    References:
        [EQ-MEAS-GUM-130]; classical (Jacobi), not read.

    """
    s = alpha + beta
    diag = [alpha / s]
    off: list[float] = []
    for k in range(1, order):
        diag.append(
            0.5 + (alpha - beta) * (s - 2.0) / (2.0 * (s + (2 * k - 2)) * (s + 2 * k))
        )
        if k == 1:
            off.append(alpha * beta / (s * s * (s + 1.0)))
        else:
            num = k * (alpha + (k - 1)) * (beta + (k - 1)) * (s + (k - 2))
            den = (s + (2 * k - 2)) ** 2 * (s + (2 * k - 1)) * (s + (2 * k - 3))
            off.append(num / den)
    return tuple(diag), tuple(off)


@_equation("EQ-MEAS-GUM-091")
@_equation("EQ-MEAS-GUM-130")
def _orthonormal(
    diag: Sequence[float], off: Sequence[float], x: float, order: int
) -> tuple[float, float, float]:
    """Evaluate the orthonormal beta polynomials and their weight sum.

    The orthonormal polynomials satisfy ``b_(k+1) q_(k+1) = (x - a_k) q_k -
    b_k q_(k-1)`` with ``b_k = sqrt(c_k)``.

    Args:
        diag: The coefficients ``a_k``.
        off: The squared off-diagonal coefficients ``c_k`` (``k >= 1``).
        x: Point.
        order: Highest degree ``n``.

    Returns:
        ``(q_n(x), q_n'(x), sum_(k < n) q_k(x)^2)``.

    Equation:
        [EQ-MEAS-GUM-130].

    References:
        [EQ-MEAS-GUM-130], [EQ-MEAS-GUM-091].

    """
    previous, current = 0.0, 1.0
    d_previous, d_current = 0.0, 0.0
    total = 0.0
    for k in range(order):
        total += current * current
        b_next = math.sqrt(off[k])
        b_here = math.sqrt(off[k - 1]) if k else 0.0
        new = ((x - diag[k]) * current - b_here * previous) / b_next
        d_new = ((x - diag[k]) * d_current + current - b_here * d_previous) / b_next
        previous, current = current, new
        d_previous, d_current = d_current, d_new
    return current, d_current, total


@cache
@_equation("EQ-LINALG-005")
@_equation("EQ-MEAS-GUM-130")
def _beta_rule(
    order: int, alpha: float, beta: float
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Compute the Gauss rule of the ``Beta(alpha, beta)`` law (cached).

    Args:
        order: Number of nodes, 1 to 40.
        alpha: First shape, a positive float.
        beta: Second shape, a positive float.

    Returns:
        Ascending nodes in ``[0, 1]`` and weights that add up to one.

    Equation:
        [EQ-MEAS-GUM-130].

    References:
        [EQ-MEAS-GUM-130], [EQ-LINALG-005]; classical (Golub and Welsch), not
        read.

    """
    # The recurrence needs c_k for k up to order, so one more coefficient.
    diag, off = _recurrence_coefficients(order + 1, alpha, beta)
    if order == 1:
        return (diag[0],), (1.0,)
    matrix = [[0.0] * order for _ in range(order)]
    for k in range(order):
        matrix[k][k] = diag[k]
    for k in range(1, order):
        matrix[k - 1][k] = matrix[k][k - 1] = math.sqrt(off[k - 1])
    values, _ = symmetric_eigen(tuple(tuple(row) for row in matrix))
    nodes = []
    for x in values:
        for _ in range(3):
            q, dq, _ = _orthonormal(diag, off, x, order)
            if dq == 0.0:
                break
            step = q / dq
            if not math.isfinite(step) or not 0.0 < x - step < 1.0:
                break
            x -= step
        nodes.append(x)
    nodes.sort()
    weights = [1.0 / _orthonormal(diag, off, x, order)[2] for x in nodes]
    total = math.fsum(weights)
    return tuple(nodes), tuple(w / total for w in weights)


@_equation("EQ-LINALG-005")
@_equation("EQ-MEAS-GUM-130")
@_scientific_method(
    "uncertis.beta_gauss_rule", operation="uq.sparse_grid.gauss_quadrature_rule"
)
def beta_gauss_rule(
    order: int, alpha: float, beta: float
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the Gauss rule of the ``Beta(alpha, beta)`` law on ``[0, 1]``.

    The nodes are the eigenvalues of the symmetric tridiagonal Jacobi matrix
    with diagonal ``a_k`` and off-diagonal ``sqrt(c_k)`` of
    :func:`beta_recurrence`, polished by Newton steps on the orthonormal
    polynomial of degree ``order``; the weight of a node is
    ``1 / sum_(k < order) q_k(x)^2``, normalised to add up to one.

    Args:
        order: Number of nodes, 1 to 40.
        alpha: First shape, at least ``1e-3`` and at most ``1e5``.
        beta: Second shape, at least ``1e-3`` and at most ``1e5``.

    Returns:
        Ascending nodes in ``[0, 1]`` and positive weights that add up to
        one; the rule is exact for ``E[g(U)]`` with ``g`` a polynomial of
        degree at most ``2 order - 1``, up to the accuracy reported by
        :func:`beta_rule_moment_error`.

    Raises:
        TypeError: If a shape is not a real number (a bool included).
        ValueError: If ``order`` is not an integer from 1 to 40 or a shape is
            not a positive finite number.

    Equation:
        [EQ-MEAS-GUM-130].

    References:
        [EQ-MEAS-GUM-130], [EQ-LINALG-005]; classical (Golub and Welsch), not
        read.

    """
    a, b = _check_order_shapes(order, alpha, beta)
    return _beta_rule(order, a, b)


@_equation("EQ-MEAS-GUM-130")
@_scientific_method(
    "uncertis.beta_rule_moment_error",
    operation="uq.sparse_grid.gauss_rule_moment_error",
)
def beta_rule_moment_error(
    order: int, alpha: float, beta: float
) -> tuple[float, float]:
    """Measure how well a beta Gauss rule reproduces its moments.

    Compares ``sum_i w_i x_i^r`` with the exact moment
    ``E[U^r] = prod_(i < r) (alpha + i) / (alpha + beta + i)`` for
    ``r = 1, ..., 2 order - 1`` (the denominator is floored at ``1e-300``
    where the exact moment underflows) and the central second moment
    ``sum_i w_i (x_i - mean)^2`` with the exact variance
    ``alpha beta / (s^2 (s + 1))``, ``s = alpha + beta``. The second error is
    the one that shows the crowding of the nodes near ``u = 1`` when ``beta`` is
    much smaller than ``alpha`` (raw moments of a law concentrated there hide
    it). It is the diagnostic of the accuracy of the rule, which is lost where
    the nodes crowd closer together than the doubles near 1 can resolve.

    Args:
        order: Number of nodes, 1 to 40.
        alpha: First shape, at least ``1e-3`` and at most ``1e5``.
        beta: Second shape, at least ``1e-3`` and at most ``1e5``.

    Returns:
        ``(raw, central)``: the largest relative error of the moments of
        degree 1 to ``2 order - 1`` and the relative error of the variance
        (zero for ``order = 1``, a rule with a single node, whose variance is
        not meant to match).

    Raises:
        TypeError: If a shape is not a real number (a bool included).
        ValueError: If ``order`` is not an integer from 1 to 40 or a shape is
            not a number from ``1e-3`` to ``1e5``.

    Equation:
        [EQ-MEAS-GUM-130].

    References:
        [EQ-MEAS-GUM-130]; the exact moments are the classical beta moments
        (not read), derived here from the density.

    """
    a, b = _check_order_shapes(order, alpha, beta)
    nodes, weights = _beta_rule(order, a, b)
    exact = 1.0
    worst = 0.0
    for r in range(1, 2 * order):
        exact *= (a + (r - 1)) / (a + b + (r - 1))
        got = math.fsum(w * x**r for x, w in zip(nodes, weights, strict=True))
        worst = max(worst, abs(got - exact) / max(exact, 1e-300))
    if order == 1:
        return worst, 0.0
    mean = math.fsum(w * x for x, w in zip(nodes, weights, strict=True))
    var = math.fsum(w * (x - mean) ** 2 for x, w in zip(nodes, weights, strict=True))
    s = a + b
    exact_var = a * b / (s * s * (s + 1.0))
    return worst, abs(var - exact_var) / exact_var


_Dim = tuple[Literal["n", "u", "g", "b"], float, float]


@_equation("EQ-MEAS-GUM-084")
@_equation("EQ-MEAS-GUM-091")
@_equation("EQ-MEAS-GUM-130")
@_equation("EQ-MEAS-GUM-132")
def _latent_rule(dim: _Dim, order: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the standard rule of one latent dimension.

    Args:
        dim: ``("n", 0, 0)`` standard normal, ``("u", 0, 0)`` uniform on
            ``[-1, 1]``, ``("g", shape, 0)`` gamma with unit scale or
            ``("b", alpha, beta)`` beta on ``[0, 1]``.
        order: Number of Gauss points.

    Returns:
        Nodes and probability weights.

    Equation:
        [EQ-MEAS-GUM-132].

    References:
        [EQ-MEAS-GUM-132], [EQ-MEAS-GUM-084], [EQ-MEAS-GUM-091],
        [EQ-MEAS-GUM-130].

    """
    kind, p, q = dim
    if kind == "n":
        return _hermite(order)
    if kind == "u":
        return _legendre(order)
    if kind == "g":
        return gauss_laguerre_rule(order, p)
    return _beta_rule(order, p, q)


@_equation("EQ-MEAS-GUM-092")
@_equation("EQ-MEAS-GUM-132")
def _latent_dimensions(inputs: Sequence[BetaLognormalPosterior]) -> list[_Dim]:
    """List the latent dimensions of the inputs in order.

    Args:
        inputs: The input posteriors.

    Returns:
        One entry per latent dimension: a normal dimension for a normal or a
        lognormal input, a uniform, gamma or beta dimension for that family,
        and a normal and a gamma dimension (shape ``dof / 2``) for a Student
        ``t`` input.

    Equation:
        [EQ-MEAS-GUM-132].

    References:
        [EQ-MEAS-GUM-132], [EQ-MEAS-GUM-092].

    """
    out: list[_Dim] = []
    for post in inputs:
        if isinstance(post, (NormalPosterior, LognormalPosterior)):
            out.append(("n", 0.0, 0.0))
        elif isinstance(post, UniformPosterior):
            out.append(("u", 0.0, 0.0))
        elif isinstance(post, GammaPosterior):
            out.append(("g", post.shape, 0.0))
        elif isinstance(post, BetaPosterior):
            out.append(("b", post.alpha, post.beta))
        else:
            out.append(("n", 0.0, 0.0))
            out.append(("g", 0.5 * post.dof, 0.0))
    return out


@_equation("EQ-MEAS-GUM-092")
@_equation("EQ-MEAS-GUM-131")
@_equation("EQ-MEAS-GUM-132")
def _map_point(
    inputs: Sequence[BetaLognormalPosterior], latent: Sequence[float]
) -> tuple[float, ...]:
    """Map a latent node to the values of the inputs.

    Args:
        inputs: The input posteriors.
        latent: One coordinate per latent dimension.

    Returns:
        Normal ``m + s z``, uniform ``mid + half z``, gamma ``scale g``,
        beta ``lower + (upper - lower) u``, lognormal ``exp(m + s z)`` and
        Student ``t`` ``c + s z / sqrt(g / (dof / 2))`` values.

    Raises:
        ValueError: If a lognormal node overflows.

    Equation:
        [EQ-MEAS-GUM-132].

    References:
        [EQ-MEAS-GUM-132], [EQ-MEAS-GUM-131], [EQ-MEAS-GUM-092].

    """
    out: list[float] = []
    position = 0
    for post in inputs:
        if isinstance(post, NormalPosterior):
            out.append(post.mean + post.sd * latent[position])
            position += 1
        elif isinstance(post, LognormalPosterior):
            try:
                out.append(math.exp(post.log_mean + post.log_sd * latent[position]))
            except OverflowError as exc:
                raise ValueError("a lognormal node overflows") from exc
            position += 1
        elif isinstance(post, UniformPosterior):
            mid = 0.5 * (post.lower + post.upper)
            half = 0.5 * (post.upper - post.lower)
            out.append(mid + half * latent[position])
            position += 1
        elif isinstance(post, GammaPosterior):
            out.append(post.scale * latent[position])
            position += 1
        elif isinstance(post, BetaPosterior):
            out.append(post.lower + (post.upper - post.lower) * latent[position])
            position += 1
        else:
            z, g = latent[position], latent[position + 1]
            precision = g / (0.5 * post.dof)
            out.append(post.location + post.scale * z / math.sqrt(precision))
            position += 2
    return tuple(out)


@_equation("EQ-MEAS-GUM-084")
@_equation("EQ-MEAS-GUM-132")
def _smolyak(
    dims: Sequence[_Dim], level: int
) -> tuple[dict[tuple[float, ...], float], int]:
    """Combine the one-dimensional rules of the latent dimensions.

    Args:
        dims: Family and shapes of each latent dimension.
        level: The level ``L``.

    Returns:
        The merged latent nodes with their weights and the number of tensor
        products combined.

    Raises:
        ValueError: If a term or the rule has more than 400000 nodes.

    Equation:
        [EQ-MEAS-GUM-132].

    References:
        [EQ-MEAS-GUM-132], [EQ-MEAS-GUM-084]; classical (Smolyak), not read.

    """
    d = len(dims)
    q = level + d
    merged: dict[tuple[float, ...], float] = {}
    terms = 0
    for size in range(max(d, q - d + 1), q + 1):
        coefficient = (-1) ** (q - size) * math.comb(d - 1, q - size)
        for k in _indices(size, d):
            terms += 1
            points: list[tuple[tuple[float, ...], float]] = [((), float(coefficient))]
            for dim, kj in zip(dims, k, strict=True):
                nodes, weights = _latent_rule(dim, kj)
                points = [
                    ((*pt, x), w * u)
                    for pt, w in points
                    for x, u in zip(nodes, weights, strict=True)
                ]
                if len(points) > _MAX_POINTS:
                    raise ValueError(f"a term has more than {_MAX_POINTS} nodes")
            for pt, w in points:
                merged[pt] = merged.get(pt, 0.0) + w
            if len(merged) > _MAX_POINTS:
                raise ValueError(f"the rule has more than {_MAX_POINTS} nodes")
    return merged, terms


@_equation("EQ-MEAS-GUM-084")
@_equation("EQ-MEAS-GUM-130")
@_equation("EQ-MEAS-GUM-131")
@_equation("EQ-MEAS-GUM-132")
@_scientific_method(
    "uncertis.beta_lognormal_sparse_grid_rule",
    operation="numerics.quadrature.sparse_grid_rule",
)
def beta_lognormal_sparse_grid_rule(
    inputs: Sequence[BetaLognormalPosterior], level: int
) -> SparseGridRule:
    """Build the sparse-grid rule of independent beta, lognormal and other inputs.

    The Smolyak combination of EQ-MEAS-GUM-084 over the latent dimensions
    (one per input, two for a Student ``t`` input), mapped to the values of
    the inputs; nodes that coincide after the map are merged.

    Args:
        inputs: One to ten input posteriors (:class:`BetaPosterior`,
            :class:`LognormalPosterior`, :class:`NormalPosterior`,
            :class:`UniformPosterior`, :class:`GammaPosterior` or
            :class:`StudentTPosterior`) with at most twelve latent
            dimensions in all.
        level: Level ``L`` from 0 to 12; the rule is exact for every
            polynomial of total degree at most ``2 L + 1`` in the inputs of a
            beta, normal, uniform or gamma family. A lognormal input is exact
            only for polynomials in its log, and a Student ``t`` input only
            approximately.

    Returns:
        The merged rule, with one coordinate per input.

    Raises:
        ValueError: If the inputs or the level are invalid, a lognormal node
            overflows, or the rule would have more than 400000 nodes.

    Equation:
        [EQ-MEAS-GUM-132].

    References:
        [EQ-MEAS-GUM-132], [EQ-MEAS-GUM-084], [EQ-MEAS-GUM-130],
        [EQ-MEAS-GUM-131].

    """
    _check_level(level)
    posts = tuple(inputs)
    if not 1 <= len(posts) <= _MAX_INPUTS:
        raise ValueError(f"between 1 and {_MAX_INPUTS} inputs are required")
    kinds = (
        NormalPosterior,
        UniformPosterior,
        GammaPosterior,
        StudentTPosterior,
        BetaPosterior,
        LognormalPosterior,
    )
    if not all(isinstance(p, kinds) for p in posts):
        raise ValueError(
            "every input must be a normal, uniform, gamma, Student t, beta or "
            "lognormal posterior"
        )
    dims = _latent_dimensions(posts)
    if len(dims) > _MAX_LATENT:
        raise ValueError(f"at most {_MAX_LATENT} latent dimensions are allowed")
    latent, terms = _smolyak(dims, level)
    merged: dict[tuple[float, ...], float] = {}
    for point, weight in latent.items():
        key = _map_point(posts, point)
        merged[key] = merged.get(key, 0.0) + weight
    keys = sorted(merged)
    return SparseGridRule(tuple(keys), tuple(merged[k] for k in keys), level, terms)


@_equation("EQ-MEAS-GUM-085")
@_equation("EQ-MEAS-GUM-132")
@_scientific_method(
    "uncertis.propagate_beta_lognormal_sparse_grid",
    operation="uq.sparse_grid.propagate_independent_posteriors",
)
def propagate_beta_lognormal_sparse_grid(
    model: Callable[..., float],
    inputs: Sequence[BetaLognormalPosterior],
    level: int = 3,
) -> SparseGridOutput:
    """Propagate independent beta, lognormal and other posteriors.

    Args:
        model: Function of ``len(inputs)`` real arguments.
        inputs: One to ten independent input posteriors.
        level: Level ``L``, 0 to 12.

    Returns:
        The mean and the variance of the output as weighted sums over the
        merged nodes. With beta, normal, uniform and gamma inputs only, the
        mean is exact for a polynomial model of total degree at most
        ``2 L + 1`` and the variance for one of degree at most ``L``; a
        lognormal or Student ``t`` input makes the result an approximation
        whose error falls with the level.

    Raises:
        ValueError: If the rule cannot be built or the model returns a value
            that is not a finite real number.

    Equation:
        [EQ-MEAS-GUM-132].

    References:
        [EQ-MEAS-GUM-132], [EQ-MEAS-GUM-085].

    """
    return _output(model, beta_lognormal_sparse_grid_rule(inputs, level), level)
