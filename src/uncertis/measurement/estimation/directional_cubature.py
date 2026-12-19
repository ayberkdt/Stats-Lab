"""Directional positive Gaussian cubature: a fine line rule times a coarse rest.

When the nonlinearity of a map is dominated by its dependence on one linear
combination of the state, an isotropic rule of a given degree spends most of
its points on directions in which the map is nearly linear. This module builds
rules for ``N(0, I_n)`` that put a Gauss-Hermite rule of ``m`` points along one
unit direction ``u`` and a positive low-degree rule of
:mod:`uncertis.measurement.estimation.positive_cubature` on the ``(n - 1)``-dimensional
orthogonal complement of ``u`` [EQ-MEAS-FUS-156].

The construction (product rules in rotated coordinates are classical; the
choice of the direction and the pairing with the positive complement rule are
derived here). With ``alpha = u'z`` and ``y = B'z``, where the columns of ``B``
are an orthonormal basis of the complement of ``u``, the variables ``alpha``
and ``y`` are independent, ``alpha ~ N(0, 1)`` and ``y ~ N(0, I_(n-1))``. The
nodes are ``a_i u + B y_j`` with weights ``w_i v_j``, where ``(a_i, w_i)`` is
the probabilists' Gauss-Hermite rule of ``m`` points and ``(y_j, v_j)`` is
``positive_gaussian_rule(n - 1, complement_degree)``. All weights are positive
and sum to one, there are ``m`` times as many points as the complement rule,
and the rule is exact for every ``f(z) = p(u'z) q(B'z)`` with ``deg p <= 2 m -
1`` and ``deg q <= complement_degree``. Consequently it is exact for every
polynomial of total degree at most ``complement_degree`` when ``2 m - 1 >=
complement_degree``, and for every polynomial in ``u'z`` alone of degree at
most ``2 m - 1``. Exactness is for polynomials only; the benefit is accuracy
on integrands whose strong nonlinearity lies along ``u``
(:mod:`uncertis.engineering.aerospace.orbit_uncertainty`).

:func:`directional_cubature_transform` whitens the direction with the Cholesky
factor of the covariance, ``u = L' g / ||L' g||``, where ``g`` is the gradient
of the scalar quantity that drives the nonlinearity, and propagates the mean and
covariance exactly as :func:`uncertis.measurement.positive_cubature_transform`.

Not provided: a direction chosen automatically from ``f`` (the gradient is an
input), several strong directions, and rules above the dimension limits of the
complement rule (31 for degree five, 20 for degree seven, taken for ``n - 1``).

References:
    [EQ-MEAS-FUS-156], [EQ-MEAS-FUS-155], [EQ-MEAS-FUS-152],
    [EQ-MEAS-FUS-153], [REF-GOLUB-WELSCH-1969].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method, source
from uncertis.measurement.estimation._shared import vec as _vector
from uncertis.measurement.estimation.cubature_seventh_degree import _checked
from uncertis.measurement.estimation.positive_cubature import (
    PositiveCubatureMoments,
    positive_gaussian_rule,
)
from uncertis.measurement.estimation.unscented_smoother import _moments
from uncertis.numerics.linalg import cholesky_semidefinite
from uncertis.numerics.linalg.dense import Matrix, Vector

__all__ = [
    "DirectionalRule",
    "directional_cubature_transform",
    "directional_gaussian_rule",
]

_MAX_LINE_POINTS = 100


@dataclass(frozen=True)
class DirectionalRule:
    """Points and positive weights of a directional rule for ``N(0, I_n)``.

    Attributes:
        points: The points ``a_i u + B y_j``.
        weights: Their weights ``w_i v_j``, all positive, summing to one.
        direction: The unit direction ``u``.
        line_points: ``m``, the number of Gauss-Hermite points along ``u``.
        complement_degree: Degree of the positive rule on the complement.
        construction: A short description of the product.

    References:
        [EQ-MEAS-FUS-156].

    """

    points: tuple[Vector, ...]
    weights: Vector
    direction: Vector
    line_points: int
    complement_degree: int
    construction: str


@cache
@_equation("EQ-MEAS-FUS-156")
@source("REF-GOLUB-WELSCH-1969", where=None, relation="background")
def _gauss_hermite(order: int) -> tuple[Vector, Vector]:
    """Return probabilists' Gauss-Hermite nodes and weights by Newton's method.

    The nodes are the zeros of the orthonormal Hermite polynomial ``h_n``
    (three-term recurrence ``h_(k+1) = sqrt(2 / (k + 1)) x h_k - sqrt(k / (k +
    1)) h_(k-1)`` for the weight ``exp(-x^2)``), found from asymptotic initial
    guesses and deflation, then rescaled by ``sqrt(2)``.

    Args:
        order: Number of nodes, 1 to 100.

    Returns:
        Ascending nodes, exactly symmetric, and positive weights summing to
        one.

    References:
        [EQ-MEAS-FUS-156], [REF-GOLUB-WELSCH-1969]. Classical.

    """
    n = order
    half = (n + 1) // 2
    zeros: list[float] = []
    z = 0.0
    for i in range(half):
        if i == 0:
            z = math.sqrt(2.0 * n + 1.0) - 1.85575 * (2.0 * n + 1.0) ** (-1.0 / 6.0)
        elif i == 1:
            z -= 1.14 * n**0.426 / z
        elif i == 2:
            z = 1.86 * z - 0.86 * zeros[0]
        elif i == 3:
            z = 1.91 * z - 0.91 * zeros[1]
        else:
            z = 2.0 * z - zeros[i - 2]
        derivative = 1.0
        for _ in range(100):
            p_prev, p_cur = 0.0, math.pi**-0.25
            for k in range(n):
                p_prev, p_cur = (
                    p_cur,
                    math.sqrt(2.0 / (k + 1)) * z * p_cur
                    - math.sqrt(k / (k + 1.0)) * p_prev,
                )
            derivative = math.sqrt(2.0 * n) * p_prev
            step = p_cur / derivative
            z -= step
            if abs(step) < 1e-14 * max(1.0, abs(z)):
                break
        zeros.append(z)
    odd = n % 2 == 1
    if odd:
        zeros[-1] = 0.0
    # Weights from the Christoffel-Darboux form 1 / sum_(k<n) h_k(x)^2.
    weights: list[float] = []
    for z in zeros:
        values = [math.pi**-0.25]
        values.append(math.sqrt(2.0) * z * values[0])
        for k in range(1, n - 1):
            values.append(
                math.sqrt(2.0 / (k + 1)) * z * values[k]
                - math.sqrt(k / (k + 1.0)) * values[k - 1]
            )
        weights.append(1.0 / math.fsum(v * v for v in values[:n]))
    outer = n // 2
    full_nodes = [-x for x in zeros[:outer]] + ([0.0] if odd else [])
    full_nodes += list(reversed(zeros[:outer]))
    full_weights = weights[:outer] + ([weights[-1]] if odd else [])
    full_weights += list(reversed(weights[:outer]))
    # The recurrence is for exp(-x^2); the probabilists' weight needs sqrt(2).
    scale = math.sqrt(2.0)
    total = math.fsum(full_weights)
    return (
        tuple(scale * x for x in full_nodes),
        tuple(w / total for w in full_weights),
    )


@_equation("EQ-MEAS-FUS-156")
def _complement_basis(u: Vector) -> list[Vector]:
    """Return an orthonormal basis of the orthogonal complement of ``u``.

    Args:
        u: A unit vector of length ``n >= 2``.

    Returns:
        ``n - 1`` unit vectors: columns 2 to ``n`` of the Householder
        reflection ``H = I - 2 v v' / v'v`` with ``v = u + s e_1`` and ``s``
        the sign of ``u_1`` (one for zero). ``H e_1 = -s u``, so the other
        columns are orthonormal and orthogonal to ``u``; ``u = +-e_1`` gives
        ``e_2, ..., e_n``.

    References:
        [EQ-MEAS-FUS-156]. Classical (Householder reflection).

    """
    n = len(u)
    sign = -1.0 if u[0] < 0.0 else 1.0
    v = [sign if j == 0 else 0.0 for j in range(n)]
    v = [u[j] + v[j] for j in range(n)]
    vv = math.fsum(c * c for c in v)
    basis: list[Vector] = []
    for col in range(1, n):
        basis.append(
            tuple(
                (1.0 if j == col else 0.0) - 2.0 * v[j] * v[col] / vv for j in range(n)
            )
        )
    return basis


@_equation("EQ-MEAS-FUS-156")
def _unit(direction: Sequence[float]) -> Vector:
    """Return a validated unit direction of dimension at least two.

    Args:
        direction: A non-zero finite vector.

    Returns:
        ``direction / ||direction||``.

    Raises:
        ValueError: If it has fewer than two entries, is not finite, or is
            zero.

    References:
        [EQ-MEAS-FUS-156]. No mathematical equation is evaluated.

    """
    d = _vector(direction, "direction")
    if len(d) < 2:
        raise ValueError("direction must have at least two entries")
    scale = max(abs(c) for c in d)
    if scale == 0.0:
        raise ValueError("direction must be non-zero")
    scaled = [c / scale for c in d]
    norm = math.sqrt(math.fsum(c * c for c in scaled))
    return tuple(c / norm for c in scaled)


@_equation("EQ-MEAS-FUS-156")
def _check_orders(line_points: int, complement_degree: int) -> None:
    """Validate the line-point count and the complement degree.

    Args:
        line_points: ``m``.
        complement_degree: Degree of the complement rule.

    Raises:
        ValueError: If ``m`` is not an integer from 1 to 100 or the degree is
            not 3, 5 or 7.

    References:
        [EQ-MEAS-FUS-156]. No mathematical equation is evaluated.

    """
    if (
        isinstance(line_points, bool)
        or not isinstance(line_points, int)
        or not 1 <= line_points <= _MAX_LINE_POINTS
    ):
        raise ValueError(
            f"line_points must be an integer between 1 and {_MAX_LINE_POINTS}"
        )
    if isinstance(complement_degree, bool) or complement_degree not in (3, 5, 7):
        raise ValueError("complement_degree must be 3, 5 or 7")


@_equation("EQ-MEAS-FUS-156")
@scientific_method("uncertis.directional_gaussian_rule", operation="uq.gaussian.rule")
@source(
    "REF-GOLUB-WELSCH-1969",
    where="Section 2, Eqs. (2.5)-(2.6)",
    review="locator_checked",
    relation="background",
    note="Gaussian quadrature node and weight relations for the line component.",
)
def directional_gaussian_rule(
    direction: Sequence[float], line_points: int = 15, complement_degree: int = 3
) -> DirectionalRule:
    """Return a positive rule for ``N(0, I_n)`` that is fine along one direction.

    Args:
        direction: Non-zero finite vector of length ``n >= 2``; only its
            direction matters.
        line_points: ``m``, Gauss-Hermite points along the direction, 1 to
            100.
        complement_degree: Degree three, five or seven of the positive rule
            on the ``(n - 1)``-dimensional complement; ``n - 1`` must be
            within the range of
            :func:`uncertis.measurement.positive_gaussian_rule`.

    Returns:
        The rule with ``m`` times as many points as the complement rule (for
        example 150 for ``m = 15`` and degree three on ``n - 1 = 5``); every
        weight is positive and they sum to one. It integrates ``p(u'z)
        q(B'z)`` exactly for ``deg p <= 2 m - 1`` and ``deg q <=
        complement_degree``, hence every polynomial of total degree at most
        ``complement_degree`` when ``2 m - 1 >= complement_degree``, and every
        polynomial in ``u'z`` of degree at most ``2 m - 1``.

    Raises:
        ValueError: If the direction is not finite, zero or shorter than two,
            ``line_points`` is not an integer from 1 to 100, the degree is not
            3, 5 or 7, or ``n - 1`` is out of range for the complement rule.

    Equation:
        [EQ-MEAS-FUS-156].

    References:
        [EQ-MEAS-FUS-156]; derived here (module docstring).

    """
    u = _unit(direction)
    _check_orders(line_points, complement_degree)
    n = len(u)
    complement = positive_gaussian_rule(n - 1, complement_degree)
    basis = _complement_basis(u)
    nodes, line_weights = _gauss_hermite(line_points)
    lifted = [
        tuple(math.fsum(y[k] * basis[k][j] for k in range(n - 1)) for j in range(n))
        for y in complement.points
    ]
    points: list[Vector] = []
    weights: list[float] = []
    for a, w in zip(nodes, line_weights, strict=True):
        for y, v in zip(lifted, complement.weights, strict=True):
            points.append(tuple(a * u[j] + y[j] for j in range(n)))
            weights.append(w * v)
    text = (
        f"Gauss-Hermite {line_points} along u x degree-{complement_degree} "
        f"positive rule on dimension {n - 1} ({len(complement.points)} points)"
    )
    return DirectionalRule(
        tuple(points), tuple(weights), u, line_points, complement_degree, text
    )


@_equation("EQ-MEAS-FUS-155")
@_equation("EQ-MEAS-FUS-156")
def _place(mean: Vector, factor: Matrix, rule: DirectionalRule) -> list[Vector]:
    """Return the points ``m + L xi`` of a directional rule.

    Args:
        mean: Mean ``m``.
        factor: Lower Cholesky factor ``L`` of the covariance.
        rule: The unit rule of the same dimension.

    Returns:
        The transformed points.

    References:
        [EQ-MEAS-FUS-155], [EQ-MEAS-FUS-156].

    """
    n = len(mean)
    return [
        tuple(
            mean[i] + math.fsum(factor[i][j] * xi[j] for j in range(i + 1))
            for i in range(n)
        )
        for xi in rule.points
    ]


@_equation("EQ-MEAS-FUS-155")
@_equation("EQ-MEAS-FUS-156")
@scientific_method(
    "uncertis.directional_cubature_transform", operation="uq.gaussian.moments"
)
def directional_cubature_transform(
    f: Callable[[Vector], Sequence[float]],
    mean: Sequence[float],
    covariance: Sequence[Sequence[float]],
    gradient: Sequence[float],
    line_points: int = 15,
    complement_degree: int = 3,
) -> PositiveCubatureMoments:
    """Propagate ``N(mean, covariance)`` through ``f`` with a directional rule.

    The whitened direction is ``u = L' g / ||L' g||`` for the lower Cholesky
    factor ``L`` of the covariance (``x = m + L z``), so ``u'z`` is the
    standardized variation of the linearization ``g'(x - m)``.

    Args:
        f: Vector-valued map.
        mean: Mean ``m``, ``n >= 2`` entries.
        covariance: Positive-semidefinite covariance ``P``.
        gradient: Gradient ``g``, in state coordinates, of the scalar quantity
            that drives the nonlinearity of ``f``; only its direction matters.
        line_points: Gauss-Hermite points along the direction, 2 to 100.
            One point is the node ``u'z = 0`` and carries no variance along
            ``u``, so covariances would be wrong even for a linear map; it is
            refused here (the rule itself still allows it for expectations).
        complement_degree: Degree three, five or seven of the complement rule.

    Returns:
        The image mean, the image covariance (positive semidefinite), the
        cross-covariance and the number of evaluations. On a linear map the
        moments are ``A m``, ``A P A'`` and ``P A'`` (exact because the rule
        integrates every polynomial of total degree two).

    Raises:
        ValueError: If shapes disagree, a value is not finite, ``P`` is not
            positive semidefinite, ``L' g`` is zero, the orders are out of
            range, ``line_points`` is 1, or ``f`` returns vectors of unequal
            length.

    Equation:
        [EQ-MEAS-FUS-156].

    References:
        [EQ-MEAS-FUS-156], [EQ-MEAS-FUS-155]; derived here.

    """
    _check_orders(line_points, complement_degree)
    if line_points < 2:
        raise ValueError(
            "line_points must be at least 2 for moments: one Gauss-Hermite point "
            "carries no variance along the direction"
        )
    m, p = _checked(mean, covariance)
    g = _vector(gradient, "gradient")
    if len(g) != len(m):
        raise ValueError("gradient must have the length of the mean")
    factor = cholesky_semidefinite(p)
    n = len(m)
    whitened = tuple(
        math.fsum(factor[i][j] * g[i] for i in range(j, n)) for j in range(n)
    )
    if all(c == 0.0 for c in whitened):
        raise ValueError("L' gradient must be non-zero")
    rule = directional_gaussian_rule(whitened, line_points, complement_degree)
    points = _place(m, factor, rule)
    images = [_vector(f(x), "f(x)") for x in points]
    if any(len(v) != len(images[0]) for v in images):
        raise ValueError("f must return vectors of one length")
    mu, spread, cross = _moments(points, images, m, rule.weights, rule.weights)
    return PositiveCubatureMoments(mu, spread, cross, len(points))
