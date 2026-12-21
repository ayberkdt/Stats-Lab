"""Fully symmetric cubature rule of degree seven for Gaussian integrals.

The third-degree rule of :mod:`uncertis.measurement.estimation.cubature_smoother` and
the fifth-degree rule of :mod:`uncertis.measurement.estimation.cubature_fifth_degree`
are exact for polynomials of total degree three and five. This module adds a fully
symmetric rule that is exact for every monomial of total degree at most seven, derived
here from the moment equations [EQ-MEAS-FUS-090], and the propagation of a Gaussian
through a nonlinear map with it [EQ-MEAS-FUS-091].

Derivation (derived here). For ``xi ~ N(0, I_n)`` the odd moments vanish and
``E xi_i^2 = 1``, ``E xi_i^4 = 3``, ``E xi_i^6 = 15``,
``E xi_i^2 xi_j^2 = 1``, ``E xi_i^4 xi_j^2 = 3`` and
``E xi_i^2 xi_j^2 xi_k^2 = 1`` for distinct indices. A rule that is invariant
under permutations and sign changes of the coordinates integrates every odd
monomial to zero, so the conditions of degree at most seven are the seven
equations for the even monomials ``1, x1^2, x1^4, x1^2 x2^2, x1^6,
x1^4 x2^2, x1^2 x2^2 x3^2``. The rule uses four orbits:

* two axis orbits ``+-r_1 e_i`` and ``+-r_2 e_i`` (``2 n`` points each) with
  weights ``w_1`` and ``w_1'``;
* the pair orbit ``+-s e_i +- s e_j`` (``i < j``, ``2 n (n - 1)`` points) with
  weight ``w_b``;
* the triple orbit ``+-t e_i +- t e_j +- t e_k`` (``i < j < k``,
  ``4 n (n - 1) (n - 2) / 3`` points) with weight ``w_c``.

There is no centre. Only the pair and triple orbits enter the three mixed
equations: ``8 w_c t^6 = 1`` (the monomial ``x1^2 x2^2 x3^2``),
``4 w_b s^6 + 8 (n - 2) w_c t^6 = 3`` (``x1^4 x2^2``) and
``4 w_b s^4 + 8 (n - 2) w_c t^4 = 1`` (``x1^2 x2^2``). These leave one free
radius. The member ``s^2 = (n + 4) / 2``, ``t^2 = (n + 4) / 3`` is used (it
satisfies the third equation for every ``n``); then
``w_c = 27 / (8 (n + 4)^3)`` and ``w_b = 2 (5 - n) / (n + 4)^3``. The pair
weight is zero at ``n = 5`` and negative above it, and the pair orbit is
omitted when its weight is zero. With ``a_k = r_k^2`` the four remaining
equations (total weight, ``x1^2``, ``x1^4``, ``x1^6``) read
``m_j = 2 (w_1 a_1^j + w_1' a_2^j)`` for ``j = 0, 1, 2, 3`` with the right
sides ``m_0 = (1 - 2 n (n - 1) w_b - 4 n (n - 1) (n - 2) w_c / 3) / n``,
``m_1 = 1 - 4 (n - 1) w_b s^2 - 4 (n - 1) (n - 2) w_c t^2``,
``m_2 = 3 - 4 (n - 1) w_b s^4 - 4 (n - 1) (n - 2) w_c t^4`` and
``m_3 = 15 - 4 (n - 1) w_b s^6 - 4 (n - 1) (n - 2) w_c t^6``. This is a
two-atom moment problem: ``a_1`` and ``a_2`` are the roots of
``x^2 + c_1 x + c_0`` with ``m_2 + c_1 m_1 + c_0 m_0 = 0`` and
``m_3 + c_1 m_2 + c_0 m_1 = 0``, and the weights follow from ``m_0`` and
``m_1``. All of this is evaluated in exact rational arithmetic up to the
square root. In one dimension no pair or triple orbit exists, the roots are
``3 +- sqrt 6`` and the rule is the four-point Gauss-Hermite rule. The rule
has real nodes for ``n = 1`` to ``6`` (tested; also found for larger ``n``)
and is refused where the roots are complex or not positive. The weights are
positive for ``n <= 5`` (the pair orbit has weight zero at ``n = 5``) and the
pair weight is negative from ``n = 6``.

Counts of points: 4, 12, 32, 72, 100 and 244 for ``n = 1 .. 6``. A rule of
degree seven is exact for monomials up to degree seven; the tests show that it
is not exact at degree eight.

Not provided: rules of degree ten or more (degree nine is in
:mod:`uncertis.measurement.estimation.cubature_ninth_degree` for one to six
dimensions) and a free choice of the family parameter; a filter and smoother
on the rule are in :mod:`uncertis.measurement.estimation.cubature_seventh_filter`.

References:
    [EQ-MEAS-FUS-090], [EQ-MEAS-FUS-091], [EQ-MEAS-FUS-052],
    [EQ-MEAS-FUS-053].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cache

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.measurement.estimation._shared import vec as _vector
from uncertis.measurement.estimation.unscented_smoother import _matrix, _moments
from uncertis.numerics.linalg import cholesky_semidefinite
from uncertis.numerics.linalg.dense import Matrix, Vector

__all__ = [
    "Cubature7Moments",
    "SeventhDegreeRule",
    "cubature7_expectation",
    "cubature7_transform",
    "seventh_degree_rule",
]


@dataclass(frozen=True)
class SeventhDegreeRule:
    """Unit points and weights of the degree-seven rule for ``N(0, I_n)``.

    Attributes:
        points: The points of the two axis orbits ``+-r_1 e_i``, ``+-r_2 e_i``,
            the pair orbit ``+-s e_i +- s e_j`` and the triple orbit
            ``+-t e_i +- t e_j +- t e_k`` (an orbit of weight zero omitted).
        weights: Their weights, summing to one.

    References:
        [EQ-MEAS-FUS-090].

    """

    points: tuple[Vector, ...]
    weights: Vector


@dataclass(frozen=True)
class Cubature7Moments:
    """Moments of a nonlinear image of a Gaussian by the degree-seven rule.

    Attributes:
        mean: ``sum_i w_i g(X_i)``.
        covariance: ``sum_i w_i (g(X_i) - mean)(g(X_i) - mean)'``; with
            negative weights it need not be positive semidefinite.
        cross_covariance: ``sum_i w_i (X_i - m)(g(X_i) - mean)'``, an
            ``n x d`` matrix.

    References:
        [EQ-MEAS-FUS-091].

    """

    mean: Vector
    covariance: Matrix
    cross_covariance: Matrix


@_equation("EQ-MEAS-FUS-090")
def _axis_orbits(
    n: int, wb: Fraction, wc: Fraction, b: Fraction, c: Fraction
) -> tuple[float, float, float, float]:
    """Solve the two-atom moment problem for the axis orbits.

    Args:
        n: Dimension.
        wb: Pair-orbit weight.
        wc: Triple-orbit weight.
        b: Squared pair radius ``s^2``.
        c: Squared triple radius ``t^2``.

    Returns:
        ``(r_1, w_1, r_2, w_2)``: the two axis radii and the weight of each
        point of the orbit.

    Raises:
        ValueError: If the moment matrix is singular or the roots are not
            real and positive.

    References:
        [EQ-MEAS-FUS-090]; derived here (module docstring).

    """
    pairs = 4 * (n - 1)
    triples = 4 * (n - 1) * (n - 2)
    m = [(1 - 2 * n * (n - 1) * wb - Fraction(4, 3) * n * (n - 1) * (n - 2) * wc) / n]
    for j, base in ((1, 1), (2, 3), (3, 15)):
        m.append(base - pairs * wb * b**j - triples * wc * c**j)
    det = m[0] * m[2] - m[1] ** 2
    if det == 0:
        raise ValueError("the moment matrix of the axis orbits is singular")
    c0 = (m[1] * m[3] - m[2] ** 2) / det
    c1 = (m[1] * m[2] - m[0] * m[3]) / det
    disc = c1 * c1 - 4 * c0
    if disc < 0 or c1 >= 0 or c0 <= 0:
        raise ValueError(f"no real degree-seven rule of this form in {n} dimensions")
    big = (-float(c1) + math.sqrt(float(disc))) / 2.0
    small = float(c0) / big
    u_big = (m[1] - Fraction(small) * m[0]) / (Fraction(big) - Fraction(small))
    u_small = m[0] - u_big
    return math.sqrt(big), float(u_big) / 2.0, math.sqrt(small), float(u_small) / 2.0


@_equation("EQ-MEAS-FUS-090")
@cache
def seventh_degree_rule(dimension: int) -> SeventhDegreeRule:
    """Return the degree-seven rule for the standard normal in ``n`` dimensions.

    Args:
        dimension: ``n``, an integer from one to the largest dimension with a
            real rule of this form (at least six).

    Returns:
        Points on two axis orbits, the pair orbit at radius
        ``sqrt((n + 4) / 2) (e_i +- e_j)`` and the triple orbit at
        ``sqrt((n + 4) / 3) (+-e_i +-e_j +-e_k)`` with the weights of the
        module docstring; the weights sum to one and every monomial of total
        degree at most seven is integrated exactly. For ``n = 1`` the result
        is the four-point Gauss-Hermite rule.

    Raises:
        ValueError: If ``dimension`` is not an integer of at least one or the
            roots of the axis radii are complex.

    Equation:
        [EQ-MEAS-FUS-090].

    References:
        [EQ-MEAS-FUS-090]; derived here by moment matching (module docstring).

    """
    if isinstance(dimension, bool) or not isinstance(dimension, int):
        raise ValueError("dimension must be an integer")
    if dimension < 1:
        raise ValueError("dimension must be at least one")
    n = dimension
    b = Fraction(n + 4, 2)
    c = Fraction(n + 4, 3)
    wb = Fraction(2 * (5 - n), (n + 4) ** 3)
    wc = Fraction(27, 8 * (n + 4) ** 3)
    r1, w1, r2, w2 = _axis_orbits(n, wb, wc, b, c)
    points: list[Vector] = []
    weights: list[float] = []
    for radius, weight in ((r1, w1), (r2, w2)):
        for sign in (1.0, -1.0):
            for i in range(n):
                points.append(tuple(sign * radius if j == i else 0.0 for j in range(n)))
                weights.append(weight)
    if n >= 2 and wb != 0:
        s = math.sqrt(float(b))
        for i, j in itertools.combinations(range(n), 2):
            for si, sj in itertools.product((1.0, -1.0), repeat=2):
                p = [0.0] * n
                p[i], p[j] = si * s, sj * s
                points.append(tuple(p))
                weights.append(float(wb))
    if n >= 3:
        t = math.sqrt(float(c))
        for i, j, k in itertools.combinations(range(n), 3):
            for si, sj, sk in itertools.product((1.0, -1.0), repeat=3):
                p = [0.0] * n
                p[i], p[j], p[k] = si * t, sj * t, sk * t
                points.append(tuple(p))
                weights.append(float(wc))
    return SeventhDegreeRule(tuple(points), tuple(weights))


@_equation("EQ-MEAS-FUS-090")
def _place(mean: Vector, covariance: Matrix, rule: SeventhDegreeRule) -> list[Vector]:
    """Return the points ``m + sqrt(P) xi`` of the rule.

    Args:
        mean: Mean ``m``.
        covariance: Positive-semidefinite covariance ``P``.
        rule: The unit rule of the same dimension.

    Returns:
        The transformed points; the square root is the lower Cholesky factor.

    Raises:
        ValueError: If the covariance is not positive semidefinite.

    References:
        [EQ-MEAS-FUS-090].

    """
    factor = cholesky_semidefinite(covariance)
    n = len(mean)
    return [
        tuple(
            mean[i] + math.fsum(factor[i][j] * xi[j] for j in range(n))
            for i in range(n)
        )
        for xi in rule.points
    ]


@_equation("EQ-MEAS-FUS-091")
def _checked(
    mean: Sequence[float], covariance: Sequence[Sequence[float]]
) -> tuple[Vector, Matrix]:
    """Validate the Gaussian moments of the integrand argument.

    Args:
        mean: Mean ``m``.
        covariance: Covariance ``P``.

    Returns:
        The mean and covariance as tuples of floats.

    Raises:
        ValueError: If a value is not finite or the shapes disagree.

    References:
        [EQ-MEAS-FUS-091]. No mathematical equation is evaluated.

    """
    m = _vector(mean, "mean")
    p = _matrix(covariance, "covariance")
    if len(p) != len(m) or len(p[0]) != len(m):
        raise ValueError("covariance must be n x n")
    return m, p


@_equation("EQ-MEAS-FUS-090")
@_scientific_method(
    "uncertis.cubature7_expectation", operation="uq.propagation.gaussian_expectation"
)
def cubature7_expectation(
    g: Callable[[Vector], Sequence[float]],
    mean: Sequence[float],
    covariance: Sequence[Sequence[float]],
) -> Vector:
    """Approximate ``E[g(x)]`` for ``x ~ N(mean, covariance)`` to degree seven.

    Args:
        g: Vector-valued function of the state.
        mean: Mean ``m``.
        covariance: Positive-semidefinite covariance ``P``.

    Returns:
        ``sum_i w_i g(m + sqrt(P) xi_i)``, exact for every polynomial of
        degree at most seven.

    Raises:
        ValueError: If shapes disagree, a value is not finite, ``P`` is not
            positive semidefinite or ``g`` returns vectors of unequal length.

    Equation:
        [EQ-MEAS-FUS-090].

    References:
        [EQ-MEAS-FUS-090]; derived here (module docstring).

    """
    m, p = _checked(mean, covariance)
    rule = seventh_degree_rule(len(m))
    images = [_vector(g(x), "g(x)") for x in _place(m, p, rule)]
    width = len(images[0])
    if any(len(v) != width for v in images):
        raise ValueError("g must return vectors of one length")
    return tuple(
        math.fsum(w * v[j] for w, v in zip(rule.weights, images, strict=True))
        for j in range(width)
    )


@_equation("EQ-MEAS-FUS-053")
@_equation("EQ-MEAS-FUS-090")
@_equation("EQ-MEAS-FUS-091")
@_scientific_method(
    "uncertis.cubature7_transform", operation="uq.propagation.gaussian_moment_transform"
)
def cubature7_transform(
    f: Callable[[Vector], Sequence[float]],
    mean: Sequence[float],
    covariance: Sequence[Sequence[float]],
) -> Cubature7Moments:
    """Propagate ``N(mean, covariance)`` through ``f`` with the degree-seven rule.

    Args:
        f: Vector-valued map.
        mean: Mean ``m``.
        covariance: Positive-semidefinite covariance ``P``.

    Returns:
        The image mean, image covariance and the cross-covariance of the
        input with the image (no noise added). On a linear map they equal
        ``A m``, ``A P A'`` and ``P A'``.

    Raises:
        ValueError: If shapes disagree, a value is not finite, ``P`` is not
            positive semidefinite or ``f`` returns vectors of unequal length.

    Equation:
        [EQ-MEAS-FUS-091].

    References:
        [EQ-MEAS-FUS-091]; the form of the moments is that of
        [EQ-MEAS-FUS-053] with the weights of [EQ-MEAS-FUS-090].

    """
    m, p = _checked(mean, covariance)
    rule = seventh_degree_rule(len(m))
    points = _place(m, p, rule)
    images = [_vector(f(x), "f(x)") for x in points]
    if any(len(v) != len(images[0]) for v in images):
        raise ValueError("f must return vectors of one length")
    mu, spread, cross = _moments(points, images, m, rule.weights, rule.weights)
    return Cubature7Moments(mu, spread, cross)
