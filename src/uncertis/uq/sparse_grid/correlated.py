"""Sparse-grid propagation of correlated Gaussian, gamma and Student-t posteriors.

:mod:`uncertis.uq.sparse_grid.posteriors` combines one-dimensional Gauss rules
of independent normal and uniform inputs. This module adds three things, all
standard library only and all leaving that module unchanged.

* **Correlated Gaussian inputs** [EQ-MEAS-GUM-090]. For a joint posterior
  ``N(m, S)`` of four to eight inputs (up to ten are accepted) the sparse grid
  is built in the whitened variables ``z ~ N(0, I)`` and mapped by
  ``x = m + A z`` with ``A A' = S`` (the lower Cholesky factor or the
  symmetric square root). The map is linear, so a polynomial of total degree
  ``p`` in ``x`` is a polynomial of total degree ``p`` in ``z`` and the rule
  of level ``L`` is exact for every polynomial of total degree at most
  ``2 L + 1`` in the original variables (derived here, tested on every
  monomial).
* **Gamma inputs** [EQ-MEAS-GUM-091]. The generalized Gauss-Laguerre rule of
  the gamma law is the eigen-decomposition of the Jacobi matrix of the
  three-term recurrence of its orthogonal polynomials (the Golub-Welsch
  construction, classical and not read; the matrix below was written from the
  recurrence and is tested against exact moments).
* **Student-t inputs** [EQ-MEAS-GUM-092]. A Student ``t`` posterior with
  location ``c``, scale ``s`` and ``nu`` degrees of freedom is the normal
  scale mixture ``X = c + s Z / sqrt(lambda)`` with ``Z ~ N(0, 1)`` and
  ``lambda ~ Gamma(nu / 2, rate nu / 2)`` independent (derived here). It uses
  two dimensions of the sparse grid, a Gauss-Hermite rule for ``Z`` and a
  Gauss-Laguerre rule for ``lambda``. The mixing factor ``1 / sqrt(lambda)``
  is not a polynomial, so the rule is **not** exact in the polynomial sense
  for a ``t`` input; its error falls with the level and is checked against a
  seeded sample and an independent one-dimensional integral.

References:
    [EQ-MEAS-GUM-090], [EQ-MEAS-GUM-091], [EQ-MEAS-GUM-092],
    [EQ-MEAS-GUM-093], [EQ-MEAS-GUM-084], [EQ-MEAS-GUM-074].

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
from uncertis.uq.bayesian.correlated import GaussianJointPosterior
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
    sparse_grid_rule,
)

__all__ = [
    "GammaPosterior",
    "StudentTPosterior",
    "correlated_sparse_grid_rule",
    "gauss_laguerre_rule",
    "mixed_sparse_grid_rule",
    "propagate_correlated_sparse_grid",
    "propagate_mixed_sparse_grid",
]

_MAX_ORDER = 40
_MAX_LATENT = 12
_EIGEN_TOLERANCE = 1e-10


@dataclass(frozen=True)
class GammaPosterior:
    """A gamma posterior ``Gamma(shape, scale)`` of one positive input.

    The density is ``x^(shape - 1) exp(-x / scale) / (Gamma(shape) scale^shape)``
    on ``x > 0``, with mean ``shape * scale``.

    Args:
        shape: Shape, positive.
        scale: Scale, positive.

    Raises:
        ValueError: If a value is not finite or not positive.

    References:
        [EQ-MEAS-GUM-091]. No mathematical equation is evaluated.

    """

    shape: float
    scale: float

    @_equation("EQ-MEAS-GUM-091")
    def __post_init__(self) -> None:
        """Validate the parameters.

        Raises:
            ValueError: If a value is not finite or not positive.

        References:
            [EQ-MEAS-GUM-091]. No mathematical equation is evaluated.

        """
        a = require_finite_real(self.shape, name="shape")
        s = require_finite_real(self.scale, name="scale")
        if a <= 0.0 or s <= 0.0:
            raise ValueError("shape and scale must be positive")
        object.__setattr__(self, "shape", a)
        object.__setattr__(self, "scale", s)


@dataclass(frozen=True)
class StudentTPosterior:
    """A Student ``t`` posterior ``location + scale * T_dof`` of one input.

    Args:
        location: Location ``c``.
        scale: Scale ``s``, at least zero (zero is a known constant).
        dof: Degrees of freedom ``nu``, positive.

    Raises:
        ValueError: If a value is not finite, ``scale`` is negative or
            ``dof`` is not positive.

    References:
        [EQ-MEAS-GUM-092]. No mathematical equation is evaluated.

    """

    location: float
    scale: float
    dof: float

    @_equation("EQ-MEAS-GUM-092")
    def __post_init__(self) -> None:
        """Validate the parameters.

        Raises:
            ValueError: If a value is not finite, ``scale`` is negative or
                ``dof`` is not positive.

        References:
            [EQ-MEAS-GUM-092]. No mathematical equation is evaluated.

        """
        c = require_finite_real(self.location, name="location")
        s = require_finite_real(self.scale, name="scale")
        nu = require_finite_real(self.dof, name="dof")
        if s < 0.0:
            raise ValueError("scale must not be negative")
        if nu <= 0.0:
            raise ValueError("dof must be positive")
        object.__setattr__(self, "location", c)
        object.__setattr__(self, "scale", s)
        object.__setattr__(self, "dof", nu)


ExtendedPosterior = (
    NormalPosterior | UniformPosterior | GammaPosterior | StudentTPosterior
)


@_equation("EQ-MEAS-GUM-091")
def _recurrence(order: int, shape: float, x: float) -> tuple[float, float, float]:
    """Evaluate the orthonormal gamma polynomials and their weight sum.

    The monic polynomials of the ``Gamma(shape, 1)`` law satisfy
    ``x p_k = p_(k+1) + (2 k + shape) p_k + k (k + shape - 1) p_(k-1)``. The
    orthonormal ones ``q_k`` satisfy ``b_(k+1) q_(k+1) = (x - a_k) q_k -
    b_k q_(k-1)`` with ``a_k = 2 k + shape`` and ``b_k = sqrt(k (k + shape -
    1))``.

    Args:
        order: Highest degree ``n``, at least 1.
        shape: Shape of the gamma law.
        x: Point.

    Returns:
        ``(q_n(x), q_n'(x), sum_(k < n) q_k(x)^2)``.

    Equation:
        [EQ-MEAS-GUM-091].

    References:
        [EQ-MEAS-GUM-091]; classical (Golub and Welsch), not read.

    """
    previous, current = 0.0, 1.0
    d_previous, d_current = 0.0, 0.0
    total = 0.0
    for k in range(order):
        total += current * current
        b_next = math.sqrt((k + 1) * (k + shape))
        b_here = math.sqrt(k * (k + shape - 1.0)) if k else 0.0
        a_here = 2.0 * k + shape
        new = ((x - a_here) * current - b_here * previous) / b_next
        d_new = ((x - a_here) * d_current + current - b_here * d_previous) / b_next
        previous, current = current, new
        d_previous, d_current = d_current, d_new
    return current, d_current, total


@_equation("EQ-LINALG-005")
@_equation("EQ-MEAS-GUM-091")
@_scientific_method(
    "uncertis.gauss_laguerre_rule", operation="uq.sparse_grid.gauss_quadrature_rule"
)
def gauss_laguerre_rule(
    order: int, shape: float
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the Gauss rule of the ``Gamma(shape, 1)`` law (probability weights).

    The nodes are the eigenvalues of the symmetric tridiagonal Jacobi matrix
    with diagonal ``2 k + shape`` (``k = 0, ..., order - 1``) and
    off-diagonal ``sqrt(k (k + shape - 1))`` (``k = 1, ..., order - 1``),
    polished by Newton steps on the orthonormal polynomial ``q_order``; the
    weight of a node is ``1 / sum_(k < order) q_k(x)^2``.

    Args:
        order: Number of nodes, 1 to 40.
        shape: Shape of the gamma law, positive; the weight is
            ``x^(shape - 1) exp(-x) / Gamma(shape)``.

    Returns:
        Ascending positive nodes and positive weights that add up to one; the
        rule is exact for ``E[g(G)]`` with ``g`` a polynomial of degree at
        most ``2 order - 1``.

    Raises:
        ValueError: If ``order`` is not an integer from 1 to 40 or ``shape``
            is not a positive finite number.

    Equation:
        [EQ-MEAS-GUM-091].

    References:
        [EQ-MEAS-GUM-091], [EQ-LINALG-005]; classical (Golub and Welsch), not
        read.

    """
    if isinstance(order, bool) or not isinstance(order, int):
        raise ValueError("order must be an integer")
    if not 1 <= order <= _MAX_ORDER:
        raise ValueError(f"order must lie between 1 and {_MAX_ORDER}")
    a = require_finite_real(shape, name="shape")
    if a <= 0.0:
        raise ValueError("shape must be positive")
    return _laguerre(order, a)


@cache
@_equation("EQ-LINALG-005")
@_equation("EQ-MEAS-GUM-091")
def _laguerre(order: int, shape: float) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Compute the Gauss rule of the ``Gamma(shape, 1)`` law (cached).

    Args:
        order: Number of nodes, 1 to 40.
        shape: Shape of the gamma law, a positive float.

    Returns:
        Ascending nodes and weights that add up to one.

    Equation:
        [EQ-MEAS-GUM-091].

    References:
        [EQ-MEAS-GUM-091], [EQ-LINALG-005]; classical (Golub and Welsch), not
        read.

    """
    a = shape
    if order == 1:
        return (a,), (1.0,)
    matrix = [[0.0] * order for _ in range(order)]
    for k in range(order):
        matrix[k][k] = 2.0 * k + a
    for k in range(1, order):
        matrix[k - 1][k] = matrix[k][k - 1] = math.sqrt(k * (k + a - 1.0))
    values, _ = symmetric_eigen(tuple(tuple(row) for row in matrix))
    nodes = []
    for x in values:
        for _ in range(3):
            q, dq, _ = _recurrence(order, a, x)
            x -= q / dq
        nodes.append(x)
    nodes.sort()
    weights = [1.0 / _recurrence(order, a, x)[2] for x in nodes]
    total = math.fsum(weights)
    return tuple(nodes), tuple(w / total for w in weights)


# One latent dimension: its family, and the shape of a gamma family.
_Latent = tuple[Literal["n", "u", "g"], float]


@_equation("EQ-MEAS-GUM-084")
@_equation("EQ-MEAS-GUM-091")
@_equation("EQ-MEAS-GUM-093")
def _latent_rule(
    kind: Literal["n", "u", "g"], shape: float, order: int
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the standard rule of one latent dimension.

    Args:
        kind: ``"n"`` standard normal, ``"u"`` uniform on ``[-1, 1]`` or
            ``"g"`` gamma with the given shape and unit scale.
        shape: Shape of the gamma family, ignored otherwise.
        order: Number of Gauss points.

    Returns:
        Nodes and probability weights.

    Equation:
        [EQ-MEAS-GUM-093].

    References:
        [EQ-MEAS-GUM-093], [EQ-MEAS-GUM-084], [EQ-MEAS-GUM-091].

    """
    if kind == "n":
        return _hermite(order)
    if kind == "u":
        return _legendre(order)
    return gauss_laguerre_rule(order, shape)


@_equation("EQ-MEAS-GUM-092")
@_equation("EQ-MEAS-GUM-093")
def _latent_dimensions(inputs: Sequence[ExtendedPosterior]) -> list[_Latent]:
    """List the latent dimensions of the inputs in order.

    Args:
        inputs: The input posteriors.

    Returns:
        One entry per latent dimension: a normal, uniform or gamma dimension
        for the input of that family, a normal and a gamma dimension (shape
        ``dof / 2``) for a Student ``t`` input.

    Equation:
        [EQ-MEAS-GUM-093].

    References:
        [EQ-MEAS-GUM-093], [EQ-MEAS-GUM-092].

    """
    out: list[_Latent] = []
    for post in inputs:
        if isinstance(post, NormalPosterior):
            out.append(("n", 0.0))
        elif isinstance(post, UniformPosterior):
            out.append(("u", 0.0))
        elif isinstance(post, GammaPosterior):
            out.append(("g", post.shape))
        else:
            out.append(("n", 0.0))
            out.append(("g", 0.5 * post.dof))
    return out


@_equation("EQ-MEAS-GUM-092")
@_equation("EQ-MEAS-GUM-093")
def _map_point(
    inputs: Sequence[ExtendedPosterior], latent: Sequence[float]
) -> tuple[float, ...]:
    """Map a latent node to the values of the inputs.

    Args:
        inputs: The input posteriors.
        latent: One coordinate per latent dimension.

    Returns:
        Normal ``m + s z``, uniform ``mid + half z``, gamma ``scale g`` and
        Student ``t`` ``c + s z / sqrt(g / (dof / 2))`` values.

    Equation:
        [EQ-MEAS-GUM-093].

    References:
        [EQ-MEAS-GUM-093], [EQ-MEAS-GUM-092].

    """
    out: list[float] = []
    position = 0
    for post in inputs:
        if isinstance(post, NormalPosterior):
            out.append(post.mean + post.sd * latent[position])
            position += 1
        elif isinstance(post, UniformPosterior):
            mid = 0.5 * (post.lower + post.upper)
            half = 0.5 * (post.upper - post.lower)
            out.append(mid + half * latent[position])
            position += 1
        elif isinstance(post, GammaPosterior):
            out.append(post.scale * latent[position])
            position += 1
        else:
            z, g = latent[position], latent[position + 1]
            precision = g / (0.5 * post.dof)
            out.append(post.location + post.scale * z / math.sqrt(precision))
            position += 2
    return tuple(out)


@_equation("EQ-MEAS-GUM-084")
@_equation("EQ-MEAS-GUM-093")
def _smolyak(
    dims: Sequence[_Latent], level: int
) -> tuple[dict[tuple[float, ...], float], int]:
    """Combine the one-dimensional rules of the latent dimensions.

    Args:
        dims: Family and shape of each latent dimension.
        level: The level ``L``.

    Returns:
        The merged latent nodes with their weights and the number of tensor
        products combined.

    Raises:
        ValueError: If a term or the rule has more than 400000 nodes.

    Equation:
        [EQ-MEAS-GUM-093].

    References:
        [EQ-MEAS-GUM-093], [EQ-MEAS-GUM-084]; classical (Smolyak), not read.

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
            for (kind, shape), kj in zip(dims, k, strict=True):
                nodes, weights = _latent_rule(kind, shape, kj)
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
@_equation("EQ-MEAS-GUM-092")
@_equation("EQ-MEAS-GUM-093")
@_scientific_method(
    "uncertis.mixed_sparse_grid_rule", operation="numerics.quadrature.sparse_grid_rule"
)
def mixed_sparse_grid_rule(
    inputs: Sequence[ExtendedPosterior], level: int
) -> SparseGridRule:
    """Build the sparse-grid rule of independent normal, uniform, gamma and t inputs.

    The Smolyak combination of EQ-MEAS-GUM-084 over the latent dimensions
    (one per input, two for a Student ``t`` input), mapped to the values of
    the inputs; nodes that coincide after the map are merged. For inputs that
    are all normal or uniform it is the rule of
    :func:`uncertis.uq.sparse_grid_rule`.

    Args:
        inputs: One to ten input posteriors (:class:`NormalPosterior`,
            :class:`UniformPosterior`, :class:`GammaPosterior` or
            :class:`StudentTPosterior`) with at most twelve latent
            dimensions in all.
        level: Level ``L`` from 0 to 12; the rule is exact for every
            polynomial of total degree at most ``2 L + 1`` in the latent
            variables, hence in the inputs of a normal, uniform or gamma
            family.

    Returns:
        The merged rule, with one coordinate per input.

    Raises:
        ValueError: If the inputs or the level are invalid or the rule would
            have more than 400000 nodes.

    Equation:
        [EQ-MEAS-GUM-093].

    References:
        [EQ-MEAS-GUM-093], [EQ-MEAS-GUM-084], [EQ-MEAS-GUM-092].

    """
    _check_level(level)
    posts = tuple(inputs)
    if not 1 <= len(posts) <= _MAX_INPUTS:
        raise ValueError(f"between 1 and {_MAX_INPUTS} inputs are required")
    kinds = (NormalPosterior, UniformPosterior, GammaPosterior, StudentTPosterior)
    if not all(isinstance(p, kinds) for p in posts):
        raise ValueError(
            "every input must be a normal, uniform, gamma or Student t posterior"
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
def _output(
    model: Callable[..., float], rule: SparseGridRule, level: int
) -> SparseGridOutput:
    """Evaluate the model on a rule and form the weighted moments.

    Args:
        model: Function of one real argument per coordinate of a node.
        rule: The rule.
        level: The level to report.

    Returns:
        The mean, the weighted variance and the diagnostics.

    Raises:
        ValueError: If the model returns a value that is not a finite real
            number.

    Equation:
        [EQ-MEAS-GUM-085].

    References:
        [EQ-MEAS-GUM-085].

    """
    ys: list[float] = []
    for x in rule.nodes:
        y = model(*x)
        if (
            isinstance(y, bool)
            or not isinstance(y, (int, float))
            or not math.isfinite(y)
        ):
            raise ValueError("the model must return a finite real number")
        ys.append(float(y))
    mean = math.fsum(w * y for w, y in zip(rule.weights, ys, strict=True))
    var = math.fsum(w * (y - mean) ** 2 for w, y in zip(rule.weights, ys, strict=True))
    sd = math.sqrt(var) if var >= 0.0 else math.nan
    return SparseGridOutput(
        mean,
        var,
        sd,
        level,
        len(rule.nodes),
        rule.terms,
        math.fsum(abs(w) for w in rule.weights),
    )


@_equation("EQ-MEAS-GUM-085")
@_equation("EQ-MEAS-GUM-093")
@_scientific_method(
    "uncertis.propagate_mixed_sparse_grid",
    operation="uq.sparse_grid.propagate_independent_posteriors",
)
def propagate_mixed_sparse_grid(
    model: Callable[..., float], inputs: Sequence[ExtendedPosterior], level: int = 3
) -> SparseGridOutput:
    """Propagate independent normal, uniform, gamma and t posteriors.

    Args:
        model: Function of ``len(inputs)`` real arguments.
        inputs: One to ten independent input posteriors.
        level: Level ``L``, 0 to 12.

    Returns:
        The mean and the variance of the output as weighted sums over the
        merged nodes. The mean is exact for a polynomial model of total
        degree at most ``2 L + 1`` and the variance for one of degree at most
        ``L`` when no input is a Student ``t`` posterior; a ``t`` input makes
        the result an approximation whose error falls with the level.

    Raises:
        ValueError: If the rule cannot be built or the model returns a value
            that is not a finite real number.

    Equation:
        [EQ-MEAS-GUM-093].

    References:
        [EQ-MEAS-GUM-093], [EQ-MEAS-GUM-085].

    """
    return _output(model, mixed_sparse_grid_rule(inputs, level), level)


@_equation("EQ-LINALG-005")
@_equation("EQ-MEAS-GUM-090")
def _symmetric_root(joint: GaussianJointPosterior) -> list[list[float]]:
    """Return the symmetric square root of the covariance.

    Args:
        joint: The joint posterior.

    Returns:
        ``V diag(sqrt(lambda)) V'`` for the eigen-decomposition of the
        covariance; eigenvalues between ``-1e-10`` and zero of the largest
        are taken as zero.

    Raises:
        ValueError: If the covariance has an eigenvalue below ``-1e-10`` of
            the largest one.

    Equation:
        [EQ-MEAS-GUM-090].

    References:
        [EQ-MEAS-GUM-090], [EQ-LINALG-005].

    """
    values, vectors = symmetric_eigen(joint.covariance)
    top = max((abs(v) for v in values), default=0.0)
    if any(v < -_EIGEN_TOLERANCE * max(top, 1e-300) for v in values):
        raise ValueError("the covariance is not positive semidefinite")
    roots = [math.sqrt(max(v, 0.0)) for v in values]
    n = joint.dimension
    return [
        [
            math.fsum(vectors[i][k] * roots[k] * vectors[j][k] for k in range(n))
            for j in range(n)
        ]
        for i in range(n)
    ]


@_equation("EQ-MEAS-GUM-074")
@_equation("EQ-MEAS-GUM-084")
@_equation("EQ-MEAS-GUM-090")
@_scientific_method(
    "uncertis.correlated_sparse_grid_rule",
    operation="numerics.quadrature.sparse_grid_rule",
)
def correlated_sparse_grid_rule(
    joint: GaussianJointPosterior,
    level: int,
    factor: Literal["cholesky", "sqrt"] = "cholesky",
) -> SparseGridRule:
    """Build the sparse-grid rule of a correlated Gaussian joint posterior.

    The rule of ``d`` independent standard normal inputs
    (:func:`uncertis.uq.sparse_grid_rule`) is mapped by ``x = m + A z`` with
    ``A A' = S``; nodes that coincide are merged.

    Args:
        joint: The joint posterior of one to ten inputs.
        level: Level ``L`` from 0 to 12; the rule is exact for every
            polynomial of total degree at most ``2 L + 1`` in the original
            variables.
        factor: ``"cholesky"`` for the lower Cholesky factor of the posterior
            or ``"sqrt"`` for the symmetric square root of the covariance.

    Returns:
        The merged rule in the original variables.

    Raises:
        ValueError: If ``factor`` is not one of the two names, the level or
            the number of inputs is invalid or the rule would have more than
            400000 nodes.

    Equation:
        [EQ-MEAS-GUM-090].

    References:
        [EQ-MEAS-GUM-090], [EQ-MEAS-GUM-084], [EQ-MEAS-GUM-074].

    """
    if factor not in ("cholesky", "sqrt"):
        raise ValueError("factor must be 'cholesky' or 'sqrt'")
    d = joint.dimension
    white = sparse_grid_rule([NormalPosterior(0.0, 1.0)] * d, level)
    if factor == "cholesky":
        a = [list(row) for row in joint.factor]
    else:
        a = _symmetric_root(joint)
    merged: dict[tuple[float, ...], float] = {}
    for z, w in zip(white.nodes, white.weights, strict=True):
        x = tuple(
            joint.means[i] + math.fsum(a[i][j] * z[j] for j in range(d))
            for i in range(d)
        )
        merged[x] = merged.get(x, 0.0) + w
    keys = sorted(merged)
    return SparseGridRule(
        tuple(keys), tuple(merged[k] for k in keys), level, white.terms
    )


@_equation("EQ-MEAS-GUM-085")
@_equation("EQ-MEAS-GUM-090")
@_scientific_method(
    "uncertis.propagate_correlated_sparse_grid",
    operation="uq.sparse_grid.propagate_correlated_posteriors",
)
def propagate_correlated_sparse_grid(
    model: Callable[..., float],
    joint: GaussianJointPosterior,
    level: int = 3,
    factor: Literal["cholesky", "sqrt"] = "cholesky",
) -> SparseGridOutput:
    """Propagate a correlated Gaussian joint posterior on a sparse grid.

    Args:
        model: Function of ``joint.dimension`` real arguments.
        joint: The joint posterior of one to ten inputs.
        level: Level ``L``, 0 to 12.
        factor: ``"cholesky"`` or ``"sqrt"``, as in
            :func:`correlated_sparse_grid_rule`.

    Returns:
        The mean and the variance of the output as weighted sums over the
        merged nodes; the mean is exact for a polynomial model of total degree
        at most ``2 L + 1`` and the variance for one of degree at most ``L``.

    Raises:
        ValueError: If the rule cannot be built or the model returns a value
            that is not a finite real number.

    Equation:
        [EQ-MEAS-GUM-090].

    References:
        [EQ-MEAS-GUM-090], [EQ-MEAS-GUM-085].

    """
    return _output(model, correlated_sparse_grid_rule(joint, level, factor), level)
