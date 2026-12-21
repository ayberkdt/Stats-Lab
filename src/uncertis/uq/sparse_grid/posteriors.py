"""Sparse-grid propagation of independent input posteriors.

The tensor Gauss-Hermite rule of :mod:`uncertis.uq.bayesian.correlated`
needs ``n^m`` model evaluations and stops at three inputs. For independent
inputs the Smolyak combination of one-dimensional Gauss rules gives the
same total-degree exactness with fewer nodes from four inputs on (389 against
4096 for six inputs at level 3); for three inputs the Gauss rules are not
nested and the sparse rule has more nodes than the tensor rule from level 3
(69 against 64), so it is not a saving there.

* **Inputs** [EQ-MEAS-GUM-084]. Each input posterior is a normal law
  ``N(m, s^2)`` (Gauss-Hermite rule) or a uniform law on ``[a, b]``
  (Gauss-Legendre rule), mixed freely.
* **The rule** [EQ-MEAS-GUM-084]. With ``Q_k`` the ``k``-point Gauss rule and
  ``q = L + d`` for a level ``L >= 0`` and ``d`` inputs, the Smolyak
  combination (classical, not read; the form below was written from its
  definition) is
  ``A = sum_{q - d + 1 <= |k| <= q} (-1)^(q - |k|) C(d - 1, q - |k|)
  (Q_{k_1} x ... x Q_{k_d})`` over the multi-indices ``k`` with ``k_j >= 1``.
  Equal nodes of different terms are merged. In one dimension it is the
  ``(L + 1)``-point Gauss rule; it is exact for every polynomial of total
  degree at most ``2 L + 1`` (derived here, tested on every monomial).
* **Propagation** [EQ-MEAS-GUM-085]. The mean and the variance of the model
  output are the weighted sums over the merged nodes; they are exact for a
  model that is a polynomial of degree at most ``L`` (the variance needs the
  square of the model, of degree ``2 L``, but only its monomials of degree
  at most ``2 L + 1`` matter). Some weights are negative, so the variance
  of a poorly resolved model can be negative; it is reported as NaN, never
  clipped.

References:
    [EQ-MEAS-GUM-084], [EQ-MEAS-GUM-085], [EQ-MEAS-GUM-074].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.uq.bayesian.correlated import gauss_hermite_rule
from uncertis.uq.bayesian.scale_priors import gauss_legendre_rule

__all__ = [
    "NormalPosterior",
    "SparseGridOutput",
    "SparseGridRule",
    "UniformPosterior",
    "propagate_sparse_grid",
    "sparse_grid_rule",
]

_MAX_LEVEL = 12
_MAX_INPUTS = 10
_MAX_POINTS = 400_000


@dataclass(frozen=True)
class NormalPosterior:
    """A normal posterior ``N(mean, sd^2)`` of one input.

    Args:
        mean: Mean.
        sd: Standard deviation, at least zero (zero is a known constant).

    Raises:
        ValueError: If a value is not finite or ``sd`` is negative.

    References:
        [EQ-MEAS-GUM-084]. No mathematical equation is evaluated.

    """

    mean: float
    sd: float

    @_equation("EQ-MEAS-GUM-084")
    def __post_init__(self) -> None:
        """Validate the parameters.

        Raises:
            ValueError: If a value is not finite or ``sd`` is negative.

        References:
            [EQ-MEAS-GUM-084]. No mathematical equation is evaluated.

        """
        m = require_finite_real(self.mean, name="mean")
        s = require_finite_real(self.sd, name="sd")
        if s < 0.0:
            raise ValueError("sd must not be negative")
        object.__setattr__(self, "mean", m)
        object.__setattr__(self, "sd", s)


@dataclass(frozen=True)
class UniformPosterior:
    """A uniform posterior on ``[lower, upper]`` of one input.

    Args:
        lower: Lower end.
        upper: Upper end, at least ``lower``.

    Raises:
        ValueError: If an end is not finite or ``upper < lower``.

    References:
        [EQ-MEAS-GUM-084]. No mathematical equation is evaluated.

    """

    lower: float
    upper: float

    @_equation("EQ-MEAS-GUM-084")
    def __post_init__(self) -> None:
        """Validate the ends.

        Raises:
            ValueError: If an end is not finite or ``upper < lower``.

        References:
            [EQ-MEAS-GUM-084]. No mathematical equation is evaluated.

        """
        a = require_finite_real(self.lower, name="lower")
        b = require_finite_real(self.upper, name="upper")
        if b < a:
            raise ValueError("upper must not be below lower")
        object.__setattr__(self, "lower", a)
        object.__setattr__(self, "upper", b)


Posterior = NormalPosterior | UniformPosterior


@_equation("EQ-MEAS-GUM-084")
def _symmetric(
    nodes: Sequence[float], weights: Sequence[float]
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Symmetrise a rule for a symmetric weight.

    Args:
        nodes: Ascending nodes.
        weights: Matching weights.

    Returns:
        Nodes with ``x_k = -x_(n-1-k)`` exactly (the middle one 0) and the
        weights averaged over each mirrored pair.

    References:
        [EQ-MEAS-GUM-084]. No mathematical equation is evaluated.

    """
    n = len(nodes)
    x = [0.5 * (nodes[k] - nodes[n - 1 - k]) for k in range(n)]
    w = [0.5 * (weights[k] + weights[n - 1 - k]) for k in range(n)]
    if n % 2:
        x[n // 2] = 0.0
    return tuple(x), tuple(w)


@cache
@_equation("EQ-MEAS-GUM-061")
@_equation("EQ-MEAS-GUM-084")
def _legendre(order: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the symmetrised Gauss-Legendre rule of the uniform law.

    Args:
        order: Number of nodes.

    Returns:
        Ascending nodes on ``[-1, 1]`` made exactly symmetric and the
        probability weights (those of
        :func:`uncertis.uq.gauss_legendre_rule` divided by two).

    Equation:
        [EQ-MEAS-GUM-084].

    References:
        [EQ-MEAS-GUM-084], [EQ-MEAS-GUM-061].

    """
    nodes, weights = gauss_legendre_rule(order)
    pairs = sorted(zip(nodes, weights, strict=True))
    total = math.fsum(w for _, w in pairs)
    return _symmetric([p[0] for p in pairs], [p[1] / total for p in pairs])


@cache
@_equation("EQ-MEAS-GUM-074")
@_equation("EQ-MEAS-GUM-084")
def _hermite(order: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the symmetrised Gauss-Hermite rule of the standard normal law.

    Args:
        order: Number of nodes.

    Returns:
        Nodes and weights of :func:`gauss_hermite_rule`, made exactly
        symmetric.

    Equation:
        [EQ-MEAS-GUM-084].

    References:
        [EQ-MEAS-GUM-074], [EQ-MEAS-GUM-084].

    """
    nodes, weights = gauss_hermite_rule(order)
    return _symmetric(nodes, weights)


@_equation("EQ-MEAS-GUM-084")
def _one_dimensional(post: Posterior, order: int) -> tuple[list[float], list[float]]:
    """Return the nodes and weights of one input at a number of points.

    Args:
        post: The input posterior.
        order: Number of Gauss points.

    Returns:
        The nodes in the scale of the input and the probability weights.

    Equation:
        [EQ-MEAS-GUM-084].

    References:
        [EQ-MEAS-GUM-084].

    """
    if isinstance(post, NormalPosterior):
        z, w = _hermite(order)
        return [post.mean + post.sd * v for v in z], list(w)
    z, w = _legendre(order)
    mid = 0.5 * (post.lower + post.upper)
    half = 0.5 * (post.upper - post.lower)
    return [mid + half * v for v in z], list(w)


@_equation("EQ-MEAS-GUM-084")
def _indices(total: int, parts: int) -> list[tuple[int, ...]]:
    """List the compositions of ``total`` into ``parts`` positive integers.

    Args:
        total: The sum.
        parts: Number of parts.

    Returns:
        All tuples ``(k_1, ..., k_parts)`` with ``k_j >= 1`` and sum
        ``total``.

    References:
        [EQ-MEAS-GUM-084]. No mathematical equation is evaluated.

    """
    if parts == 1:
        return [(total,)] if total >= 1 else []
    out: list[tuple[int, ...]] = []
    for first in range(1, total - parts + 2):
        out.extend((first, *rest) for rest in _indices(total - first, parts - 1))
    return out


@dataclass(frozen=True)
class SparseGridRule:
    """A merged sparse-grid rule for independent inputs.

    Attributes:
        nodes: The distinct nodes, one tuple of ``d`` coordinates each.
        weights: Their weights (some negative); they add up to one.
        level: The level ``L``.
        terms: Number of tensor products combined.

    References:
        [EQ-MEAS-GUM-084].

    """

    nodes: tuple[tuple[float, ...], ...]
    weights: tuple[float, ...]
    level: int
    terms: int


@_equation("EQ-MEAS-GUM-084")
def _check_level(level: int) -> None:
    """Validate a level.

    Args:
        level: The level.

    Raises:
        ValueError: If it is not an integer from 0 to 12.

    References:
        [EQ-MEAS-GUM-084]. No mathematical equation is evaluated.

    """
    if isinstance(level, bool) or not isinstance(level, int):
        raise ValueError("level must be an integer")
    if not 0 <= level <= _MAX_LEVEL:
        raise ValueError(f"level must lie between 0 and {_MAX_LEVEL}")


@_equation("EQ-MEAS-GUM-084")
@_scientific_method(
    "uncertis.sparse_grid_rule", operation="uq.sparse_grid.smolyak_quadrature_rule"
)
def sparse_grid_rule(inputs: Sequence[Posterior], level: int) -> SparseGridRule:
    """Build the Smolyak sparse-grid rule of independent input posteriors.

    ``A = sum_{q-d+1 <= |k| <= q} (-1)^(q-|k|) C(d-1, q-|k|)
    (Q_{k_1} x ... x Q_{k_d})`` with ``q = level + d``; the term with index
    ``k`` is the product of the ``k_j``-point Gauss rules of the inputs.

    Args:
        inputs: One to ten input posteriors (:class:`NormalPosterior` or
            :class:`UniformPosterior`).
        level: Level ``L`` from 0 to 12; the rule is exact for polynomial
            models of total degree at most ``2 L + 1``.

    Returns:
        The merged rule.

    Raises:
        ValueError: If the inputs or the level are invalid, or the rule would
            have more than 400000 nodes.

    Equation:
        [EQ-MEAS-GUM-084].

    References:
        [EQ-MEAS-GUM-084]; classical (Smolyak), not read.

    """
    _check_level(level)
    posts = tuple(inputs)
    d = len(posts)
    if not 1 <= d <= _MAX_INPUTS:
        raise ValueError(f"between 1 and {_MAX_INPUTS} inputs are required")
    if not all(isinstance(p, (NormalPosterior, UniformPosterior)) for p in posts):
        raise ValueError("every input must be a NormalPosterior or UniformPosterior")
    q = level + d
    rules: dict[tuple[int, int], tuple[list[float], list[float]]] = {}
    merged: dict[tuple[float, ...], float] = {}
    terms = 0
    for size in range(max(d, q - d + 1), q + 1):
        coefficient = (-1) ** (q - size) * math.comb(d - 1, q - size)
        for k in _indices(size, d):
            terms += 1
            parts = []
            for j, kj in enumerate(k):
                if (j, kj) not in rules:
                    rules[(j, kj)] = _one_dimensional(posts[j], kj)
                parts.append(rules[(j, kj)])
            points: list[tuple[tuple[float, ...], float]] = [((), float(coefficient))]
            for nodes, weights in parts:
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
    keys = sorted(merged)
    return SparseGridRule(tuple(keys), tuple(merged[k] for k in keys), level, terms)


@dataclass(frozen=True)
class SparseGridOutput:
    """Moments of ``Y = f(X)`` by a sparse-grid rule.

    Attributes:
        mean: ``E[Y]``.
        variance: ``E[(Y - E Y)^2]`` (may be negative for a poorly resolved
            model, because some weights are negative).
        standard_deviation: ``sqrt(variance)``, NaN if the variance is
            negative.
        level: The level.
        evaluations: Number of distinct model evaluations.
        terms: Number of tensor products combined.
        weight_l1: ``sum |w|``, a measure of cancellation (one if every
            weight is positive).

    References:
        [EQ-MEAS-GUM-085].

    """

    mean: float
    variance: float
    standard_deviation: float
    level: int
    evaluations: int
    terms: int
    weight_l1: float


@_equation("EQ-MEAS-GUM-085")
@_scientific_method(
    "uncertis.propagate_sparse_grid", operation="uq.propagation.output_moments"
)
def propagate_sparse_grid(
    model: Callable[..., float], inputs: Sequence[Posterior], level: int = 3
) -> SparseGridOutput:
    """Propagate independent input posteriors through a model on a sparse grid.

    Args:
        model: Function of ``len(inputs)`` real arguments.
        inputs: One to ten independent input posteriors.
        level: Level ``L``, 0 to 12.

    Returns:
        The mean and the variance of the output as weighted sums over the
        merged nodes, ``sum w f(x)`` and ``sum w (f(x) - mean)^2``.

    Raises:
        ValueError: If the rule cannot be built or the model returns a value
            that is not a finite real number.

    Equation:
        [EQ-MEAS-GUM-085].

    References:
        [EQ-MEAS-GUM-085]; derived here (the moments of a weighted sum over a
        rule that is exact for polynomials of total degree ``2 L + 1``).

    """
    rule = sparse_grid_rule(inputs, level)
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
