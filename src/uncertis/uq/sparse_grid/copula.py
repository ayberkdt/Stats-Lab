"""Sparse-grid propagation of correlated non-Gaussian input posteriors.

:mod:`uncertis.uq.sparse_grid.posteriors`, :mod:`uncertis.uq.sparse_grid.correlated`
and :mod:`uncertis.uq.sparse_grid.beta_lognormal` propagate **independent**
inputs of the normal, uniform, gamma, Student-t, beta and lognormal kinds, and
:func:`uncertis.uq.correlated_sparse_grid_rule` propagates correlated
**Gaussian** inputs. This module joins the two: inputs with the marginal
posteriors of those six kinds and a dependence given by a Gaussian copula
with a correlation matrix ``R``. ``R`` is the correlation of the **normal
scores** ``z``. It equals the Pearson correlation of the inputs only for
normal inputs: for a gamma (3, 0.5) and a beta (2, 5) on ``[0, 4]`` input at
``r = 0.6`` the inputs have Pearson correlation 0.585 (measured by a tensor
Gauss-Hermite rule of order 40 with the library quantiles). The rank
correlation is the quantity ``R`` controls (EQ-MEAS-GUM-142). The module
leaves the three modules unchanged and reuses their classes and the Smolyak
rule.

* **The copula map** [EQ-MEAS-GUM-140]. With ``w ~ N(0, I)`` and ``L`` the
  lower Cholesky factor of ``R`` (``L L' = R``, unit diagonal), ``z = L w``
  has standard normal margins and correlation ``R``, and the input ``i`` is
  ``x_i = F_i^-1(Phi(z_i))``. Each marginal law of ``x_i`` is ``F_i`` by
  construction; the dependence between the inputs is that of the Gaussian
  copula and nothing else. For a normal input ``F^-1(Phi(z)) = m + s z``
  and for a lognormal input ``exp(m + s z)``, both written directly; for the
  uniform, gamma, beta and Student-t inputs the inverse CDF is the
  ``quantile`` (``z <= 0``) or ``isf`` (``z > 0``, at ``Phi(-z)``, so that
  the upper tail of a gamma or Student-t input keeps its relative accuracy;
  near the end of a beta or uniform range only absolute accuracy is possible
  in doubles) of the existing
  :mod:`uncertis.stats.distributions` classes, and the round trip
  ``F(x) = Phi(z)`` is tested.
* **Refused correlation matrices** [EQ-MEAS-GUM-140]. A matrix is refused if
  it is not square of the size of the inputs, has a NaN or an infinite
  entry, has a diagonal entry farther than ``1e-12`` from one, is
  asymmetric by more than ``1e-12``, or is not positive definite: the
  Cholesky recursion is stopped when a squared pivot is not larger than
  ``1e-10``. The threshold is a stated choice, not a property of the
  mathematics; a matrix whose smallest pivot is near ``1e-10`` is decided
  by rounding and no test relies on one.
* **The rule and what it is exact for** [EQ-MEAS-GUM-141]. The Smolyak rule
  of level ``L`` of ``d`` independent standard normal inputs (the Gauss-Hermite
  rule in each ``w_j``, EQ-MEAS-GUM-084) integrates exactly every polynomial in
  ``w`` of total degree at most ``2 L + 1``. The map ``z = L w`` is linear, so
  that statement holds for polynomials in ``z`` as well, and for a model
  that is a polynomial in the inputs **only when every input is normal**
  (then ``x = m + s z``). For every other marginal the input
  ``F^-1(Phi(z))`` is **not** a polynomial in ``z`` (the uniform input is a
  normal distribution function of the score, the gamma, beta and Student-t
  inputs are inverse distribution functions, the lognormal input is
  ``exp``), so the rule is an approximation whose error falls with the level
  and which is **not** exact for a polynomial model in the inputs, unlike the
  independent rules for uniform, gamma and beta inputs (the independent rules
  for a Student-t input, a scale mixture in two dimensions, and for a
  lognormal input are approximations too). The error is measured by level,
  against closed forms of the marginal moments, in the tests and in
  ADR-0331. A Student-t input takes one dimension here (its inverse CDF), not
  the two of the scale mixture of the independent module, and must have more
  than two degrees of freedom, because its variance must be finite (the
  quantile functions accept any positive value; the refusal is this module's
  own). With ``2 < nu <= 4`` moments of order ``nu`` and above of a model do
  not exist, yet the rule still returns a number. The mean and the variance
  are the weighted sums of EQ-MEAS-GUM-085 (a negative weighted variance is
  reported as it is, with a NaN standard deviation).
* **Rank correlation of the copula** [EQ-MEAS-GUM-142]. For the Gaussian
  copula with correlation ``r`` of two inputs, Spearman's rho is
  ``(6 / pi) asin(r / 2)`` and, inversely, ``r = 2 sin(pi rho / 6)``. The
  relation does not depend on the marginals, because a rank correlation is
  invariant under increasing maps. It follows from
  ``rho_S = 12 E[F_1(X_1) F_2(X_2)] - 3`` and the orthant probability of a
  bivariate normal law with correlation ``r / 2`` (classical, EQ-MOD-COPULA-FIT-001,
  re-derived here and checked by simulation and by the sparse-grid rule
  applied to ``F_1(x_1) F_2(x_2)``). The two functions duplicate
  ``uncertis.uq.modeling.spearman_to_latent_correlation``: ``uq`` is layer 2 and
  ``modeling`` layer 3, so ``uq`` cannot import it; a test checks that the
  two agree.

What is derived here, what is classical and not read, what was read: the
Gaussian copula, the Cholesky factor, the orthant probability of a bivariate
normal law and the Smolyak combination are classical and were not read; the
composition of the maps, the exactness statement for polynomials in ``w``
and its failure for non-normal marginals and the thresholds are derived here;
the Spearman relation is classical (EQ-MOD-COPULA-FIT-001) and re-derived
here; no source was read for this module. Only the
Gaussian copula is provided: other dependence structures (Student-t, Clayton,
Gumbel and vine copulas, and any tail dependence) are not.

What the tests check: with ``R = I`` and normal or lognormal marginals the
result equals the independent rules of the existing modules at the same level
within ``1e-12`` (the rules are the same); with ``R = I`` and a uniform,
gamma, beta or Student-t marginal it differs from them and the difference is
measured by level (the two are different rules for the same integral); with
all-normal marginals it equals :func:`uncertis.uq.correlated_sparse_grid_rule`
within ``1e-12``; polynomial models of normal inputs against the closed
moments of the normal law at the degrees ``2 L + 1`` (exact) and above; the
mean and the variance of linear models against closed forms and against a
seeded Monte Carlo with the same copula within four standard errors; the
round trip of every inverse CDF; Spearman's rho by simulation and by the rule;
and the refusals.

References:
    [EQ-MEAS-GUM-140], [EQ-MEAS-GUM-141], [EQ-MEAS-GUM-142],
    [EQ-MEAS-GUM-084], [EQ-MEAS-GUM-085], [EQ-MEAS-GUM-090],
    [EQ-MOD-COPULA-FIT-001].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.stats.distributions import Beta, Gamma, Normal, StudentT
from uncertis.uq.sparse_grid.beta_lognormal import (
    BetaLognormalPosterior,
    BetaPosterior,
    LognormalPosterior,
)
from uncertis.uq.sparse_grid.correlated import (
    GammaPosterior,
    StudentTPosterior,
    _output,
)
from uncertis.uq.sparse_grid.posteriors import (
    _MAX_INPUTS,
    NormalPosterior,
    SparseGridOutput,
    SparseGridRule,
    UniformPosterior,
    _check_level,
    sparse_grid_rule,
)

__all__ = [
    "copula_correlation_from_spearman",
    "copula_input_value",
    "copula_spearman_rho",
    "copula_sparse_grid_rule",
    "correlation_cholesky_factor",
    "propagate_copula_sparse_grid",
]

_DIAGONAL_TOLERANCE = 1e-12
_SYMMETRY_TOLERANCE = 1e-12
_MIN_PIVOT = 1e-10
_MIN_DOF = 2.0
_MAX_EXP_ARGUMENT = 700.0
_STANDARD_NORMAL = Normal(0.0, 1.0)


@_equation("EQ-MEAS-GUM-090")
@_equation("EQ-MEAS-GUM-140")
@_scientific_method(
    "uncertis.correlation_cholesky_factor", operation="uq.copula.correlation_factor"
)
def correlation_cholesky_factor(
    correlation: Sequence[Sequence[float]], size: int | None = None
) -> tuple[tuple[float, ...], ...]:
    """Validate a correlation matrix and return its lower Cholesky factor.

    The matrix is refused unless it is square, finite, of unit diagonal and
    symmetric (both within ``1e-12``) and positive definite: the Cholesky
    recursion ``l_ii^2 = 1 - sum_(k < i) l_ik^2`` must stay above ``1e-10``
    at every row. The off-diagonal entry pair is averaged before the
    recursion.

    Args:
        correlation: Square matrix ``R`` given as a sequence of rows: the
            correlation of the normal scores, not the Pearson correlation of
            the inputs.
        size: Required number of rows (the number of inputs), or ``None`` to
            accept any size from one to ten.

    Returns:
        The lower triangular factor ``L`` with ``L L' = R``, as nested tuples.

    Raises:
        TypeError: If an entry is not a real number (a bool included).
        ValueError: If the matrix is not square, its size differs from
            ``size`` or is not between one and ten, an entry is NaN or
            infinite, the diagonal is not one, the matrix is not symmetric,
            or it is not positive definite by the threshold above.

    Equation:
        [EQ-MEAS-GUM-140].

    References:
        [EQ-MEAS-GUM-140], [EQ-MEAS-GUM-090].

    """
    rows = [list(row) for row in correlation]
    n = len(rows)
    if not 1 <= n <= _MAX_INPUTS:
        raise ValueError(f"the correlation matrix must have 1 to {_MAX_INPUTS} rows")
    if size is not None and n != size:
        raise ValueError(
            f"the correlation matrix has {n} rows but there are {size} inputs"
        )
    if any(len(row) != n for row in rows):
        raise ValueError("the correlation matrix must be square")
    r = [
        [require_finite_real(v, name="correlation entry") for v in row] for row in rows
    ]
    for i in range(n):
        if abs(r[i][i] - 1.0) > _DIAGONAL_TOLERANCE:
            raise ValueError("the correlation matrix must have a unit diagonal")
        for j in range(i):
            if abs(r[i][j] - r[j][i]) > _SYMMETRY_TOLERANCE:
                raise ValueError("the correlation matrix must be symmetric")
    factor = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i):
            cross = math.fsum(factor[i][k] * factor[j][k] for k in range(j))
            factor[i][j] = (0.5 * (r[i][j] + r[j][i]) - cross) / factor[j][j]
        pivot = 1.0 - math.fsum(factor[i][k] ** 2 for k in range(i))
        if not pivot > _MIN_PIVOT:
            raise ValueError(
                "the correlation matrix is not positive definite "
                f"(squared pivot {pivot:.3g} at row {i + 1}, threshold {_MIN_PIVOT})"
            )
        factor[i][i] = math.sqrt(pivot)
    return tuple(tuple(row) for row in factor)


@_equation("EQ-DIST-INV-001")
@_equation("EQ-MEAS-GUM-140")
@_scientific_method(
    "uncertis.copula_input_value", operation="uq.sparse_grid.copula_marginal_transform"
)
def copula_input_value(post: BetaLognormalPosterior, z: float) -> float:
    """Map a standard normal score to an input, ``F^-1(Phi(z))``.

    Args:
        post: The marginal posterior of the input (normal, uniform, gamma,
            Student t, beta or lognormal).
        z: Standard normal score of the input.

    Returns:
        ``m + s z`` for a normal input, ``exp(m + s z)`` for a lognormal
        input and the inverse CDF of the marginal law at ``Phi(z)`` for the
        others, taken as ``quantile(Phi(z))`` for ``z <= 0`` and as
        ``isf(Phi(-z))`` for ``z > 0``.

    Raises:
        TypeError: If ``z`` is not a real number or ``post`` is of another
            kind.
        ValueError: If ``z`` is not finite, a lognormal value would overflow
            or the value is not finite.

    Equation:
        [EQ-MEAS-GUM-140].

    References:
        [EQ-MEAS-GUM-140], [EQ-DIST-INV-001].

    """
    return _value(post, _law(post), require_finite_real(z, name="z"))


@_equation("EQ-DIST-INV-001")
@_equation("EQ-MEAS-GUM-140")
def _law(post: BetaLognormalPosterior) -> object | None:
    """Return the standardised library law of a marginal, or ``None``.

    Args:
        post: The marginal posterior.

    Returns:
        ``Beta``, ``Gamma`` (rate ``1 / scale``) or ``StudentT`` (location
        zero, scale one) for the posteriors that need an inverse CDF and
        ``None`` for the others.

    Raises:
        TypeError: If ``post`` is not one of the six kinds.

    Equation:
        [EQ-MEAS-GUM-140].

    References:
        [EQ-MEAS-GUM-140], [EQ-DIST-INV-001].

    """
    if isinstance(post, BetaPosterior):
        return Beta(post.alpha, post.beta)
    if isinstance(post, GammaPosterior):
        return Gamma(post.shape, 1.0 / post.scale)
    if isinstance(post, StudentTPosterior):
        return StudentT(post.dof)
    if isinstance(post, (NormalPosterior, UniformPosterior, LognormalPosterior)):
        return None
    raise TypeError(
        "every input must be a normal, uniform, gamma, Student t, beta or "
        "lognormal posterior"
    )


@_equation("EQ-DIST-INV-001")
@_equation("EQ-MEAS-GUM-140")
def _value(post: BetaLognormalPosterior, law: object | None, z: float) -> float:
    """Evaluate ``F^-1(Phi(z))`` for a validated score.

    Args:
        post: The marginal posterior.
        law: The result of :func:`_law` for ``post``.
        z: A finite standard normal score.

    Returns:
        The input value.

    Raises:
        ValueError: If a lognormal value would overflow or the value is not
            finite.

    Equation:
        [EQ-MEAS-GUM-140].

    References:
        [EQ-MEAS-GUM-140], [EQ-DIST-INV-001].

    """
    if isinstance(post, NormalPosterior):
        return post.mean + post.sd * z
    if isinstance(post, LognormalPosterior):
        argument = post.log_mean + post.log_sd * z
        if argument > _MAX_EXP_ARGUMENT:
            raise ValueError("a lognormal input value would overflow")
        return math.exp(argument)
    tail = _STANDARD_NORMAL.cdf(-abs(z))
    lower_half = z <= 0.0
    if isinstance(post, UniformPosterior):
        u = tail if lower_half else 1.0 - tail
        return post.lower + (post.upper - post.lower) * u
    if isinstance(post, BetaPosterior):
        assert isinstance(law, Beta)
        q = law.quantile(tail) if lower_half else law.isf(tail)
        value = post.lower + (post.upper - post.lower) * q
    elif isinstance(post, GammaPosterior):
        assert isinstance(law, Gamma)
        value = law.quantile(tail) if lower_half else law.isf(tail)
    else:
        assert isinstance(post, StudentTPosterior)
        assert isinstance(law, StudentT)
        q = law.quantile(tail) if lower_half else law.isf(tail)
        value = post.location + post.scale * q
    if not math.isfinite(value):
        raise ValueError("an input value is not finite")
    return value


@_equation("EQ-MEAS-GUM-141")
def _check_inputs(
    inputs: Sequence[BetaLognormalPosterior],
) -> tuple[BetaLognormalPosterior, ...]:
    """Validate the marginal posteriors.

    Args:
        inputs: The marginal posteriors.

    Returns:
        The tuple of posteriors.

    Raises:
        ValueError: If the number of inputs is not between one and ten, an
            input is of an unsupported kind or a Student t input has no
            finite variance (``dof <= 2``).

    Equation:
        [EQ-MEAS-GUM-141].

    References:
        [EQ-MEAS-GUM-141].

    """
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
    for p in posts:
        if isinstance(p, StudentTPosterior) and p.dof <= _MIN_DOF:
            raise ValueError(
                "a Student t input needs more than 2 degrees of freedom "
                "(a finite variance)"
            )
    return posts


@_equation("EQ-MEAS-GUM-084")
@_equation("EQ-MEAS-GUM-140")
@_equation("EQ-MEAS-GUM-141")
@_scientific_method(
    "uncertis.copula_sparse_grid_rule", operation="numerics.quadrature.sparse_grid_rule"
)
def copula_sparse_grid_rule(
    inputs: Sequence[BetaLognormalPosterior],
    correlation: Sequence[Sequence[float]],
    level: int,
) -> SparseGridRule:
    """Build the sparse-grid rule of inputs joined by a Gaussian copula.

    The Smolyak rule of ``d`` standard normal variables ``w`` (level ``L``,
    EQ-MEAS-GUM-084) is mapped by ``z = L_R w`` and ``x_i = F_i^-1(Phi(z_i))``;
    the weights are those of the rule in ``w``.

    Args:
        inputs: One to ten marginal posteriors (:class:`NormalPosterior`,
            :class:`UniformPosterior`, :class:`GammaPosterior`,
            :class:`StudentTPosterior` with more than two degrees of
            freedom, :class:`BetaPosterior` or :class:`LognormalPosterior`).
        correlation: The correlation matrix ``R`` of the Gaussian copula, that
            is of the normal scores, not the Pearson correlation of the
            inputs (see :func:`correlation_cholesky_factor` for what is
            refused).
        level: Level ``L`` from 0 to 12. The rule is exact for polynomials
            in ``w`` of total degree at most ``2 L + 1``, hence for a
            polynomial model of normal inputs; for any other marginal it is an
            approximation (see the module docstring).

    Returns:
        The rule in the values of the inputs, with the weights of the rule in
        ``w`` (some negative, adding up to one).

    Raises:
        TypeError: If a correlation entry is not a real number.
        ValueError: If the inputs, the correlation matrix or the level are
            invalid, a value of an input is not finite or the rule would
            have more than 400000 nodes.

    Equation:
        [EQ-MEAS-GUM-141].

    References:
        [EQ-MEAS-GUM-141], [EQ-MEAS-GUM-140], [EQ-MEAS-GUM-084].

    """
    _check_level(level)
    posts = _check_inputs(inputs)
    d = len(posts)
    factor = correlation_cholesky_factor(correlation, d)
    laws = [_law(p) for p in posts]
    white = sparse_grid_rule([NormalPosterior(0.0, 1.0)] * d, level)
    nodes: list[tuple[float, ...]] = []
    for w in white.nodes:
        point = []
        for i in range(d):
            z = math.fsum(factor[i][j] * w[j] for j in range(i + 1))
            point.append(_value(posts[i], laws[i], z))
        nodes.append(tuple(point))
    return SparseGridRule(tuple(nodes), white.weights, level, white.terms)


@_equation("EQ-MEAS-GUM-085")
@_equation("EQ-MEAS-GUM-141")
@_scientific_method(
    "uncertis.propagate_copula_sparse_grid",
    operation="uq.sparse_grid.propagate_correlated_posteriors",
)
def propagate_copula_sparse_grid(
    model: Callable[..., float],
    inputs: Sequence[BetaLognormalPosterior],
    correlation: Sequence[Sequence[float]],
    level: int = 3,
) -> SparseGridOutput:
    """Propagate correlated non-Gaussian input posteriors on a sparse grid.

    Args:
        model: Function of ``len(inputs)`` real arguments.
        inputs: One to ten marginal posteriors, as in
            :func:`copula_sparse_grid_rule`.
        correlation: The correlation matrix of the Gaussian copula, that is of
            the normal scores, not the Pearson correlation of the inputs.
        level: Level ``L``, 0 to 12.

    Returns:
        The mean and the variance of the output as weighted sums over the
        nodes. They are exact for a polynomial model of total degree at most
        ``2 L + 1`` (mean) and ``L`` (variance) when every input is normal;
        otherwise they approximate the integrals over the copula and the
        error falls with the level.

    Raises:
        ValueError: If the rule cannot be built or the model returns a value
            that is not a finite real number.

    Equation:
        [EQ-MEAS-GUM-141].

    References:
        [EQ-MEAS-GUM-141], [EQ-MEAS-GUM-085].

    """
    return _output(model, copula_sparse_grid_rule(inputs, correlation, level), level)


@_equation("EQ-MEAS-GUM-142")
@_equation("EQ-MOD-COPULA-FIT-001")
@_scientific_method(
    "uncertis.copula_spearman_rho", operation="uq.copula.spearman_relation"
)
def copula_spearman_rho(correlation: float) -> float:
    """Return Spearman's rho of a Gaussian copula, ``(6 / pi) asin(r / 2)``.

    Args:
        correlation: The correlation ``r`` of the two normal scores, in
            ``[-1, 1]``.

    Returns:
        Spearman's rank correlation of any two inputs joined by the copula
        with that correlation.

    Raises:
        TypeError: If ``correlation`` is not a real number.
        ValueError: If it is not finite or lies outside ``[-1, 1]``.

    Equation:
        [EQ-MEAS-GUM-142].

    References:
        [EQ-MEAS-GUM-142], [EQ-MOD-COPULA-FIT-001].

    """
    r = require_finite_real(correlation, name="correlation")
    if not -1.0 <= r <= 1.0:
        raise ValueError("correlation must lie in [-1, 1]")
    return 6.0 / math.pi * math.asin(0.5 * r)


@_equation("EQ-MEAS-GUM-142")
@_equation("EQ-MOD-COPULA-FIT-001")
@_scientific_method(
    "uncertis.copula_correlation_from_spearman", operation="uq.copula.spearman_relation"
)
def copula_correlation_from_spearman(rho: float) -> float:
    """Return the copula correlation of a Spearman rho, ``2 sin(pi rho / 6)``.

    Args:
        rho: Spearman's rank correlation, in ``[-1, 1]``.

    Returns:
        The correlation ``r`` of the Gaussian copula with that rho.

    Raises:
        TypeError: If ``rho`` is not a real number.
        ValueError: If it is not finite or lies outside ``[-1, 1]``.

    Equation:
        [EQ-MEAS-GUM-142].

    References:
        [EQ-MEAS-GUM-142], [EQ-MOD-COPULA-FIT-001].

    """
    value = require_finite_real(rho, name="rho")
    if not -1.0 <= value <= 1.0:
        raise ValueError("rho must lie in [-1, 1]")
    return max(-1.0, min(1.0, 2.0 * math.sin(math.pi * value / 6.0)))
