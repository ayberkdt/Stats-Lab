"""Robust fusion of correlated readings with Student-t errors and estimated dof.

The readings come in independent blocks. Block ``j`` holds ``n_j`` readings
``z_j = A_j x + e_j`` of the ``p`` common quantities ``x``, and its error is a
multivariate Student-t vector with ``nu`` degrees of freedom, scale matrix ``s R_j``
(``R_j`` a known covariance or correlation structure, ``s`` a scale that is 1 unless
estimated) [EQ-MEAS-FUS-031]. A block of one reading with ``R_j = u_j^2`` is the
independent-laboratory case of
:func:`uncertis.measurement.inference.profile_likelihood_sbc.robust_fusion`; a block of
several readings carries a known correlation between them.

The model is the scale mixture ``z_j | w_j ~ N(A_j x, s R_j / w_j)`` with
``w_j ~ Gamma(nu / 2, nu / 2)``. The expectation-maximization steps are the
weights ``E[w_j | z_j]`` and ``E[log w_j | z_j]`` (E-step), the weighted
generalized least squares for ``x`` and the closed form for ``s`` (M-step),
and a one-dimensional root of a monotone function for ``nu`` [EQ-MEAS-FUS-031],
[EQ-MEAS-FUS-032]. The covariance of ``x`` comes from the expected
information [EQ-MEAS-FUS-033].

What a block cannot do. One weight scales a whole block, so a single block
cannot flag one outlying reading inside it: with one block the estimate is
the generalized-least-squares one whatever ``nu`` is. Robustness comes from
comparing blocks. The degrees of freedom are weakly determined by a handful of
blocks; the estimate can run to the Gaussian limit (``gaussian_limit``) or to
very heavy tails, and the likelihood is reported so that the profile in ``nu``
can be inspected.

Not provided: errors correlated between blocks, per-reading mixing weights
inside a correlated block (the marginal likelihood has no closed form), and
censored or missing readings.

References:
    [EQ-MEAS-FUS-031], [EQ-MEAS-FUS-032], [EQ-MEAS-FUS-033],
    [REF-LANGE-LITTLE-TAYLOR-1989], [REF-DEMPSTER-LAIRD-RUBIN-1977].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import positive_real
from uncertis.measurement.estimation._shared import vec as _vec
from uncertis.measurement.estimation.consistency import _dense
from uncertis.numerics.linalg import (
    cholesky,
    inverse_spd,
    solve_lower,
    solve_spd,
    transpose,
)
from uncertis.numerics.linalg.dense import Matrix, Vector
from uncertis.numerics.special.polygamma import digamma, log_minus_digamma

__all__ = [
    "StudentTFusion",
    "independent_blocks",
    "solve_dof_equation",
    "student_t_fusion",
    "student_t_log_likelihood",
]


@dataclass(frozen=True)
class StudentTFusion:
    """Result of :func:`student_t_fusion`.

    Attributes:
        estimate: Maximum-likelihood estimate of the ``p`` quantities.
        covariance: Asymptotic covariance from the expected information at
            the estimated ``dof`` and ``scale`` (parameters of location are
            orthogonal to scale and ``dof`` for a symmetric density).
        dof: Degrees of freedom, fixed or estimated.
        scale: Scale factor ``s`` of the block covariances.
        weights: ``E[w_j | z_j]`` per block; small values mark blocks the
            model treats as outlying.
        mahalanobis: ``r_j' R_j^-1 r_j / s`` per block at the estimate.
        log_likelihood: Marginal log-likelihood at the estimate.
        iterations: Expectation-maximization iterations used.
        converged: Whether the log-likelihood change met the tolerance.
        gaussian_limit: ``True`` if the estimated ``dof`` reached its upper
            bound (the data do not distinguish the model from Gaussian).
        gls_estimate: The generalized-least-squares estimate (all weights 1).
        gls_covariance: Its covariance ``(sum A' R^-1 A)^-1`` at ``s = 1``.

    References:
        [EQ-MEAS-FUS-031], [EQ-MEAS-FUS-032], [EQ-MEAS-FUS-033].

    """

    estimate: Vector
    covariance: Matrix
    dof: float
    scale: float
    weights: Vector
    mahalanobis: Vector
    log_likelihood: float
    iterations: int
    converged: bool
    gaussian_limit: bool
    gls_estimate: Vector
    gls_covariance: Matrix


@dataclass(frozen=True)
class _Block:
    """One block whitened by the Cholesky factor of its covariance.

    Attributes:
        z: Whitened readings ``L^-1 z``.
        a: Whitened design ``L^-1 A``.
        logdet: ``log det R``.

    References:
        [EQ-MEAS-FUS-031].

    """

    z: Vector
    a: Matrix
    logdet: float


@_equation("EQ-MEAS-FUS-031")
@_scientific_method(
    "uncertis.independent_blocks",
    operation="measurement.estimation.independent_reading_blocks",
)
def independent_blocks(
    estimates: Sequence[float], standard_uncertainties: Sequence[float]
) -> tuple[list[list[float]], list[list[list[float]]]]:
    """Return one-reading blocks for independent laboratory estimates.

    Args:
        estimates: Laboratory estimates.
        standard_uncertainties: Declared positive standard uncertainties.

    Returns:
        ``(measurements, covariances)`` for :func:`student_t_fusion`, block
        ``j`` being ``[y_j]`` with covariance ``[[u_j^2]]``.

    Raises:
        ValueError: If the lengths differ or an uncertainty is not positive.

    Equation:
        [EQ-MEAS-FUS-031].

    References:
        [EQ-MEAS-FUS-031]. The independent-laboratory special case.

    """
    if len(estimates) != len(standard_uncertainties):
        raise ValueError("one standard uncertainty per estimate is required")
    if any(not u > 0.0 for u in standard_uncertainties):
        raise ValueError("standard uncertainties must be positive")
    return (
        [[float(y)] for y in estimates],
        [[[float(u) ** 2]] for u in standard_uncertainties],
    )


@_equation("EQ-MEAS-FUS-031")
def _broadcast(item: object, count: int, name: str) -> list[object]:
    """Return one matrix per block from a single matrix or a sequence of them.

    Args:
        item: A matrix (rows of numbers) used for every block, or a sequence
            with one matrix per block.
        count: Number of blocks.
        name: Name used in diagnostics.

    Returns:
        A list of ``count`` matrices.

    Raises:
        ValueError: If a sequence does not hold one matrix per block.

    References:
        [EQ-MEAS-FUS-031]. No mathematical equation is evaluated.

    """
    seq: list[object] = list(item)  # type: ignore[call-overload]
    first: Any = seq[0] if seq else None
    if first is not None and len(first) > 0 and isinstance(first[0], (int, float)):
        return [item] * count
    if len(seq) != count:
        raise ValueError(f"{name} must be one matrix or one per block")
    return seq


@_equation("EQ-MEAS-FUS-031")
def _prepare(
    measurements: Sequence[Sequence[float]],
    covariances: Sequence[Sequence[Sequence[float]]] | Sequence[Sequence[float]],
    designs: Sequence[Sequence[Sequence[float]]] | Sequence[Sequence[float]] | None,
) -> tuple[list[_Block], int]:
    """Validate the inputs and whiten every block.

    Args:
        measurements: One reading vector per block.
        covariances: One covariance per block, or a single covariance used
            for every block (all blocks then have the same length).
        designs: ``None`` (one common quantity), one design for all blocks,
            or one ``n_j x p`` design per block.

    Returns:
        The whitened blocks and the number ``p`` of quantities.

    Raises:
        ValueError: If shapes disagree or a covariance is not positive
            definite.

    References:
        [EQ-MEAS-FUS-031]. No mathematical equation is evaluated beyond the
        Cholesky whitening.

    """
    zs = [_vec(row, "measurements") for row in measurements]
    if not zs:
        raise ValueError("at least one block is required")
    count = len(zs)

    covs = [
        _dense(c, "covariance") for c in _broadcast(covariances, count, "covariances")
    ]
    if designs is None:
        des: list[Matrix] = [tuple((1.0,) for _ in z) for z in zs]
    else:
        des = [
            tuple(tuple(float(v) for v in row) for row in d)  # type: ignore[attr-defined]
            for d in _broadcast(designs, count, "designs")
        ]
    p = len(des[0][0])
    blocks: list[_Block] = []
    for z, cov, a in zip(zs, covs, des, strict=True):
        n = len(z)
        if len(cov) != n or len(a) != n or any(len(row) != p for row in a):
            raise ValueError("covariance and design must match the block length")
        if any(not math.isfinite(v) for row in a for v in row):
            raise ValueError("designs must be finite")
        lower = cholesky(cov)
        cols = tuple(
            solve_lower(lower, tuple(a[i][j] for i in range(n))) for j in range(p)
        )
        blocks.append(
            _Block(
                solve_lower(lower, z),
                transpose(cols),
                2.0 * math.fsum(math.log(lower[i][i]) for i in range(n)),
            )
        )
    return blocks, p


@_equation("EQ-MEAS-FUS-031")
def _wls(
    blocks: Sequence[_Block], weights: Sequence[float], p: int
) -> tuple[Vector, Matrix]:
    """Solve the weighted whitened normal equations.

    Args:
        blocks: Whitened blocks.
        weights: One non-negative weight per block.
        p: Number of quantities.

    Returns:
        ``(x, info)`` with ``info = sum w_j A_j' R_j^-1 A_j``.

    Raises:
        ValueError: If the quantities are not estimable.

    References:
        [EQ-MEAS-FUS-031]. Weighted generalized least squares.

    """
    info = [[0.0] * p for _ in range(p)]
    rhs = [0.0] * p
    for blk, w in zip(blocks, weights, strict=True):
        for i in range(p):
            rhs[i] += w * math.fsum(blk.a[k][i] * blk.z[k] for k in range(len(blk.z)))
            for j in range(p):
                info[i][j] += w * math.fsum(
                    blk.a[k][i] * blk.a[k][j] for k in range(len(blk.z))
                )
    matrix = tuple(tuple(row) for row in info)
    try:
        x = solve_spd(matrix, tuple(rhs))
    except ValueError as error:
        raise ValueError(
            "the quantities are not estimable from these blocks"
        ) from error
    return x, matrix


@_equation("EQ-MEAS-FUS-031")
def _delta(blk: _Block, x: Vector) -> float:
    """Return the squared whitened residual ``r' R^-1 r`` of one block.

    Args:
        blk: Whitened block.
        x: Quantities.

    Returns:
        ``|L^-1 z - L^-1 A x|^2``.

    References:
        [EQ-MEAS-FUS-031].

    """
    return math.fsum(
        (blk.z[k] - math.fsum(blk.a[k][i] * x[i] for i in range(len(x)))) ** 2
        for k in range(len(blk.z))
    )


@_equation("EQ-MEAS-FUS-031")
def _log_likelihood(
    blocks: Sequence[_Block], x: Vector, dof: float, scale: float
) -> float:
    """Return the marginal multivariate-t log-likelihood.

    Args:
        blocks: Whitened blocks.
        x: Quantities.
        dof: Degrees of freedom.
        scale: Scale factor ``s``.

    Returns:
        ``sum_j [lgamma((nu + n_j) / 2) - lgamma(nu / 2) - (n_j / 2)
        log(nu pi) - (1/2) log det (s R_j) - ((nu + n_j) / 2)
        log(1 + delta_j / (s nu))]``.

    References:
        [EQ-MEAS-FUS-031].

    """
    total = 0.0
    for blk in blocks:
        n = len(blk.z)
        d = _delta(blk, x) / scale
        total += (
            math.lgamma(0.5 * (dof + n))
            - math.lgamma(0.5 * dof)
            - 0.5 * n * math.log(dof * math.pi)
            - 0.5 * (blk.logdet + n * math.log(scale))
            - 0.5 * (dof + n) * math.log1p(d / dof)
        )
    return total


@_equation("EQ-MEAS-FUS-032")
@_scientific_method(
    "uncertis.solve_dof_equation",
    operation="stats.inference.degrees_of_freedom_estimate",
)
def solve_dof_equation(
    statistic: float, *, dof_min: float = 1e-2, dof_max: float = 1e6
) -> float:
    """Solve the degrees-of-freedom M-step ``log(nu/2) - psi(nu/2) + 1 + c = 0``.

    The left side decreases strictly in ``nu`` from ``+inf`` towards
    ``1 + c``, so there is one root when ``1 + c < 0`` is false and none
    otherwise; the root is then bracketed and found by bisection on
    ``log nu``.

    Args:
        statistic: ``c = mean_j (E[log w_j] - E[w_j])``, at most ``-1``
            whenever a root exists.
        dof_min: Lower end of the search interval, positive.
        dof_max: Upper end; returned when there is no root below it.

    Returns:
        The root, ``dof_max`` if the function is still positive at
        ``dof_max`` (Gaussian limit) and ``dof_min`` if it is already
        negative at ``dof_min``.

    Raises:
        ValueError: If an argument is not finite or the interval is empty.

    Equation:
        [EQ-MEAS-FUS-032].

    References:
        [EQ-MEAS-FUS-032]; derived here from the expected complete-data
        log-likelihood of the Gamma mixing law.

    """
    if not math.isfinite(statistic):
        raise ValueError("statistic must be finite")
    if not 0.0 < dof_min < dof_max:
        raise ValueError("need 0 < dof_min < dof_max")

    def g(nu: float) -> float:
        """Return ``log(nu/2) - psi(nu/2) + 1 + c``.

        References:
            [EQ-MEAS-FUS-032].

        """
        return log_minus_digamma(0.5 * nu) + 1.0 + statistic

    if g(dof_max) > 0.0:
        return dof_max
    if g(dof_min) < 0.0:
        return dof_min
    low, high = math.log(dof_min), math.log(dof_max)
    for _ in range(200):
        mid = 0.5 * (low + high)
        if g(math.exp(mid)) > 0.0:
            low = mid
        else:
            high = mid
        if high - low < 1e-15:
            break
    return math.exp(0.5 * (low + high))


@_equation("EQ-MEAS-FUS-031")
@_scientific_method(
    "uncertis.student_t_log_likelihood",
    operation="measurement.fusion.student_t_location",
)
def student_t_log_likelihood(
    measurements: Sequence[Sequence[float]],
    covariances: Sequence[Sequence[Sequence[float]]] | Sequence[Sequence[float]],
    estimate: Sequence[float],
    dof: float,
    *,
    scale: float = 1.0,
    designs: Sequence[Sequence[Sequence[float]]]
    | Sequence[Sequence[float]]
    | None = None,
) -> float:
    """Return the multivariate-t marginal log-likelihood of the blocks.

    Args:
        measurements: One reading vector per block.
        covariances: One covariance per block or a single one for all.
        estimate: The ``p`` quantities.
        dof: Degrees of freedom, positive.
        scale: Scale factor ``s`` of the covariances, positive.
        designs: ``None``, one design for all blocks or one per block.

    Returns:
        ``log L(x, nu, s)``.

    Raises:
        ValueError: If an input is invalid.

    Equation:
        [EQ-MEAS-FUS-031].

    References:
        [EQ-MEAS-FUS-031].

    """
    if not dof > 0.0 or not scale > 0.0:
        raise ValueError("dof and scale must be positive")
    blocks, p = _prepare(measurements, covariances, designs)
    x = _vec(estimate, "estimate")
    if len(x) != p:
        raise ValueError("estimate must have one entry per quantity")
    return _log_likelihood(blocks, x, dof, scale)


@_equation("EQ-MEAS-FUS-031")
@_equation("EQ-MEAS-FUS-032")
@_equation("EQ-MEAS-FUS-033")
@_source("REF-DEMPSTER-LAIRD-RUBIN-1977", where=None, relation="background")
@_source("REF-LANGE-LITTLE-TAYLOR-1989", where=None, relation="background")
@_scientific_method(
    "uncertis.student_t_fusion", operation="measurement.fusion.student_t_location"
)
def student_t_fusion(
    measurements: Sequence[Sequence[float]],
    covariances: Sequence[Sequence[Sequence[float]]] | Sequence[Sequence[float]],
    *,
    designs: Sequence[Sequence[Sequence[float]]]
    | Sequence[Sequence[float]]
    | None = None,
    dof: float | None = None,
    estimate_scale: bool = False,
    initial_dof: float = 4.0,
    dof_bounds: tuple[float, float] = (1e-2, 1e6),
    tolerance: float = 1e-10,
    max_iterations: int = 2000,
) -> StudentTFusion:
    """Fuse blocks of correlated readings with Student-t errors by EM.

    Args:
        measurements: One reading vector per block; blocks are independent.
        covariances: One known covariance (or correlation) matrix per block,
            or a single matrix used for every block.
        designs: ``None`` for one common quantity, one ``n x p`` design for
            all blocks, or one design per block.
        dof: Fixed degrees of freedom, or ``None`` to estimate them (at
            least three blocks are then required).
        estimate_scale: Estimate the scale ``s`` of the covariances by
            ``s = sum_j w_j delta_j / sum_j n_j`` instead of fixing it at 1.
        initial_dof: Start value when ``dof`` is estimated.
        dof_bounds: Search interval of the degrees-of-freedom step.
        tolerance: Relative log-likelihood change that ends the iteration.
        max_iterations: Iteration limit.

    Returns:
        The estimate with covariance, weights, degrees of freedom, scale,
        log-likelihood and the generalized-least-squares comparison.

    Raises:
        ValueError: If the inputs are inconsistent, the quantities are not
            estimable or an option is out of range.

    Equation:
        [EQ-MEAS-FUS-031], [EQ-MEAS-FUS-032], [EQ-MEAS-FUS-033].

    References:
        [REF-LANGE-LITTLE-TAYLOR-1989], [REF-DEMPSTER-LAIRD-RUBIN-1977]. The
        error model is a declaration, not something the data prove.

    """
    positive_real(tolerance, "tolerance")
    blocks, p = _prepare(measurements, covariances, designs)
    count = len(blocks)
    sizes = [len(b.z) for b in blocks]
    if dof is not None and not (math.isfinite(dof) and dof > 0.0):
        raise ValueError("dof must be positive and finite")
    if dof is None and count < 3:
        raise ValueError("at least three blocks are needed to estimate dof")
    if not initial_dof > 0.0 or not tolerance > 0.0 or max_iterations < 1:
        raise ValueError("initial_dof, tolerance and max_iterations must be positive")
    lo, hi = dof_bounds
    if sum(sizes) <= p:
        raise ValueError("more quantities than readings")
    ones = [1.0] * count
    gls_x, gls_info = _wls(blocks, ones, p)
    nu = float(dof) if dof is not None else min(max(initial_dof, lo), hi)
    x = gls_x
    scale = 1.0
    if estimate_scale:
        scale = math.fsum(_delta(b, x) for b in blocks) / sum(sizes)
        if not scale > 0.0:
            raise ValueError("the generalized-least-squares fit is exact; no scale")
    previous = _log_likelihood(blocks, x, nu, scale)
    weights = [1.0] * count
    converged = False
    iterations = 0
    for step in range(1, max_iterations + 1):
        iterations = step
        deltas = [_delta(b, x) / scale for b in blocks]
        weights = [(nu + n) / (nu + d) for n, d in zip(sizes, deltas, strict=True)]
        x, _ = _wls(blocks, weights, p)
        if estimate_scale:
            scale = math.fsum(
                w * _delta(b, x) for w, b in zip(weights, blocks, strict=True)
            ) / sum(sizes)
        if dof is None:
            mean_stat = (
                math.fsum(
                    digamma(0.5 * (nu + n)) - math.log(0.5 * (nu + d)) - w
                    for n, d, w in zip(sizes, deltas, weights, strict=True)
                )
                / count
            )
            nu = solve_dof_equation(mean_stat, dof_min=lo, dof_max=hi)
        current = _log_likelihood(blocks, x, nu, scale)
        if abs(current - previous) <= tolerance * (1.0 + abs(current)):
            converged = True
            previous = current
            break
        previous = current
    deltas = [_delta(b, x) / scale for b in blocks]
    weights = [(nu + n) / (nu + d) for n, d in zip(sizes, deltas, strict=True)]
    info = [[0.0] * p for _ in range(p)]
    for blk, n in zip(blocks, sizes, strict=True):
        factor = (nu + n) / (nu + n + 2.0) / scale
        for i in range(p):
            for j in range(p):
                info[i][j] += factor * math.fsum(
                    blk.a[k][i] * blk.a[k][j] for k in range(n)
                )
    covariance = inverse_spd(tuple(tuple(r) for r in info))
    gls_cov = inverse_spd(gls_info)
    return StudentTFusion(
        x,
        covariance,
        nu,
        scale,
        tuple(weights),
        tuple(deltas),
        previous,
        iterations,
        converged,
        dof is None and nu >= hi,
        gls_x,
        gls_cov,
    )
