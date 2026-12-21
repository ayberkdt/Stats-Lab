"""Fusion with errors correlated across sensors and per-reading outlier weights.

Two additions to the fusion code of this package, both for blocks of readings
``z_j = A_j x + e_j`` of ``p`` common quantities ``x``.

Correlation across blocks. When the sensors share a reference, a calibration
or an environment, their errors are correlated across blocks and the joint
error covariance ``Sigma`` is not block diagonal. :func:`common_mode_covariance`
builds the covariance of the model ``e_j = b_j 1 + eps_j`` with independent
within-block parts ``eps_j ~ N(0, R_j)`` and a systematic part
``b ~ N(0, T)``, ``T_jk = rho_jk tau_j tau_k``, so that
``Sigma_jk = delta_jk R_j + T_jk 1 1'`` [EQ-MEAS-FUS-043];
:func:`assemble_block_covariance` takes any cross-covariance blocks. The
generalized-least-squares estimate ``x = (A' Sigma^-1 A)^-1 A' Sigma^-1 z``
with covariance ``(A' Sigma^-1 A)^-1`` is :func:`correlated_gls_fusion`
[EQ-MEAS-FUS-044]. The estimator itself is the one of
:func:`uncertis.measurement.estimation.consistency.gls_fusion`; what is new here is the
block bookkeeping and the covariance builders.

Outlier weights inside a correlated block. The Student-t fusion of
:mod:`uncertis.measurement.estimation.fusion_student_t` gives one weight to a whole
block and so cannot flag one reading inside a correlated block. Here each block is
whitened by the lower Cholesky factor ``L_j`` of ``R_j``, and each *whitened* component
carries its own scale-mixture weight: ``L_j^-1 (z_j - A_j x)`` has independent
components ``N(0, s / w_ji)`` with ``w_ji ~ Gamma(nu/2, nu/2)`` [EQ-MEAS-FUS-045]. The
weights apply to decorrelated residuals; they belong to the readings themselves only
when ``R_j`` is diagonal, and a different order of the readings in a correlated block (a
different Cholesky factor) is a different model. The marginal law of ``z_j`` is then not
a multivariate ``t`` but a product of independent ``t`` laws in the whitened
coordinates, which is what makes a closed-form likelihood and a per-reading weight
possible.

References:
    [EQ-MEAS-FUS-043], [EQ-MEAS-FUS-044], [EQ-MEAS-FUS-045],
    [EQ-MEAS-FUS-007], [EQ-MEAS-FUS-031], [REF-LANGE-LITTLE-TAYLOR-1989],
    [REF-DEMPSTER-LAIRD-RUBIN-1977].

"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.measurement.estimation._shared import vec as _vec
from uncertis.measurement.estimation.consistency import _dense
from uncertis.measurement.estimation.fusion_student_t import (
    _Block,
    _prepare,
    solve_dof_equation,
)
from uncertis.numerics.linalg import (
    cholesky,
    cholesky_semidefinite,
    inverse_spd,
    solve_lower,
    solve_spd,
)
from uncertis.numerics.linalg.dense import Matrix, Vector
from uncertis.numerics.special.polygamma import digamma

__all__ = [
    "CholeskyTFusion",
    "CorrelatedGls",
    "assemble_block_covariance",
    "cholesky_t_fusion",
    "cholesky_t_log_likelihood",
    "common_mode_covariance",
    "correlated_gls_fusion",
]


@dataclass(frozen=True)
class CorrelatedGls:
    """Result of :func:`correlated_gls_fusion`.

    Attributes:
        estimate: The ``p`` quantities.
        covariance: ``(A' Sigma^-1 A)^-1``.
        weights: ``p x N`` matrix ``(A' Sigma^-1 A)^-1 A' Sigma^-1``; the
            estimate is ``weights z`` over the stacked readings.
        residuals: Raw residuals ``z - A x``, one tuple per block.
        chi_square: ``(z - A x)' Sigma^-1 (z - A x)``.
        degrees_of_freedom: ``N - p``.

    References:
        [EQ-MEAS-FUS-044].

    """

    estimate: Vector
    covariance: Matrix
    weights: Matrix
    residuals: tuple[Vector, ...]
    chi_square: float
    degrees_of_freedom: int


@dataclass(frozen=True)
class CholeskyTFusion:
    """Result of :func:`cholesky_t_fusion`.

    Attributes:
        estimate: The ``p`` quantities.
        covariance: Asymptotic covariance from the expected information,
            ``[(nu + 1) / (nu + 3) / s * sum_j B_j' B_j]^-1`` with
            ``B_j = L_j^-1 A_j``.
        dof: Degrees of freedom, fixed or estimated.
        scale: Scale ``s`` of the whitened components.
        weights: ``E[w_ji | z]`` per block and whitened component; small
            values mark whitened residuals the model treats as outlying.
        whitened_residuals: ``L_j^-1 (z_j - A_j x) / sqrt(s)`` per block.
        log_likelihood: Log-likelihood of the blocks at the estimate,
            including the Jacobian of the whitening.
        iterations: Expectation-maximization iterations used.
        converged: Whether the log-likelihood change met the tolerance.
        gaussian_limit: ``True`` if an estimated ``dof`` reached its upper
            bound.

    References:
        [EQ-MEAS-FUS-045].

    """

    estimate: Vector
    covariance: Matrix
    dof: float
    scale: float
    weights: tuple[Vector, ...]
    whitened_residuals: tuple[Vector, ...]
    log_likelihood: float
    iterations: int
    converged: bool
    gaussian_limit: bool


@_equation("EQ-MEAS-FUS-043")
def _cov_blocks(
    block_covariances: Sequence[Sequence[Sequence[float]]],
) -> list[Matrix]:
    """Validate the within-block covariances.

    Args:
        block_covariances: One positive-definite matrix per block.

    Returns:
        The matrices as tuples of tuples.

    Raises:
        ValueError: If there is no block or a matrix is not positive definite.

    References:
        [EQ-MEAS-FUS-043]. No mathematical equation is evaluated.

    """
    blocks = [_dense(c, "block covariance") for c in block_covariances]
    if not blocks:
        raise ValueError("at least one block is required")
    return blocks


@_equation("EQ-MEAS-FUS-043")
def _offsets(blocks: Sequence[Matrix]) -> list[int]:
    """Return the first index of each block in the stacked vector.

    Args:
        blocks: The block covariances.

    Returns:
        Offsets ``0, n_1, n_1 + n_2, ...`` (one more than the blocks).

    References:
        [EQ-MEAS-FUS-043]. No mathematical equation is evaluated.

    """
    out = [0]
    for b in blocks:
        out.append(out[-1] + len(b))
    return out


@_equation("EQ-MEAS-FUS-043")
@_scientific_method(
    "uncertis.common_mode_covariance",
    operation="measurement.estimation.common_mode_joint_covariance",
)
def common_mode_covariance(
    block_covariances: Sequence[Sequence[Sequence[float]]],
    systematic_scales: Sequence[float],
    correlation: Sequence[Sequence[float]],
) -> Matrix:
    """Return the joint covariance of sensors with a correlated systematic part.

    The error of block ``j`` is ``b_j 1 + eps_j`` with ``eps_j ~ N(0, R_j)``
    independent across blocks and ``b ~ N(0, T)``,
    ``T_jk = rho_jk tau_j tau_k``, independent of ``eps``. Then
    ``Sigma_jk = delta_jk R_j + T_jk 1 1'``.

    Args:
        block_covariances: Within-block covariances ``R_j``, positive definite.
        systematic_scales: Standard deviations ``tau_j >= 0`` of ``b_j``.
        correlation: Symmetric positive-semidefinite matrix ``rho`` with unit
            diagonal, the known cross-sensor correlation of the systematic
            parts.

    Returns:
        The ``N x N`` joint covariance, ``N = sum_j n_j``.

    Raises:
        ValueError: If a shape disagrees, a scale is negative, ``rho`` is not
            a correlation matrix or the result is not positive definite.

    Equation:
        [EQ-MEAS-FUS-043].

    References:
        [EQ-MEAS-FUS-043]; derived here.

    """
    blocks = _cov_blocks(block_covariances)
    m = len(blocks)
    tau = _vec(systematic_scales, "systematic_scales")
    rho = tuple(tuple(float(v) for v in row) for row in correlation)
    if len(tau) != m or len(rho) != m or any(len(r) != m for r in rho):
        raise ValueError("scales and correlation must have one entry per block")
    if any(t < 0.0 for t in tau):
        raise ValueError("systematic_scales must be non-negative")
    for i in range(m):
        if abs(rho[i][i] - 1.0) > 1e-12:
            raise ValueError("correlation must have a unit diagonal")
        for j in range(m):
            if abs(rho[i][j] - rho[j][i]) > 1e-12 * (1.0 + abs(rho[i][j])):
                raise ValueError("correlation must be symmetric")
    try:
        cholesky_semidefinite(rho)
    except ValueError as error:
        raise ValueError("correlation must be positive semidefinite") from error
    off = _offsets(blocks)
    size = off[-1]
    joint = [[0.0] * size for _ in range(size)]
    for j in range(m):
        for k in range(m):
            shared = rho[j][k] * tau[j] * tau[k]
            for a in range(len(blocks[j])):
                for b in range(len(blocks[k])):
                    joint[off[j] + a][off[k] + b] = shared + (
                        blocks[j][a][b] if j == k else 0.0
                    )
    result = tuple(tuple(r) for r in joint)
    try:
        cholesky(result)
    except ValueError as error:
        raise ValueError("the joint covariance is not positive definite") from error
    return result


@_equation("EQ-MEAS-FUS-043")
@_scientific_method(
    "uncertis.assemble_block_covariance",
    operation="measurement.estimation.correlated_block_covariance",
)
def assemble_block_covariance(
    block_covariances: Sequence[Sequence[Sequence[float]]],
    cross_covariances: Mapping[tuple[int, int], Sequence[Sequence[float]]],
) -> Matrix:
    """Assemble a joint covariance from diagonal and cross-covariance blocks.

    Args:
        block_covariances: ``Sigma_jj``, positive definite.
        cross_covariances: ``Sigma_jk`` for the pairs ``(j, k)`` with
            ``j < k`` (zero blocks may be left out); the lower triangle is the
            transpose.

    Returns:
        The ``N x N`` joint covariance.

    Raises:
        ValueError: If an index is out of range or not ``j < k``, a block has
            the wrong shape or the result is not positive definite.

    Equation:
        [EQ-MEAS-FUS-043].

    References:
        [EQ-MEAS-FUS-043]. No mathematical equation is evaluated beyond the
        placement of the blocks.

    """
    blocks = _cov_blocks(block_covariances)
    m = len(blocks)
    off = _offsets(blocks)
    size = off[-1]
    joint = [[0.0] * size for _ in range(size)]
    for j in range(m):
        for a in range(len(blocks[j])):
            for b in range(len(blocks[j])):
                joint[off[j] + a][off[j] + b] = blocks[j][a][b]
    for (j, k), raw in cross_covariances.items():
        if not 0 <= j < k < m:
            raise ValueError("cross_covariances keys must satisfy 0 <= j < k < blocks")
        c = tuple(tuple(float(v) for v in row) for row in raw)
        if len(c) != len(blocks[j]) or any(len(r) != len(blocks[k]) for r in c):
            raise ValueError("a cross-covariance block has the wrong shape")
        if any(not math.isfinite(v) for row in c for v in row):
            raise ValueError("cross_covariances must be finite")
        for a in range(len(c)):
            for b in range(len(c[0])):
                joint[off[j] + a][off[k] + b] = c[a][b]
                joint[off[k] + b][off[j] + a] = c[a][b]
    result = tuple(tuple(r) for r in joint)
    try:
        cholesky(result)
    except ValueError as error:
        raise ValueError("the joint covariance is not positive definite") from error
    return result


@_equation("EQ-MEAS-FUS-044")
def _stack(
    measurements: Sequence[Sequence[float]],
    designs: Sequence[Sequence[Sequence[float]]] | None,
) -> tuple[Vector, Matrix, list[int]]:
    """Stack the blocks into one reading vector and one design.

    Args:
        measurements: One reading vector per block.
        designs: ``None`` for one common quantity, or one ``n_j x p`` design
            per block.

    Returns:
        ``(z, A, sizes)``.

    Raises:
        ValueError: If shapes disagree or an entry is not finite.

    References:
        [EQ-MEAS-FUS-044]. No mathematical equation is evaluated.

    """
    zs = [_vec(row, "measurements") for row in measurements]
    if not zs:
        raise ValueError("at least one block is required")
    sizes = [len(z) for z in zs]
    if designs is None:
        rows: list[Vector] = [(1.0,) for z in zs for _ in z]
    else:
        if len(designs) != len(zs):
            raise ValueError("designs must hold one matrix per block")
        rows = []
        for z, d in zip(zs, designs, strict=True):
            mat = tuple(tuple(float(v) for v in row) for row in d)
            if len(mat) != len(z):
                raise ValueError("a design must have one row per reading")
            rows.extend(mat)
    p = len(rows[0])
    if p < 1 or any(len(r) != p for r in rows):
        raise ValueError("designs must share one non-zero column count")
    if any(not math.isfinite(v) for r in rows for v in r):
        raise ValueError("designs must be finite")
    z_all = tuple(v for z in zs for v in z)
    return z_all, tuple(rows), sizes


@_equation("EQ-MEAS-FUS-007")
@_equation("EQ-MEAS-FUS-044")
@_scientific_method(
    "uncertis.correlated_gls_fusion",
    operation="measurement.estimation.block_gls_fusion",
)
def correlated_gls_fusion(
    measurements: Sequence[Sequence[float]],
    covariance: Sequence[Sequence[float]],
    *,
    designs: Sequence[Sequence[Sequence[float]]] | None = None,
) -> CorrelatedGls:
    """Fuse blocks of readings with a joint error covariance by GLS.

    The readings of all blocks are stacked in order, ``z = A x + e`` with
    ``Var(e) = Sigma`` over all blocks. ``Sigma = L L'`` is whitened and the
    normal equations of the whitened problem are solved.

    Args:
        measurements: One reading vector per block.
        covariance: The ``N x N`` joint covariance in the stacking order, for
            example from :func:`common_mode_covariance`.
        designs: ``None`` for one common quantity, or one ``n_j x p`` design
            per block.

    Returns:
        The estimate, its covariance, the weights, the residuals and the
        chi-square statistic.

    Raises:
        ValueError: If shapes disagree, ``Sigma`` is not positive definite or
            the quantities are not estimable.

    Equation:
        [EQ-MEAS-FUS-044].

    References:
        [EQ-MEAS-FUS-044], [EQ-MEAS-FUS-007]; derived here (the generalized
        least-squares estimator is standard).

    """
    z, a, sizes = _stack(measurements, designs)
    n, p = len(z), len(a[0])
    sigma = _dense(covariance, "covariance")
    if len(sigma) != n:
        raise ValueError("covariance must be N x N for the N stacked readings")
    if n <= p:
        raise ValueError("more quantities than readings")
    lower = cholesky(sigma)
    y = solve_lower(lower, z)
    cols = [solve_lower(lower, tuple(a[i][j] for i in range(n))) for j in range(p)]
    info = tuple(
        tuple(math.fsum(cols[i][k] * cols[j][k] for k in range(n)) for j in range(p))
        for i in range(p)
    )
    rhs = tuple(math.fsum(cols[i][k] * y[k] for k in range(n)) for i in range(p))
    try:
        x = solve_spd(info, rhs)
        cov = inverse_spd(info)
    except ValueError as error:
        raise ValueError("the quantities are not estimable") from error
    sa = [solve_spd(sigma, tuple(a[i][j] for i in range(n))) for j in range(p)]
    weights = tuple(
        tuple(math.fsum(cov[i][m] * sa[m][k] for m in range(p)) for k in range(n))
        for i in range(p)
    )
    raw = tuple(z[k] - math.fsum(a[k][i] * x[i] for i in range(p)) for k in range(n))
    chi = math.fsum(
        (y[k] - math.fsum(cols[i][k] * x[i] for i in range(p))) ** 2 for k in range(n)
    )
    residuals: list[Vector] = []
    start = 0
    for size in sizes:
        residuals.append(raw[start : start + size])
        start += size
    return CorrelatedGls(x, cov, weights, tuple(residuals), chi, n - p)


@_equation("EQ-MEAS-FUS-045")
def _residuals(blocks: Sequence[_Block], x: Vector) -> list[Vector]:
    """Return the whitened residuals ``y_j - B_j x`` of every block.

    Args:
        blocks: Whitened blocks of :func:`_prepare`.
        x: Quantities.

    Returns:
        One residual vector per block.

    References:
        [EQ-MEAS-FUS-045].

    """
    out: list[Vector] = []
    for blk in blocks:
        z, a = blk.z, blk.a
        out.append(
            tuple(
                z[k] - math.fsum(a[k][i] * x[i] for i in range(len(x)))
                for k in range(len(z))
            )
        )
    return out


@_equation("EQ-MEAS-FUS-045")
def _weighted_fit(
    blocks: Sequence[_Block], weights: Sequence[Vector], p: int
) -> Vector:
    """Solve the per-row weighted whitened normal equations.

    Args:
        blocks: Whitened blocks of :func:`_prepare`.
        weights: One non-negative weight per whitened component.
        p: Number of quantities.

    Returns:
        ``(sum B' W B)^-1 sum B' W y``.

    Raises:
        ValueError: If the quantities are not estimable.

    References:
        [EQ-MEAS-FUS-045].

    """
    info = [[0.0] * p for _ in range(p)]
    rhs = [0.0] * p
    for blk, w in zip(blocks, weights, strict=True):
        z, a = blk.z, blk.a
        for k in range(len(z)):
            for i in range(p):
                rhs[i] += w[k] * a[k][i] * z[k]
                for j in range(p):
                    info[i][j] += w[k] * a[k][i] * a[k][j]
    try:
        return solve_spd(tuple(tuple(r) for r in info), tuple(rhs))
    except ValueError as error:
        raise ValueError("the quantities are not estimable") from error


@_equation("EQ-MEAS-FUS-045")
def _loglik(blocks: Sequence[_Block], x: Vector, dof: float, scale: float) -> float:
    """Return the log-likelihood of independent ``t`` whitened components.

    Args:
        blocks: Whitened blocks of :func:`_prepare`.
        x: Quantities.
        dof: Degrees of freedom.
        scale: Scale ``s``.

    Returns:
        ``sum_ji [lgamma((nu + 1)/2) - lgamma(nu/2) - (1/2) log(nu pi s) -
        ((nu + 1)/2) log(1 + e_ji^2 / (s nu))] - (1/2) sum_j log det R_j``.

    References:
        [EQ-MEAS-FUS-045].

    """
    total = 0.0
    for blk, res in zip(blocks, _residuals(blocks, x), strict=True):
        total -= 0.5 * blk.logdet
        for e in res:
            total += (
                math.lgamma(0.5 * (dof + 1.0))
                - math.lgamma(0.5 * dof)
                - 0.5 * math.log(dof * math.pi * scale)
                - 0.5 * (dof + 1.0) * math.log1p(e * e / (scale * dof))
            )
    return total


@_equation("EQ-MEAS-FUS-045")
@_scientific_method(
    "uncertis.cholesky_t_log_likelihood",
    operation="measurement.fusion.student_t_location",
)
def cholesky_t_log_likelihood(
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
    """Return the log-likelihood of the whitened-``t`` model.

    Args:
        measurements: One reading vector per block.
        covariances: One covariance per block or a single one for all.
        estimate: The ``p`` quantities.
        dof: Degrees of freedom, positive.
        scale: Scale ``s`` of the whitened components, positive.
        designs: ``None``, one design for all blocks or one per block.

    Returns:
        ``log L(x, nu, s)``, including the Jacobian of the whitening.

    Raises:
        ValueError: If an input is invalid.

    Equation:
        [EQ-MEAS-FUS-045].

    References:
        [EQ-MEAS-FUS-045]; derived here.

    """
    if not dof > 0.0 or not scale > 0.0:
        raise ValueError("dof and scale must be positive")
    blocks, p = _prepare(measurements, covariances, designs)
    x = _vec(estimate, "estimate")
    if len(x) != p:
        raise ValueError("estimate must have one entry per quantity")
    return _loglik(blocks, x, dof, scale)


@_equation("EQ-MEAS-FUS-031")
@_equation("EQ-MEAS-FUS-032")
@_equation("EQ-MEAS-FUS-045")
@_source("REF-DEMPSTER-LAIRD-RUBIN-1977", where=None, relation="background")
@_source("REF-LANGE-LITTLE-TAYLOR-1989", where=None, relation="background")
@_scientific_method(
    "uncertis.cholesky_t_fusion", operation="measurement.fusion.student_t_location"
)
def cholesky_t_fusion(
    measurements: Sequence[Sequence[float]],
    covariances: Sequence[Sequence[Sequence[float]]] | Sequence[Sequence[float]],
    *,
    designs: Sequence[Sequence[Sequence[float]]]
    | Sequence[Sequence[float]]
    | None = None,
    dof: float | None = None,
    estimate_scale: bool = False,
    scale: float = 1.0,
    initial_dof: float = 4.0,
    dof_bounds: tuple[float, float] = (1e-2, 1e6),
    tolerance: float = 1e-10,
    max_iterations: int = 5000,
) -> CholeskyTFusion:
    """Fuse correlated blocks with a Student-t weight per whitened reading.

    Every block is whitened by the lower Cholesky factor of its covariance,
    ``y_j = L_j^-1 z_j`` and ``B_j = L_j^-1 A_j``; the whitened components
    have independent scale-mixture errors, ``N(0, s / w_ji)`` with
    ``w_ji ~ Gamma(nu/2, nu/2)``. Expectation-maximization: ``E[w_ji] =
    (nu + 1) / (nu + e_ji^2 / s)`` with ``e_ji`` the whitened residual, the
    weighted least squares ``x = (sum B' W B)^-1 sum B' W y``, optionally
    ``s = sum w e^2 / N``, and the degrees of freedom from the root of
    ``log(nu/2) - psi(nu/2) + 1 + c = 0`` with ``c`` the mean of
    ``E[log w] - E[w]`` over all whitened components.

    Args:
        measurements: One reading vector per block; blocks are independent.
        covariances: One known covariance per block, or a single matrix for
            every block.
        designs: ``None`` for one common quantity, one ``n x p`` design for
            all blocks, or one design per block.
        dof: Fixed degrees of freedom, or ``None`` to estimate them (at least
            ten whitened components are then required).
        estimate_scale: Estimate the scale ``s`` instead of fixing it.
        scale: The fixed scale ``s`` of the whitened components when it is
            not estimated (default 1), positive.
        initial_dof: Start value when ``dof`` is estimated.
        dof_bounds: Search interval of the degrees-of-freedom step.
        tolerance: Relative log-likelihood change that ends the iteration.
        max_iterations: Iteration limit.

    Returns:
        The estimate, covariance, weights, whitened residuals and
        log-likelihood.

    Raises:
        ValueError: If the inputs are inconsistent, the quantities are not
            estimable or an option is out of range.

    Equation:
        [EQ-MEAS-FUS-045].

    References:
        [EQ-MEAS-FUS-045], [EQ-MEAS-FUS-031], [EQ-MEAS-FUS-032],
        [REF-LANGE-LITTLE-TAYLOR-1989], [REF-DEMPSTER-LAIRD-RUBIN-1977].

    """
    blocks, p = _prepare(measurements, covariances, designs)
    sizes = [len(b.z) for b in blocks]
    total = sum(sizes)
    if dof is not None and not (math.isfinite(dof) and dof > 0.0):
        raise ValueError("dof must be positive and finite")
    if dof is None and total < 10:
        raise ValueError("at least ten readings are needed to estimate dof")
    if not initial_dof > 0.0 or not tolerance > 0.0 or max_iterations < 1:
        raise ValueError("initial_dof, tolerance and max_iterations must be positive")
    if not (math.isfinite(scale) and scale > 0.0):
        raise ValueError("scale must be positive and finite")
    if total <= p:
        raise ValueError("more quantities than readings")
    lo, hi = dof_bounds
    nu = float(dof) if dof is not None else min(max(initial_dof, lo), hi)
    ones = [(1.0,) * n for n in sizes]
    x = _weighted_fit(blocks, ones, p)
    if estimate_scale:
        scale = math.fsum(e * e for r in _residuals(blocks, x) for e in r) / total
        if not scale > 0.0:
            raise ValueError("the generalized-least-squares fit is exact; no scale")
    previous = _loglik(blocks, x, nu, scale)
    converged = False
    iterations = 0
    for step in range(1, max_iterations + 1):
        iterations = step
        res = _residuals(blocks, x)
        weights = [tuple((nu + 1.0) / (nu + e * e / scale) for e in r) for r in res]
        x = _weighted_fit(blocks, weights, p)
        new_res = _residuals(blocks, x)
        if estimate_scale:
            scale = (
                math.fsum(
                    w * e * e
                    for ws, r in zip(weights, new_res, strict=True)
                    for w, e in zip(ws, r, strict=True)
                )
                / total
            )
        if dof is None:
            stat = (
                math.fsum(
                    digamma(0.5 * (nu + 1.0))
                    - math.log(0.5 * (nu + e * e / scale))
                    - (nu + 1.0) / (nu + e * e / scale)
                    for r in res
                    for e in r
                )
                / total
            )
            nu = solve_dof_equation(stat, dof_min=lo, dof_max=hi)
        current = _loglik(blocks, x, nu, scale)
        if abs(current - previous) <= tolerance * (1.0 + abs(current)):
            converged = True
            previous = current
            break
        previous = current
    res = _residuals(blocks, x)
    weights = [tuple((nu + 1.0) / (nu + e * e / scale) for e in r) for r in res]
    factor = (nu + 1.0) / (nu + 3.0) / scale
    info = [[0.0] * p for _ in range(p)]
    for blk in blocks:
        for k in range(len(blk.z)):
            for i in range(p):
                for j in range(p):
                    info[i][j] += factor * blk.a[k][i] * blk.a[k][j]
    covariance = inverse_spd(tuple(tuple(r) for r in info))
    root = math.sqrt(scale)
    return CholeskyTFusion(
        x,
        covariance,
        nu,
        scale,
        tuple(tuple(w) for w in weights),
        tuple(tuple(e / root for e in r) for r in res),
        previous,
        iterations,
        converged,
        dof is None and nu >= hi,
    )
