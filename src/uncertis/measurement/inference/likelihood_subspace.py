"""Likelihood-informed subspace of a linear-Gaussian measurement problem.

A parameter vector ``x ~ N(m_0, Gamma)`` is read through ``y = G x + e`` with
``e ~ N(0, Sigma)``. The data-misfit Hessian is ``H = G' Sigma^-1 G`` and the
posterior covariance is ``Gamma_post = (H + Gamma^-1)^-1``. The directions in
which the data are informative relative to the prior solve the generalized
eigenproblem

``H v_i = lambda_i Gamma^-1 v_i``,  ``v_i' Gamma^-1 v_j = delta_ij``

[EQ-MEAS-FUS-070]. With a Cholesky factor ``Gamma = L L'`` the problem is the
ordinary symmetric eigenproblem of the prior-preconditioned Hessian
``L' H L = U Lambda U'`` and ``v_i = L u_i``. Keeping the ``r`` leading
directions gives the low-rank posterior covariance

``Gamma_r = Gamma - sum_(i <= r) lambda_i / (1 + lambda_i) v_i v_i'``,

which is the full posterior when ``r = n`` [EQ-MEAS-FUS-070]. The error of the
truncated covariance is a nonnegative-definite matrix whose size has closed
forms in the discarded eigenvalues (trace, largest generalized eigenvalue and
the Foerstner-Moonen distance), and the averaging kernel of the parameters is
``A_r = I - Gamma_r Gamma^-1`` [EQ-MEAS-FUS-071], [EQ-MEAS-FUS-072].

Everything here is derived here and checked in the tests against dense
matrices (a direct inverse of ``H + Gamma^-1``, a generalized eigenproblem of
the posterior pencil, and the sensitivity of the posterior mean to the true
parameter); the classical statements this construction follows are the
low-rank update and the likelihood-informed subspace of the references named
below, which were not re-derived from the printed papers for this module. The
eigensolver is the cyclic Jacobi method of
:func:`uncertis.numerics.linalg.symmetric_eigen`, so the cost is cubic and the
dimension is limited to 200.

Not provided: a nonlinear forward map (the averaged Gauss-Newton Hessian of
:mod:`uncertis.inverse.function_space.subspaces` covers that case), a
matrix-free Hessian, and a non-Gaussian noise law.

References:
    [EQ-MEAS-FUS-070], [EQ-MEAS-FUS-071], [EQ-MEAS-FUS-072],
    [REF-SPANTINI-ETAL-2015], [REF-CUI-MARTIN-MARZOUK-SOLONEN-SPANTINI-2014],
    [REF-GOLUB-VANLOAN-2013].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.measurement.inference._shared import (
    solve_upper_transpose as _solve_upper_transpose,
)
from uncertis.numerics.linalg import (
    cholesky,
    matmul,
    matvec,
    solve_lower,
    solve_spd,
    symmetric_eigen,
    symmetrize,
    transpose,
)
from uncertis.numerics.linalg.dense import Matrix, Vector

__all__ = [
    "LikelihoodInformedSubspace",
    "SubspaceTruncationError",
    "likelihood_informed_subspace_linear",
]

_MAX_DIMENSION = 200


@dataclass(frozen=True)
class SubspaceTruncationError:
    """Size of the error of a rank-``r`` posterior covariance.

    The error matrix ``Gamma_r - Gamma_post`` is nonnegative definite; these
    are its trace, its largest eigenvalue relative to the posterior (the
    largest generalized eigenvalue of the pencil ``(Gamma_r, Gamma_post)``
    minus one) and the Foerstner-Moonen distance between the two covariances.

    Attributes:
        rank: Number ``r`` of kept directions.
        trace: ``tr(Gamma_r - Gamma_post)``.
        relative_loewner: ``lambda_(r+1)``, the largest eigenvalue of
            ``Gamma_post^(-1/2) (Gamma_r - Gamma_post) Gamma_post^(-1/2)``
            (zero at full rank).
        forstner: ``sqrt(sum_(i > r) ln^2(1 + lambda_i))``.

    References:
        [EQ-MEAS-FUS-071].

    """

    rank: int
    trace: float
    relative_loewner: float
    forstner: float


@dataclass(frozen=True)
class LikelihoodInformedSubspace:
    """Generalized eigenpairs of the data-misfit Hessian against the prior.

    Attributes:
        eigenvalues: ``lambda_1 >= ... >= lambda_n >= 0``, in descending
            order. A direction with ``lambda_i`` is one in which the data
            multiply the prior precision by ``1 + lambda_i``.
        directions: The vectors ``v_i = L u_i`` (one tuple per direction,
            in the order of ``eigenvalues``), normalized so that
            ``v_i' Gamma^-1 v_i = 1``.
        forward: The matrix ``G``.
        noise_covariance: ``Sigma``.
        prior_mean: ``m_0``.
        prior_covariance: ``Gamma``.
        prior_factor: The lower Cholesky factor ``L`` of ``Gamma``.

    References:
        [EQ-MEAS-FUS-070].

    """

    eigenvalues: Vector
    directions: tuple[Vector, ...]
    forward: Matrix
    noise_covariance: Matrix
    prior_mean: Vector
    prior_covariance: Matrix
    prior_factor: Matrix

    @property
    @_equation("EQ-MEAS-FUS-070")
    def dimension(self) -> int:
        """Return the number ``n`` of parameters.

        Returns:
            The length of the parameter vector.

        References:
            [EQ-MEAS-FUS-070]. No mathematical equation is evaluated.

        """
        return len(self.eigenvalues)

    @_equation("EQ-MEAS-FUS-070")
    def _check_rank(self, rank: int | None) -> int:
        """Return a validated rank, the full rank when ``rank`` is ``None``.

        Args:
            rank: Requested rank or ``None``.

        Returns:
            An integer in ``0 .. n``.

        Raises:
            ValueError: If the rank is outside ``0 .. n``.

        References:
            [EQ-MEAS-FUS-070]. No mathematical equation is evaluated.

        """
        if rank is None:
            return self.dimension
        if (
            isinstance(rank, bool)
            or not isinstance(rank, int)
            or not 0 <= rank <= self.dimension
        ):
            raise ValueError("rank must be an integer between 0 and the dimension")
        return rank

    @_equation("EQ-MEAS-FUS-070")
    def reductions(self) -> Vector:
        """Return the variance reduction ``lambda_i / (1 + lambda_i)``.

        Returns:
            One number in ``[0, 1)`` per direction, in the order of
            ``eigenvalues``: the fraction of the prior variance along
            ``v_i`` removed by the data.

        References:
            [EQ-MEAS-FUS-070]. The ratio is evaluated.

        """
        return tuple(lam / (1.0 + lam) for lam in self.eigenvalues)

    @_equation("EQ-MEAS-FUS-070")
    def posterior_covariance(self, rank: int | None = None) -> Matrix:
        """Return the rank-``r`` posterior covariance ``Gamma_r``.

        Args:
            rank: Number ``r`` of leading directions kept (default all,
                which is the full posterior covariance).

        Returns:
            ``Gamma - sum_(i <= r) lambda_i / (1 + lambda_i) v_i v_i'``.

        Raises:
            ValueError: If the rank is out of range.

        References:
            [EQ-MEAS-FUS-070].

        """
        r = self._check_rank(rank)
        n = self.dimension
        gain = self.reductions()
        rows = [list(row) for row in self.prior_covariance]
        for i in range(r):
            v = self.directions[i]
            for a in range(n):
                scale = gain[i] * v[a]
                for b in range(n):
                    rows[a][b] -= scale * v[b]
        return symmetrize(tuple(tuple(row) for row in rows))

    @_equation("EQ-MEAS-FUS-070")
    def _information_vector(self, data: Sequence[float]) -> Vector:
        """Return ``G' Sigma^-1 (y - G m_0)``.

        Args:
            data: The readings ``y``.

        Returns:
            The prior-centred data term of the posterior mean.

        Raises:
            ValueError: If the length of ``data`` disagrees with ``G``.

        References:
            [EQ-MEAS-FUS-070]. The linear combination is evaluated.

        """
        if len(data) != len(self.forward):
            raise ValueError("data must have one entry per row of the forward matrix")
        y = tuple(require_finite_real(v, name="data") for v in data)
        predicted = matvec(self.forward, self.prior_mean)
        resid = tuple(a - b for a, b in zip(y, predicted, strict=True))
        weighted = solve_spd(self.noise_covariance, resid)
        return matvec(transpose(self.forward), weighted)

    @_equation("EQ-MEAS-FUS-070")
    def posterior_mean(self, data: Sequence[float], rank: int | None = None) -> Vector:
        """Return the posterior mean with the rank-``r`` covariance.

        Args:
            data: The readings ``y``.
            rank: Number of kept directions (default all, the exact
                posterior mean).

        Returns:
            ``m_0 + Gamma_r G' Sigma^-1 (y - G m_0)``.

        Raises:
            ValueError: If the rank is out of range or ``data`` has the
                wrong length.

        References:
            [EQ-MEAS-FUS-070].

        """
        cov = self.posterior_covariance(rank)
        shift = matvec(cov, self._information_vector(data))
        return tuple(m + s for m, s in zip(self.prior_mean, shift, strict=True))

    @_equation("EQ-MEAS-FUS-071")
    def truncation_error(self, rank: int) -> SubspaceTruncationError:
        """Return the size of the error of the rank-``r`` covariance.

        Args:
            rank: Number ``r`` of kept directions.

        Returns:
            The trace, the relative Loewner size and the Foerstner distance
            of ``Gamma_r`` from the full posterior covariance.

        Raises:
            ValueError: If the rank is out of range.

        References:
            [EQ-MEAS-FUS-071].

        """
        r = self._check_rank(rank)
        n = self.dimension
        gain = self.reductions()
        trace = math.fsum(
            gain[i] * math.fsum(value * value for value in self.directions[i])
            for i in range(r, n)
        )
        loewner = self.eigenvalues[r] if r < n else 0.0
        forstner = math.sqrt(
            math.fsum(math.log1p(self.eigenvalues[i]) ** 2 for i in range(r, n))
        )
        return SubspaceTruncationError(r, trace, loewner, forstner)

    @_equation("EQ-MEAS-FUS-071")
    def truncation_errors(self) -> tuple[SubspaceTruncationError, ...]:
        """Return the truncation error for every rank ``0 .. n``.

        Returns:
            One record per rank, in increasing rank.

        References:
            [EQ-MEAS-FUS-071].

        """
        return tuple(self.truncation_error(r) for r in range(self.dimension + 1))

    @_equation("EQ-MEAS-FUS-071")
    def rank_for_forstner(self, tolerance: float) -> int:
        """Return the smallest rank with Foerstner distance at most ``tolerance``.

        Args:
            tolerance: Nonnegative finite distance.

        Returns:
            The smallest ``r`` with ``forstner(r) <= tolerance``.

        Raises:
            ValueError: If ``tolerance`` is negative or not finite.

        References:
            [EQ-MEAS-FUS-071].

        """
        tol = require_finite_real(tolerance, name="tolerance")
        if tol < 0.0:
            raise ValueError("tolerance must be non-negative")
        for r in range(self.dimension + 1):
            if self.truncation_error(r).forstner <= tol:
                return r
        return self.dimension

    @_equation("EQ-MEAS-FUS-072")
    def averaging_kernel(self, rank: int | None = None) -> Matrix:
        """Return the averaging kernel ``A_r = I - Gamma_r Gamma^-1``.

        Row ``j`` is the averaging kernel of parameter ``j``: the weights
        with which the posterior mean of ``x_j`` responds to a change of the
        true parameter vector (``E[m_post | x] = (I - A) m_0 + A x`` for the
        exact posterior covariance).

        Args:
            rank: Number of kept directions (default all).

        Returns:
            The ``n x n`` matrix
            ``sum_(i <= r) lambda_i / (1 + lambda_i) v_i w_i'`` with
            ``w_i = Gamma^-1 v_i``.

        Raises:
            ValueError: If the rank is out of range.

        References:
            [EQ-MEAS-FUS-072].

        """
        r = self._check_rank(rank)
        n = self.dimension
        gain = self.reductions()
        lower = self.prior_factor
        rows = [[0.0] * n for _ in range(n)]
        for i in range(r):
            v = self.directions[i]
            # w = Gamma^-1 v = L^-T L^-1 v = L^-T u_i, with L u_i = v_i.
            u = solve_lower(lower, v)
            w = _solve_upper_transpose(lower, u)
            for a in range(n):
                scale = gain[i] * v[a]
                for b in range(n):
                    rows[a][b] += scale * w[b]
        return tuple(tuple(row) for row in rows)

    @_equation("EQ-MEAS-FUS-072")
    def resolution(self, rank: int | None = None) -> Vector:
        """Return the diagonal of the averaging kernel.

        Args:
            rank: Number of kept directions (default all).

        Returns:
            ``A_jj`` for each parameter: near 1 when the data determine the
            parameter, near 0 when the posterior stays at the prior.

        Raises:
            ValueError: If the rank is out of range.

        References:
            [EQ-MEAS-FUS-072].

        """
        kernel = self.averaging_kernel(rank)
        return tuple(kernel[j][j] for j in range(self.dimension))


@_equation("EQ-MEAS-FUS-070")
def _square(matrix: Sequence[Sequence[float]], name: str) -> Matrix:
    """Return a finite square matrix as nested tuples.

    Args:
        matrix: Rows of numbers.
        name: Argument name for messages.

    Returns:
        The symmetrized matrix as a tuple of tuples.

    Raises:
        ValueError: If it is empty, ragged, not square, not finite or not
            symmetric.

    References:
        [EQ-MEAS-FUS-070]. No mathematical equation is evaluated.

    """
    rows = tuple(tuple(float(v) for v in row) for row in matrix)
    if not rows or any(len(row) != len(rows) for row in rows):
        raise ValueError(f"{name} must be a non-empty square matrix")
    if any(not math.isfinite(v) for row in rows for v in row):
        raise ValueError(f"{name} must be finite")
    return symmetrize(rows, name=name)


@_equation("EQ-MEAS-FUS-070")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 2.4, pp. 76-80; Section 8.1",
    review="locator_checked",
    relation="background",
    note=(
        "Supports spectral decomposition of the matrix once assembled. The "
        "likelihood-informed construction belongs to the inverse-problem "
        "source."
    ),
)
@_scientific_method(
    "uncertis.likelihood_informed_subspace_linear",
    operation="inverse.linear.likelihood_informed_subspace",
)
def likelihood_informed_subspace_linear(
    forward: Sequence[Sequence[float]],
    noise_covariance: Sequence[Sequence[float]],
    prior_covariance: Sequence[Sequence[float]],
    prior_mean: Sequence[float] | None = None,
) -> LikelihoodInformedSubspace:
    """Return the likelihood-informed subspace of a linear-Gaussian problem.

    Forms ``B = Sigma^(-1/2) G L`` through a Cholesky factor of ``Sigma``,
    diagonalizes ``B' B = L' H L`` with the Jacobi eigensolver and sorts the
    eigenvalues in descending order (tiny negative rounding values are set to
    zero). The directions are ``v_i = L u_i``.

    Args:
        forward: ``G``, ``m x n``.
        noise_covariance: ``Sigma``, ``m x m`` positive definite.
        prior_covariance: ``Gamma``, ``n x n`` positive definite.
        prior_mean: ``m_0`` (default zeros).

    Returns:
        The :class:`LikelihoodInformedSubspace`.

    Raises:
        ValueError: If a shape disagrees, a matrix is not positive definite
            or the dimension exceeds 200.

    References:
        [EQ-MEAS-FUS-070], [REF-GOLUB-VANLOAN-2013].

    """
    g = tuple(tuple(float(v) for v in row) for row in forward)
    if not g or not g[0] or any(len(row) != len(g[0]) for row in g):
        raise ValueError("forward must be a non-empty rectangular matrix")
    if any(not math.isfinite(v) for row in g for v in row):
        raise ValueError("forward must be finite")
    m, n = len(g), len(g[0])
    if n > _MAX_DIMENSION:
        raise ValueError(f"the dimension must be at most {_MAX_DIMENSION}")
    sigma = _square(noise_covariance, "noise_covariance")
    gamma = _square(prior_covariance, "prior_covariance")
    if len(sigma) != m or len(gamma) != n:
        raise ValueError("noise_covariance and prior_covariance disagree with forward")
    if prior_mean is None:
        m0: Vector = (0.0,) * n
    else:
        m0 = tuple(require_finite_real(v, name="prior_mean") for v in prior_mean)
        if len(m0) != n:
            raise ValueError("prior_mean must have one entry per parameter")
    lower_noise = cholesky(sigma)
    lower = cholesky(gamma)
    gl = matmul(g, lower)
    # Columns of B = Sigma^(-1/2) G L, one forward substitution per column.
    cols = [
        solve_lower(lower_noise, tuple(gl[i][j] for i in range(m))) for j in range(n)
    ]
    precond = tuple(
        tuple(math.fsum(cols[a][k] * cols[b][k] for k in range(m)) for b in range(n))
        for a in range(n)
    )
    values, vectors = symmetric_eigen(symmetrize(precond))
    order = sorted(range(n), key=lambda i: -values[i])
    eigenvalues = tuple(max(values[i], 0.0) for i in order)
    directions = tuple(
        tuple(
            math.fsum(lower[a][k] * vectors[k][i] for k in range(n)) for a in range(n)
        )
        for i in order
    )
    return LikelihoodInformedSubspace(
        eigenvalues, directions, g, sigma, m0, gamma, lower
    )
