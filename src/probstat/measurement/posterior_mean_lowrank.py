"""Optimal low-rank approximations of the posterior mean of a linear problem.

For ``x ~ N(m_0, Gamma)`` read through ``y = G x + e`` with ``e ~ N(0, Sigma)``
the posterior mean is ``m_0 + Gamma_post G' Sigma^-1 (y - G m_0)``. Spantini
et al. approximate it by a matrix applied to the centred data and measure an
approximation ``A`` by its Bayes risk in the posterior-precision norm,
``R(A) = E ||A (y - G m_0) - (x - m_0)||^2`` with weight
``Gamma_post^-1 = H + Gamma^-1``, ``H = G' Sigma^-1 G`` [EQ-MEAS-FUS-142].

Read in the paper (arXiv:1407.3463, Section 4 and Theorem 2.3):

* the generalized eigenpairs ``(delta_i^2, w_i)`` of the pencil
  ``(H, Gamma^-1)``, ordered by decreasing ``delta_i^2`` (Theorem 2.3, (2.8));
* the low-rank covariance ``Gamma_r = Gamma - sum_(i <= r) delta_i^2 / (1 +
  delta_i^2) w_i w_i'`` (Theorem 2.3, (2.9));
* Theorem 4.1: with ``v_i`` the generalized eigenvectors of the pencil
  ``(G Gamma G', Sigma)`` normalized by ``v_i' Sigma v_i = 1``, the best map of
  rank at most ``r`` is ``A_r = sum_(i <= r) delta_i / (1 + delta_i^2) w_i
  v_i'`` ((4.4)) and its Bayes risk is ``n + sum_(i > r) delta_i^2`` ((4.5));
* Theorem 4.2: among the maps ``(Gamma - B) G' Sigma^-1`` with ``rank B <= r``
  the best is ``Gamma_r G' Sigma^-1`` ((4.7)) with Bayes risk
  ``n + sum_(i > r) delta_i^6`` ((4.8)), and the difference of the two risks is
  ``sum_(i > r) delta_i^2 (1 + delta_i^2)(1 - delta_i^2)`` (printed after
  Theorem 4.2);
* Remark 4: the triplets come from the singular value decomposition of
  ``S_obs^-1 G S_pr`` with ``w_i = S_pr (right vector)`` and ``v_i =
  S_obs^-T (left vector)``.

The class of Theorem 4.2 is called ``low_rank_update`` here and the class of
Theorem 4.1 ``low_rank``, as in the paper. Both optimality statements are
the paper's; the tests check them numerically rather than prove them.

Derived here (not in the paper in this form): the Bayes risk of any matrix
``A`` is ``tr[(H + Gamma^-1) (A C A' - A G Gamma - Gamma G' A' + Gamma)]`` with
``C = G Gamma G' + Sigma`` [EQ-MEAS-FUS-142], which is evaluated in the
module for an arbitrary matrix; the optimal map of Theorem 4.1 equals
``sum_(i <= r) (1 + delta_i^2)^-1 w_i w_i' G' Sigma^-1`` because
``v_i = Sigma^-1 G w_i / delta_i``; and the triplets are obtained from the
``m x m`` eigenproblem of ``S_obs^-1 G Gamma G' S_obs^-T`` [EQ-MEAS-FUS-143].
The Mahalanobis identity ``E ||mu_post(y) - x||^2_(Gamma_post^-1) = n`` used
in (4.5) and (4.8) is the paper's statement and is checked by the tests
through the general risk.

One threshold decides every rank question: a generalized eigenvalue
``delta_i^2`` that does not exceed ``1e-12 * delta_1^2`` is set to zero and the
direction is dropped; the risks, the maps and the counts all use that value.
Ranks above the number of kept directions add nothing, and the full-rank map
of either class is the exact posterior-mean map. When two kept eigenvalues are
equal the maps of the paper are unique only in the sum over the tie (a rank
that splits a tie depends on the eigensolver) while the risks do not change.

Not provided: a nonlinear forward map, a matrix-free operator, a non-Gaussian
prior or noise law, and the low-rank posterior covariance itself (see
:mod:`probstat.measurement.likelihood_subspace`). The routines are dense and
cubic in the sizes; the number of parameters and the number of readings are
each limited to 200, and the eigensolver is the cyclic Jacobi method of
:func:`probstat.linalg.symmetric_eigen`.

Tests: the closed risks equal the general risk of the constructed matrices at
1e-10, equal seeded Monte Carlo averages within a few standard errors, no
random or perturbed rank-``r`` map has a lower risk, full rank equals the
exact posterior mean, and the eigenvalues and directions equal those of
:func:`probstat.measurement.likelihood_subspace.likelihood_informed_subspace_linear`.

References:
    [EQ-MEAS-FUS-140], [EQ-MEAS-FUS-141], [EQ-MEAS-FUS-142],
    [EQ-MEAS-FUS-143], [EQ-MEAS-FUS-070], [REF-SPANTINI-ETAL-2015],
    [REF-GOLUB-VANLOAN-2013].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from probstat.foundations import require_finite_real
from probstat.linalg import (
    cholesky,
    cholesky_solve,
    inverse_spd,
    matmul,
    matvec,
    solve_lower,
    symmetric_eigen,
    symmetrize,
    transpose,
)
from probstat.linalg.dense import Matrix, Vector

__all__ = [
    "LowRankMeanBasis",
    "LowRankMeanRisk",
    "posterior_mean_low_rank",
]

_MAX_DIMENSION = 200
_NULL_TOLERANCE = 1e-12
_KINDS = ("low_rank", "low_rank_update")


@dataclass(frozen=True)
class LowRankMeanRisk:
    """One row of the table of Bayes risks against the order.

    Attributes:
        rank: The order ``r``.
        low_rank: Bayes risk of the optimal rank-``r`` map (Theorem 4.1).
        low_rank_update: Bayes risk of the optimal rank-``r`` update
            (Theorem 4.2).
        under_resolved: ``True`` when more than ``r`` generalized eigenvalues
            exceed one, so that the paper advises the low-rank map.

    References:
        [EQ-MEAS-FUS-140], [EQ-MEAS-FUS-141].

    """

    rank: int
    low_rank: float
    low_rank_update: float
    under_resolved: bool


@dataclass(frozen=True)
class LowRankMeanBasis:
    """Triplets that define the two optimal low-rank posterior means.

    Attributes:
        delta: ``delta_1 >= ... >= delta_n >= 0``, the square roots of the
            generalized eigenvalues of ``(H, Gamma^-1)``; entries beyond the
            number of kept directions are zero.
        prior_directions: ``w_i`` (``Gamma^-1``-orthonormal), one tuple per
            kept direction.
        data_directions: ``v_i`` with ``v_i' Sigma v_i = 1``, one tuple per
            kept direction.
        forward: ``G``.
        noise_covariance: ``Sigma``.
        prior_mean: ``m_0``.
        prior_covariance: ``Gamma``.
        information_gain: ``G' Sigma^-1`` (``n x m``).

    References:
        [EQ-MEAS-FUS-143].

    """

    delta: Vector
    prior_directions: tuple[Vector, ...]
    data_directions: tuple[Vector, ...]
    forward: Matrix
    noise_covariance: Matrix
    prior_mean: Vector
    prior_covariance: Matrix
    information_gain: Matrix

    @property
    def dimension(self) -> int:
        """Return the number ``n`` of parameters.

        Returns:
            The length of the parameter vector.

        References:
            [EQ-MEAS-FUS-143]. No mathematical equation is evaluated.

        """
        return len(self.delta)

    @property
    def kept(self) -> int:
        """Return the number of directions with a positive ``delta``.

        Returns:
            The numerical rank of the prior-whitened forward map.

        References:
            [EQ-MEAS-FUS-143]. No mathematical equation is evaluated.

        """
        return len(self.prior_directions)

    @property
    def resolved(self) -> int:
        """Return the number of generalized eigenvalues above one.

        Returns:
            ``#{i : delta_i^2 > 1}``; an approximation of order below this
            number is under-resolved in the sense of the paper.

        References:
            [EQ-MEAS-FUS-141]. No mathematical equation is evaluated.

        """
        return sum(1 for d in self.delta if d * d > 1.0)

    def _check_rank(self, rank: int | None) -> int:
        """Return a validated order, ``n`` when ``rank`` is ``None``.

        Args:
            rank: Requested order or ``None``.

        Returns:
            An integer in ``0 .. n``.

        Raises:
            ValueError: If the order is outside ``0 .. n``.

        References:
            [EQ-MEAS-FUS-140]. No mathematical equation is evaluated.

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

    def low_rank_matrix(self, rank: int | None = None) -> Matrix:
        """Return the optimal map of rank at most ``r`` (Theorem 4.1).

        Args:
            rank: The order ``r`` (default ``n``).

        Returns:
            ``sum_(i <= r) delta_i / (1 + delta_i^2) w_i v_i'`` (``n x m``),
            the sum running over the kept directions only.

        Raises:
            ValueError: If the order is out of range.

        References:
            [EQ-MEAS-FUS-140], (4.4) of [REF-SPANTINI-ETAL-2015].

        """
        r = min(self._check_rank(rank), self.kept)
        n, m = self.dimension, len(self.forward)
        weights = [self.delta[i] / (1.0 + self.delta[i] ** 2) for i in range(r)]
        return tuple(
            tuple(
                math.fsum(
                    weights[i]
                    * self.prior_directions[i][a]
                    * self.data_directions[i][b]
                    for i in range(r)
                )
                for b in range(m)
            )
            for a in range(n)
        )

    def update_covariance(self, rank: int | None = None) -> Matrix:
        """Return the covariance ``Gamma_r`` of Theorem 2.3.

        Args:
            rank: The order ``r`` (default ``n``).

        Returns:
            ``Gamma - sum_(i <= r) delta_i^2 / (1 + delta_i^2) w_i w_i'``.

        Raises:
            ValueError: If the order is out of range.

        References:
            [EQ-MEAS-FUS-141], (2.9) of [REF-SPANTINI-ETAL-2015].

        """
        r = min(self._check_rank(rank), self.kept)
        n = self.dimension
        weights = [self.delta[i] ** 2 / (1.0 + self.delta[i] ** 2) for i in range(r)]
        return tuple(
            tuple(
                self.prior_covariance[a][b]
                - math.fsum(
                    weights[i]
                    * self.prior_directions[i][a]
                    * self.prior_directions[i][b]
                    for i in range(r)
                )
                for b in range(n)
            )
            for a in range(n)
        )

    def low_rank_update_matrix(self, rank: int | None = None) -> Matrix:
        """Return the optimal low-rank update map (Theorem 4.2).

        Args:
            rank: The order ``r`` (default ``n``).

        Returns:
            ``Gamma_r G' Sigma^-1`` (``n x m``).

        Raises:
            ValueError: If the order is out of range.

        References:
            [EQ-MEAS-FUS-141], (4.7) of [REF-SPANTINI-ETAL-2015].

        """
        return matmul(self.update_covariance(rank), self.information_gain)

    def exact_matrix(self) -> Matrix:
        """Return the map of the exact posterior mean.

        The data-space form ``Gamma G' (G Gamma G' + Sigma)^-1`` is used, which
        needs none of the eigenpairs.

        Returns:
            ``Gamma_post G' Sigma^-1`` (``n x m``).

        References:
            [EQ-MEAS-FUS-142], (2.2) of [REF-SPANTINI-ETAL-2015]. The Gaussian
            conditioning identity is classical.

        """
        g, gamma = self.forward, self.prior_covariance
        cross = matmul(g, gamma)
        k = _data_covariance(g, gamma, self.noise_covariance)
        lower = cholesky(k)
        solved = tuple(
            cholesky_solve(lower, tuple(cross[i][j] for i in range(len(g))))
            for j in range(self.dimension)
        )
        # Row j of ``solved`` is column j of K^-1 (G Gamma), so the rows are
        # the rows of Gamma G' K^-1.
        return solved

    def matrix(self, kind: str, rank: int | None = None) -> Matrix:
        """Return the map of one kind of approximation.

        Args:
            kind: ``"low_rank"``, ``"low_rank_update"`` or ``"exact"``.
            rank: The order ``r`` (ignored for ``"exact"``).

        Returns:
            The ``n x m`` matrix.

        Raises:
            ValueError: If ``kind`` is not one of the three names.

        References:
            [EQ-MEAS-FUS-140], [EQ-MEAS-FUS-141].

        """
        if kind == "low_rank":
            return self.low_rank_matrix(rank)
        if kind == "low_rank_update":
            return self.low_rank_update_matrix(rank)
        if kind == "exact":
            return self.exact_matrix()
        raise ValueError("kind must be 'low_rank', 'low_rank_update' or 'exact'")

    def posterior_mean(
        self, data: Sequence[float], kind: str = "low_rank", rank: int | None = None
    ) -> Vector:
        """Return an approximate posterior mean of the data.

        Args:
            data: The readings ``y`` (length ``m``).
            kind: ``"low_rank"``, ``"low_rank_update"`` or ``"exact"``.
            rank: The order ``r`` (default ``n``).

        Returns:
            ``m_0 + A (y - G m_0)`` with the map ``A`` of ``kind``.

        Raises:
            ValueError: If the length of ``data`` is wrong, a reading is not
                finite, the order is out of range or ``kind`` is unknown.

        References:
            [EQ-MEAS-FUS-140], [EQ-MEAS-FUS-141].

        """
        y = tuple(require_finite_real(v, name="data") for v in data)
        if len(y) != len(self.forward):
            raise ValueError("data must have one entry per reading")
        centred = tuple(
            a - b for a, b in zip(y, matvec(self.forward, self.prior_mean), strict=True)
        )
        shift = matvec(self.matrix(kind, rank), centred)
        return tuple(m + s for m, s in zip(self.prior_mean, shift, strict=True))

    def bayes_risk(self, kind: str, rank: int | None = None) -> float:
        """Return the closed-form minimum Bayes risk of an order.

        Args:
            kind: ``"low_rank"`` or ``"low_rank_update"``.
            rank: The order ``r`` (default ``n``).

        Returns:
            ``n + sum_(i > r) delta_i^2`` for ``"low_rank"`` and
            ``n + sum_(i > r) delta_i^6`` for ``"low_rank_update"``.

        Raises:
            ValueError: If the order is out of range or ``kind`` is unknown.

        References:
            [EQ-MEAS-FUS-140], [EQ-MEAS-FUS-141], (4.5) and (4.8) of
            [REF-SPANTINI-ETAL-2015].

        """
        if kind not in _KINDS:
            raise ValueError("kind must be 'low_rank' or 'low_rank_update'")
        r = self._check_rank(rank)
        power = 2 if kind == "low_rank" else 6
        tail = math.fsum(d**power for d in self.delta[r:])
        return float(self.dimension) + tail

    def risk_of_matrix(self, matrix: Sequence[Sequence[float]]) -> float:
        """Return the Bayes risk of an arbitrary linear map of the data.

        Args:
            matrix: ``A`` (``n x m``) applied to ``y - G m_0``.

        Returns:
            ``E ||A (y - G m_0) - (x - m_0)||^2`` in the norm of
            ``Gamma_post^-1 = H + Gamma^-1``.

        Raises:
            ValueError: If the matrix has the wrong shape or is not finite.

        References:
            [EQ-MEAS-FUS-142]. Derived here.

        """
        a = tuple(tuple(float(v) for v in row) for row in matrix)
        n, m = self.dimension, len(self.forward)
        if len(a) != n or any(len(row) != m for row in a):
            raise ValueError(
                "matrix must have one row per parameter and one column per reading"
            )
        if any(not math.isfinite(v) for row in a for v in row):
            raise ValueError("matrix must be finite")
        g, gamma = self.forward, self.prior_covariance
        precision = _precision(self)
        ac = matmul(a, _data_covariance(g, gamma, self.noise_covariance))
        acA = matmul(ac, transpose(a))
        cross = matmul(a, matmul(g, gamma))
        return math.fsum(
            precision[i][j] * (acA[i][j] - cross[i][j] - cross[j][i] + gamma[i][j])
            for i in range(n)
            for j in range(n)
        )

    def risk_table(
        self, ranks: Sequence[int] | None = None
    ) -> tuple[LowRankMeanRisk, ...]:
        """Return the closed risks of both approximations for several orders.

        Args:
            ranks: Orders to tabulate (default ``0 .. n``).

        Returns:
            One :class:`LowRankMeanRisk` per order.

        Raises:
            ValueError: If an order is out of range.

        References:
            [EQ-MEAS-FUS-140], [EQ-MEAS-FUS-141].

        """
        orders = range(self.dimension + 1) if ranks is None else tuple(ranks)
        return tuple(
            LowRankMeanRisk(
                self._check_rank(r),
                self.bayes_risk("low_rank", r),
                self.bayes_risk("low_rank_update", r),
                self.resolved > r,
            )
            for r in orders
        )


def _data_covariance(g: Matrix, gamma: Matrix, sigma: Matrix) -> Matrix:
    """Return ``C = G Gamma G' + Sigma``, the covariance of the data.

    Args:
        g: ``G`` (``m x n``).
        gamma: ``Gamma`` (``n x n``).
        sigma: ``Sigma`` (``m x m``).

    Returns:
        The symmetric ``m x m`` matrix.

    References:
        [EQ-MEAS-FUS-142]. The marginal covariance of the data is classical.

    """
    gg = matmul(matmul(g, gamma), transpose(g))
    m = len(g)
    return symmetrize(
        tuple(tuple(gg[i][j] + sigma[i][j] for j in range(m)) for i in range(m))
    )


def _precision(basis: LowRankMeanBasis) -> Matrix:
    """Return the posterior precision ``H + Gamma^-1``.

    Args:
        basis: The triplets with the problem matrices.

    Returns:
        The symmetric ``n x n`` matrix.

    References:
        [EQ-MEAS-FUS-142], (2.2) of [REF-SPANTINI-ETAL-2015].

    """
    n = basis.dimension
    h = matmul(basis.information_gain, basis.forward)
    inv = inverse_spd(basis.prior_covariance)
    return symmetrize(
        tuple(tuple(h[i][j] + inv[i][j] for j in range(n)) for i in range(n))
    )


def _solve_upper_transpose(lower: Matrix, rhs: Vector) -> Vector:
    """Solve ``L' w = rhs`` for a lower triangular ``L``.

    Args:
        lower: Lower triangular matrix with a positive diagonal.
        rhs: Right-hand side.

    Returns:
        The vector ``w``.

    References:
        [REF-GOLUB-VANLOAN-2013]. Back substitution is evaluated.

    """
    n = len(rhs)
    w = [0.0] * n
    for i in range(n - 1, -1, -1):
        total = rhs[i] - math.fsum(lower[k][i] * w[k] for k in range(i + 1, n))
        w[i] = total / lower[i][i]
    return tuple(w)


def _square(matrix: Sequence[Sequence[float]], name: str) -> Matrix:
    """Return a finite symmetric square matrix as nested tuples.

    Args:
        matrix: Rows of numbers.
        name: Argument name for messages.

    Returns:
        The symmetrized matrix.

    Raises:
        ValueError: If it is empty, ragged, not square, not finite or not
            symmetric.

    References:
        [EQ-MEAS-FUS-143]. No mathematical equation is evaluated.

    """
    rows = tuple(tuple(float(v) for v in row) for row in matrix)
    if not rows or any(len(row) != len(rows) for row in rows):
        raise ValueError(f"{name} must be a non-empty square matrix")
    if any(not math.isfinite(v) for row in rows for v in row):
        raise ValueError(f"{name} must be finite")
    return symmetrize(rows, name=name)


def posterior_mean_low_rank(
    forward: Sequence[Sequence[float]],
    noise_covariance: Sequence[Sequence[float]],
    prior_covariance: Sequence[Sequence[float]],
    prior_mean: Sequence[float] | None = None,
) -> LowRankMeanBasis:
    """Return the triplets of the optimal low-rank posterior means.

    With ``Sigma = S S'`` and ``Gamma = L L'`` (Cholesky factors) the matrix
    ``B = S^-1 G L`` has the singular triplets ``(delta_i, u_i, z_i)``
    (``B z_i = delta_i u_i``). The module diagonalizes ``B B'`` (``m x m``)
    with the Jacobi eigensolver, keeps the eigenvalues above ``1e-12`` times
    the largest, and sets ``v_i = S^-T u_i`` and ``w_i = Gamma G' v_i /
    delta_i`` (which equals ``L z_i``).

    Args:
        forward: ``G`` (``m x n``).
        noise_covariance: ``Sigma`` (``m x m``), positive definite.
        prior_covariance: ``Gamma`` (``n x n``), positive definite.
        prior_mean: ``m_0`` (default zeros).

    Returns:
        The :class:`LowRankMeanBasis`.

    Raises:
        ValueError: If a shape disagrees, a matrix is not finite, symmetric
            or positive definite, or ``m`` or ``n`` exceeds 200.

    References:
        [EQ-MEAS-FUS-143], Remark 4 of [REF-SPANTINI-ETAL-2015],
        [REF-GOLUB-VANLOAN-2013].

    """
    g = tuple(tuple(float(v) for v in row) for row in forward)
    if not g or not g[0] or any(len(row) != len(g[0]) for row in g):
        raise ValueError("forward must be a non-empty rectangular matrix")
    if any(not math.isfinite(v) for row in g for v in row):
        raise ValueError("forward must be finite")
    m, n = len(g), len(g[0])
    if n > _MAX_DIMENSION or m > _MAX_DIMENSION:
        raise ValueError(
            f"the numbers of parameters and readings must be at most {_MAX_DIMENSION}"
        )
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
    cols = [
        solve_lower(lower_noise, tuple(gl[i][j] for i in range(m))) for j in range(n)
    ]
    bbt = symmetrize(
        tuple(
            tuple(
                math.fsum(cols[k][a] * cols[k][b] for k in range(n)) for b in range(m)
            )
            for a in range(m)
        )
    )
    values, vectors = symmetric_eigen(bbt)
    order = sorted(range(m), key=lambda i: -values[i])
    top = values[order[0]]
    kept = [i for i in order if values[i] > _NULL_TOLERANCE * top and values[i] > 0.0]
    kept = kept[:n]
    gt = transpose(g)
    deltas: list[float] = []
    w_list: list[Vector] = []
    v_list: list[Vector] = []
    for i in kept:
        delta = math.sqrt(values[i])
        u = tuple(vectors[k][i] for k in range(m))
        v = _solve_upper_transpose(lower_noise, u)
        w = tuple(x / delta for x in matvec(gamma, matvec(gt, v)))
        deltas.append(delta)
        w_list.append(w)
        v_list.append(v)
    deltas.extend([0.0] * (n - len(deltas)))
    info = _information_gain(g, lower_noise)
    return LowRankMeanBasis(
        tuple(deltas), tuple(w_list), tuple(v_list), g, sigma, m0, gamma, info
    )


def _information_gain(g: Matrix, lower_noise: Matrix) -> Matrix:
    """Return ``G' Sigma^-1`` from the Cholesky factor of ``Sigma``.

    Args:
        g: ``G`` (``m x n``).
        lower_noise: Lower Cholesky factor of ``Sigma``.

    Returns:
        The ``n x m`` matrix.

    References:
        [EQ-MEAS-FUS-143]. ``Sigma^-1 G`` is solved column by column and
        transposed.

    """
    m, n = len(g), len(g[0])
    columns = [
        cholesky_solve(lower_noise, tuple(g[i][j] for i in range(m))) for j in range(n)
    ]
    return tuple(tuple(columns[a][b] for b in range(m)) for a in range(n))
