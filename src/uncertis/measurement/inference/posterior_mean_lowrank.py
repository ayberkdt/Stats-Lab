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
  v_i'`` ((4.4)) and its Bayes risk is ``n + sum_(i > r) delta_i^2`` ((4.5)).
  The theorem defines ``w_i`` and ``v_i`` separately, so their relative sign
  (and, inside a tie, their pairing) is not fixed by it; only the paired
  choice ``B z_i = delta_i u_i`` of Remark 4 is optimal, and the module builds
  both from the same singular triplet;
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
``A`` in the whitened form ``tr[(I + B'B)((A~ B - I)(A~ B - I)' + A~ A~')]``,
``A~ = L^-1 A S``, ``B = S^-1 G L``, which is a trace of a product of
positive semidefinite matrices equal to
``tr[(H + Gamma^-1) (A C A' - A G Gamma - Gamma G' A' + Gamma)]`` with
``C = G Gamma G' + Sigma`` [EQ-MEAS-FUS-142] and avoids the cancellation of
that second form (the absolute error is about ``eps (1 + delta_1^2)``); the
optimal
map of Theorem 4.1 equals ``sum_(i <= r) (1 + delta_i^2)^-1 w_i w_i' G'
Sigma^-1`` because ``B z_i = delta_i u_i`` gives ``Sigma^-1 G w_i = delta_i
v_i``; and the triplets are taken from the singular value decomposition of
``B`` itself, with no squaring [EQ-MEAS-FUS-143].
The Mahalanobis identity ``E ||mu_post(y) - x||^2_(Gamma_post^-1) = n`` used
in (4.5) and (4.8) is the paper's statement and is checked by the tests
through the general risk.

No rank is decided by a threshold: every computed singular triplet is kept
(``min(m, n)`` of them, the other ``delta_i`` are structural zeros), the closed
risks sum the computed ``delta_i`` of the triplets not used, so a reported risk
is the risk of the map that was built, and the maps of order ``min(m, n)`` or
more are the exact posterior-mean map up to the accuracy of the singular value
decomposition (the singular values of ``B`` are computed to a relative
accuracy of about ``max(m, n)`` machine epsilons of the largest one; a
``delta_i`` below that is rounding and contributes a coefficient of the same
size). The count ``resolved`` uses ``delta_i^2 > 1`` on the computed values.
When two eigenvalues are equal the maps of the paper are unique only in the
sum over the tie (a rank that splits a tie depends on the solver) while the
risks do not change.

Not provided: a nonlinear forward map, a matrix-free operator, a non-Gaussian
prior or noise law, and the low-rank posterior covariance itself (see
:mod:`uncertis.measurement.inference.likelihood_subspace`). The routines are dense and
cubic in the sizes; the number of parameters and the number of readings are
each limited to 200, and the decomposition is the one-sided Jacobi method of
:func:`uncertis.numerics.linalg.singular_value_decomposition` on the smaller side (a
tall ``B`` is reduced by a QR factorization first, a wide one is transposed).
The time of the pure-Python kernel is reported in ADR-0328.

Tests: the closed risks equal the general risk of the constructed matrices at
a relative 1e-9 (measured 1.3e-15), equal seeded Monte Carlo averages within
a few standard errors, no
random or perturbed rank-``r`` map has a lower risk, full rank equals the
exact posterior mean, and the eigenvalues and directions equal those of
:func:`uncertis.measurement.inference.likelihood_subspace.likelihood_informed_subspace_linear`.

References:
    [EQ-MEAS-FUS-140], [EQ-MEAS-FUS-141], [EQ-MEAS-FUS-142],
    [EQ-MEAS-FUS-143], [EQ-MEAS-FUS-070], [REF-SPANTINI-ETAL-2015],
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
    cholesky_solve,
    matmul,
    matvec,
    singular_value_decomposition,
    solve_lower,
    symmetrize,
    transpose,
)
from uncertis.numerics.linalg.dense import Matrix, Vector

__all__ = [
    "LowRankMeanBasis",
    "LowRankMeanRisk",
    "posterior_mean_low_rank",
]

_MAX_DIMENSION = 200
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
            generalized eigenvalues of ``(H, Gamma^-1)`` as computed (the
            singular values of ``B = S^-1 G L``); entries beyond the number
            of triplets, ``min(m, n)``, are structural zeros.
        prior_directions: ``w_i = L z_i`` (``Gamma^-1``-orthonormal), one
            tuple per triplet.
        data_directions: ``v_i = S^-T u_i`` with ``v_i' Sigma v_i = 1``, one
            tuple per triplet, paired with ``w_i`` by ``B z_i = delta_i u_i``.
        forward: ``G``.
        noise_covariance: ``Sigma``.
        prior_mean: ``m_0``.
        prior_covariance: ``Gamma``.
        information_gain: ``G' Sigma^-1`` (``n x m``).
        whitened_forward: ``B = S^-1 G L`` (``m x n``).
        prior_factor: ``L`` with ``Gamma = L L'`` (lower Cholesky factor).
        noise_factor: ``S`` with ``Sigma = S S'`` (lower Cholesky factor).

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
    whitened_forward: Matrix
    prior_factor: Matrix
    noise_factor: Matrix

    @property
    @_equation("EQ-MEAS-FUS-143")
    def dimension(self) -> int:
        """Return the number ``n`` of parameters.

        Returns:
            The length of the parameter vector.

        References:
            [EQ-MEAS-FUS-143]. No mathematical equation is evaluated.

        """
        return len(self.delta)

    @property
    @_equation("EQ-MEAS-FUS-143")
    def triplets(self) -> int:
        """Return the number of computed singular triplets.

        Returns:
            ``min(m, n)``; orders above it add nothing.

        References:
            [EQ-MEAS-FUS-143]. No mathematical equation is evaluated.

        """
        return len(self.prior_directions)

    @property
    @_equation("EQ-MEAS-FUS-141")
    def resolved(self) -> int:
        """Return the number of generalized eigenvalues above one.

        Returns:
            ``#{i : delta_i^2 > 1}``; an approximation of order below this
            number is under-resolved in the sense of the paper.

        References:
            [EQ-MEAS-FUS-141]. No mathematical equation is evaluated.

        """
        return sum(1 for d in self.delta if d * d > 1.0)

    @_equation("EQ-MEAS-FUS-140")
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

    @_equation("EQ-MEAS-FUS-140")
    @_source(
        "REF-SPANTINI-ETAL-2015",
        where="arXiv:1407.3463, Theorem 4.1, Eq. (4.4)",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived arXiv copy. Earlier locator: Theorem 4.1 "
            "and Remark 4."
        ),
    )
    def low_rank_matrix(self, rank: int | None = None) -> Matrix:
        """Return the optimal map of rank at most ``r`` (Theorem 4.1).

        Args:
            rank: The order ``r`` (default ``n``).

        Returns:
            ``sum_(i <= r) delta_i / (1 + delta_i^2) w_i v_i'`` (``n x m``),
            the sum running over the computed triplets only.

        Raises:
            ValueError: If the order is out of range.

        References:
            [EQ-MEAS-FUS-140], (4.4) of [REF-SPANTINI-ETAL-2015].

        """
        r = min(self._check_rank(rank), self.triplets)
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

    @_equation("EQ-MEAS-FUS-141")
    @_source(
        "REF-SPANTINI-ETAL-2015",
        where="arXiv:1407.3463, Theorem 2.3, Eq. (2.9)",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived arXiv copy. Earlier locator: Theorems 2.3 "
            "and 4.2."
        ),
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
        r = min(self._check_rank(rank), self.triplets)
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

    @_equation("EQ-MEAS-FUS-141")
    @_source(
        "REF-SPANTINI-ETAL-2015",
        where="Theorems 2.3 and 4.2",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived arXiv copy.",
    )
    def low_rank_update_matrix(self, rank: int | None = None) -> Matrix:
        """Return the optimal low-rank update map (Theorem 4.2).

        The map ``Gamma_r G' Sigma^-1`` is evaluated without subtracting
        from the prior: ``Gamma G' Sigma^-1 = sum_i delta_i w_i v_i'`` over
        all triplets, so ``Gamma_r G' Sigma^-1 = sum_(i <= r) delta_i / (1 +
        delta_i^2) w_i v_i' + sum_(i > r) delta_i w_i v_i'``. Forming
        ``Gamma_r`` first would lose a relative ``eps delta_1^2`` in the
        leading directions.

        Args:
            rank: The order ``r`` (default ``n``).

        Returns:
            ``Gamma_r G' Sigma^-1`` (``n x m``).

        Raises:
            ValueError: If the order is out of range.

        References:
            [EQ-MEAS-FUS-141], (4.7) of [REF-SPANTINI-ETAL-2015]. The triplet
            form is derived here from ``B z_i = delta_i u_i``.

        """
        r = min(self._check_rank(rank), self.triplets)
        n, m = self.dimension, len(self.forward)
        weights = [
            self.delta[i] / (1.0 + self.delta[i] ** 2) if i < r else self.delta[i]
            for i in range(self.triplets)
        ]
        return tuple(
            tuple(
                math.fsum(
                    weights[i]
                    * self.prior_directions[i][a]
                    * self.data_directions[i][b]
                    for i in range(self.triplets)
                )
                for b in range(m)
            )
            for a in range(n)
        )

    @_equation("EQ-MEAS-FUS-142")
    @_source(
        "REF-SPANTINI-ETAL-2015",
        where="arXiv:1407.3463, Eq. (2.2)",
        review="equation_read",
        relation="background",
        note="Locator read in the archived arXiv copy.",
    )
    def exact_matrix(self) -> Matrix:
        """Return the map of the exact posterior mean.

        The data-space form ``Gamma G' (G Gamma G' + Sigma)^-1`` is used, which
        needs none of the eigenpairs.

        Returns:
            ``Gamma_post G' Sigma^-1`` (``n x m``).

        References:
            [EQ-MEAS-FUS-142], (2.2) of
            [REF-SPANTINI-ETAL-2015, arXiv:1407.3463, Eq. (2.2)]. The Gaussian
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

    @_equation("EQ-MEAS-FUS-140")
    @_equation("EQ-MEAS-FUS-141")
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

    @_equation("EQ-MEAS-FUS-140")
    @_equation("EQ-MEAS-FUS-141")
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

    @_equation("EQ-MEAS-FUS-140")
    @_equation("EQ-MEAS-FUS-141")
    @_source(
        "REF-SPANTINI-ETAL-2015",
        where="arXiv:1407.3463, Section 4",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived arXiv copy.",
    )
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
            [REF-SPANTINI-ETAL-2015, arXiv:1407.3463, Section 4].

        """
        if kind not in _KINDS:
            raise ValueError("kind must be 'low_rank' or 'low_rank_update'")
        r = self._check_rank(rank)
        power = 2 if kind == "low_rank" else 6
        tail = math.fsum(d**power for d in self.delta[r:])
        return float(self.dimension) + tail

    @_equation("EQ-MEAS-FUS-142")
    def risk_of_matrix(self, matrix: Sequence[Sequence[float]]) -> float:
        """Return the Bayes risk of an arbitrary linear map of the data.

        Args:
            matrix: ``A`` (``n x m``) applied to ``y - G m_0``.

        Returns:
            ``E ||A (y - G m_0) - (x - m_0)||^2`` in the norm of
            ``Gamma_post^-1 = H + Gamma^-1``, from the whitened sum of
            squares ``tr[(I + B'B)((A~ B - I)(A~ B - I)' + A~ A~')]`` with
            ``A~ = L^-1 A S``. This is a trace of a product of two positive
            semidefinite matrices, evaluated entrywise, so its absolute error
            is about ``eps (1 + delta_1^2)`` and the value can fall below ``n``
            (or below the closed risk of an optimal map) by that amount.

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
        b_mat = self.whitened_forward
        n_cols = [
            solve_lower(self.prior_factor, tuple(a[i][j] for i in range(n)))
            for j in range(m)
        ]
        left = tuple(tuple(n_cols[j][i] for j in range(m)) for i in range(n))
        a_w = matmul(left, self.noise_factor)
        prod = matmul(a_w, b_mat)
        t = tuple(
            tuple(prod[i][j] - (1.0 if i == j else 0.0) for j in range(n))
            for i in range(n)
        )
        tt = matmul(t, transpose(t))
        aa = matmul(a_w, transpose(a_w))
        bt = transpose(b_mat)
        btb = matmul(bt, b_mat)
        return math.fsum(
            ((1.0 if i == j else 0.0) + btb[i][j]) * (tt[i][j] + aa[i][j])
            for i in range(n)
            for j in range(n)
        )

    @_equation("EQ-MEAS-FUS-140")
    @_equation("EQ-MEAS-FUS-141")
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


@_equation("EQ-MEAS-FUS-142")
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


@_equation("EQ-MEAS-FUS-143")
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


@_equation("EQ-MEAS-FUS-143")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 2.4, Theorem 2.4.8",
    review="locator_checked",
    relation="background",
    note=(
        "Supports SVD-based low-rank approximation. Optimality of the posterior "
        "mean under a probabilistic loss requires its separate source."
    ),
)
@_source(
    "REF-SPANTINI-ETAL-2015",
    where="Remark 4",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_scientific_method(
    "uncertis.posterior_mean_low_rank",
    operation="inverse.linear.low_rank_posterior_mean",
)
def posterior_mean_low_rank(
    forward: Sequence[Sequence[float]],
    noise_covariance: Sequence[Sequence[float]],
    prior_covariance: Sequence[Sequence[float]],
    prior_mean: Sequence[float] | None = None,
) -> LowRankMeanBasis:
    """Return the triplets of the optimal low-rank posterior means.

    With ``Sigma = S S'`` and ``Gamma = L L'`` (Cholesky factors) the matrix
    ``B = S^-1 G L`` has the singular triplets ``(delta_i, u_i, z_i)``
    (``B z_i = delta_i u_i``), computed by the one-sided Jacobi method on the
    smaller side. The module sets ``v_i = S^-T u_i`` and ``w_i = L z_i``
    (which equals ``Gamma G' v_i / delta_i`` for ``delta_i > 0``) and keeps
    every triplet: no rank is decided by a threshold.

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
    b_mat = tuple(tuple(cols[j][a] for j in range(n)) for a in range(m))
    svd = singular_value_decomposition(b_mat)
    deltas = list(svd.singular_values)
    w_list: list[Vector] = []
    v_list: list[Vector] = []
    for i in range(len(deltas)):
        z = tuple(svd.v[k][i] for k in range(n))
        u = tuple(svd.u[k][i] for k in range(m))
        w_list.append(matvec(lower, z))
        v_list.append(_solve_upper_transpose(lower_noise, u))
    deltas.extend([0.0] * (n - len(deltas)))
    info = _information_gain(g, lower_noise)
    return LowRankMeanBasis(
        tuple(deltas),
        tuple(w_list),
        tuple(v_list),
        g,
        sigma,
        m0,
        gamma,
        info,
        b_mat,
        lower,
        lower_noise,
    )


@_equation("EQ-MEAS-FUS-143")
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
