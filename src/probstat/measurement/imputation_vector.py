"""Rubin's rules for a vector-valued estimand.

For ``m`` completed-data analyses of a ``p``-vector estimand with estimates
``Q_l`` and covariance matrices ``U_l``, the pooled estimate is the mean
``Q_bar``, the within-imputation covariance is ``W = U_bar``, the
between-imputation covariance is ``B = (m - 1)^-1 sum (Q_l - Q_bar)(Q_l -
Q_bar)^T`` and the total covariance is ``T = W + (1 + 1/m) B``
[EQ-MEAS-QC-017]. Component ``j`` has the scalar fraction of missing
information ``(1 + 1/m) B_jj / T_jj``, and any linear contrast ``c^T Q`` pools
exactly like the scalar rules of :func:`probstat.measurement.rubin_pool`
applied to ``c^T Q_l`` and ``c^T U_l c``.

Not implemented: the multivariate reference distribution and degrees of
freedom of Li, Raghunathan and Rubin for a joint Wald test of the whole
vector. The measurement roadmap does not give that statistic, and the paper
was not read here, so only the pooled covariance, the average relative
increase in variance and the componentwise missing information are returned.

Experimental (unreleased; ADR-0170).

References:
    [REF-RUBIN-1987]. Equation [EQ-MEAS-QC-017].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from probstat.foundations import require_finite_real
from probstat.linalg import inverse_spd

__all__ = ["VectorPooledEstimate", "rubin_pool_vector"]

_SYMMETRY_TOLERANCE = 1e-10


@dataclass(frozen=True)
class VectorPooledEstimate:
    """Result of Rubin's rules for a vector estimand.

    Attributes:
        m: Number of imputations.
        dimension: Length ``p`` of the estimand.
        estimate: Pooled estimate ``Q_bar``.
        within: Mean within-imputation covariance ``W = U_bar``.
        between: Between-imputation covariance ``B`` (divisor ``m - 1``).
        total: Total covariance ``T = W + (1 + 1/m) B``.
        missing_information: Per component ``(1 + 1/m) B_jj / T_jj``.
        average_relative_increase: ``(1 + 1/m) trace(B W^-1) / p``, or
            ``None`` when ``W`` is not positive definite.

    References:
        [EQ-MEAS-QC-017]. No mathematical equation is evaluated.

    """

    m: int
    dimension: int
    estimate: tuple[float, ...]
    within: tuple[tuple[float, ...], ...]
    between: tuple[tuple[float, ...], ...]
    total: tuple[tuple[float, ...], ...]
    missing_information: tuple[float, ...]
    average_relative_increase: float | None

    def contrast(self, weights: Sequence[float]) -> tuple[float, float]:
        """Return the pooled estimate and total variance of ``c^T Q``.

        Args:
            weights: The contrast vector ``c`` of length ``p``.

        Returns:
            ``(c^T Q_bar, c^T T c)``.

        Raises:
            ValueError: If the length differs from ``p``.

        References:
            [EQ-MEAS-QC-017]. Evaluates ``c^T Q_bar`` and ``c^T T c``.

        """
        if len(weights) != self.dimension:
            raise ValueError("contrast length must equal the dimension")
        c = [require_finite_real(w, name="weight") for w in weights]
        point = math.fsum(ci * qi for ci, qi in zip(c, self.estimate, strict=True))
        var = math.fsum(
            c[i] * self.total[i][j] * c[j]
            for i in range(self.dimension)
            for j in range(self.dimension)
        )
        return point, var


def _symmetric_matrix(
    rows: Sequence[Sequence[float]], p: int, name: str
) -> list[list[float]]:
    """Validate a symmetric ``p x p`` covariance with nonnegative diagonal.

    Args:
        rows: Candidate matrix.
        p: Expected dimension.
        name: Label for messages.

    Returns:
        The matrix as float rows.

    Raises:
        ValueError: If the shape, symmetry or diagonal is wrong.

    References:
        [EQ-MEAS-QC-017]. No mathematical equation is evaluated.

    """
    if len(rows) != p or any(len(r) != p for r in rows):
        raise ValueError(f"{name} must be {p} x {p}")
    matrix = [[require_finite_real(x, name=name) for x in r] for r in rows]
    scale = max((abs(x) for r in matrix for x in r), default=0.0)
    for i in range(p):
        if matrix[i][i] < 0.0:
            raise ValueError(f"{name} must have a nonnegative diagonal")
        for j in range(i):
            if abs(matrix[i][j] - matrix[j][i]) > _SYMMETRY_TOLERANCE * max(scale, 1.0):
                raise ValueError(f"{name} must be symmetric")
    return matrix


def rubin_pool_vector(
    estimates: Sequence[Sequence[float]],
    covariances: Sequence[Sequence[Sequence[float]]],
) -> VectorPooledEstimate:
    """Combine ``m`` vector estimates and covariances with Rubin's rules.

    Args:
        estimates: ``m >= 2`` vectors ``Q_l`` of one common length ``p``.
        covariances: Their ``p x p`` sampling covariance matrices ``U_l``.

    Returns:
        The pooled estimate, ``W``, ``B``, ``T``, the componentwise missing
        information and the average relative increase in variance.

    Raises:
        ValueError: If fewer than two imputations are given, lengths or
            shapes differ, a value is not finite, a covariance is not
            symmetric with nonnegative diagonal, or some component of ``T``
            has zero variance.

    References:
        [EQ-MEAS-QC-017].

    """
    if len(estimates) != len(covariances):
        raise ValueError("estimates and covariances must have the same length")
    m = len(estimates)
    if m < 2:
        raise ValueError("at least two imputations are needed")
    p = len(estimates[0])
    if p < 1 or any(len(q) != p for q in estimates):
        raise ValueError("every estimate must have the same positive length")
    q = [[require_finite_real(x, name="estimate") for x in row] for row in estimates]
    u = [_symmetric_matrix(c, p, "covariance") for c in covariances]
    q_bar = [math.fsum(q[ell][j] for ell in range(m)) / m for j in range(p)]
    w = [
        [math.fsum(u[ell][i][j] for ell in range(m)) / m for j in range(p)]
        for i in range(p)
    ]
    b = [
        [
            math.fsum(
                (q[ell][i] - q_bar[i]) * (q[ell][j] - q_bar[j]) for ell in range(m)
            )
            / (m - 1)
            for j in range(p)
        ]
        for i in range(p)
    ]
    inflate = 1.0 + 1.0 / m
    total = [[w[i][j] + inflate * b[i][j] for j in range(p)] for i in range(p)]
    if any(total[j][j] <= 0.0 for j in range(p)):
        raise ValueError("a component has zero total variance")
    gamma = tuple(inflate * b[j][j] / total[j][j] for j in range(p))
    ariv: float | None
    try:
        w_inv = inverse_spd(tuple(tuple(r) for r in w))
    except ValueError:
        ariv = None
    else:
        trace = math.fsum(b[i][j] * w_inv[j][i] for i in range(p) for j in range(p))
        ariv = inflate * trace / p
    return VectorPooledEstimate(
        m,
        p,
        tuple(q_bar),
        tuple(tuple(r) for r in w),
        tuple(tuple(r) for r in b),
        tuple(tuple(r) for r in total),
        gamma,
        ariv,
    )
