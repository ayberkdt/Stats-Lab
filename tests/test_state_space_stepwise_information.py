"""Tests for step-dependent models and known controls in the Kalman score.

Package e30 of the engineering roadmap (ADR-0370): the matrices ``F_k``,
``Q_k``, ``H_k``, ``R_k`` and ``B_k`` of
:class:`~uncertis.inverse.filtering.StateSpaceObservationModel` may depend on the step
(:class:`~uncertis.inverse.filtering.PerStep`) and known controls ``u_k`` may enter
the likelihood, the score and the information. The oracles are named here:

- ``dense_exact``: the readings of a small series are one Gaussian vector.
  Its mean is ``H_k xbar_k`` with ``xbar_k = F_k xbar_(k-1) + B_k u_k``, its
  covariance has the blocks ``H_a C_ab H_b' + delta_ab R_a`` with ``C_kk =
  F_k C_(k-1,k-1) F_k' + Q_k`` and ``C_kl = F_k C_(k-1,l)`` for ``l < k``.
  Every entry is a pair of a value and its derivatives, computed by the
  product rule in exact ``fractions.Fraction`` arithmetic for dyadic
  parameters, so the score ``dmu' S^-1 r + 1/2 (r' S^-1 dS S^-1 r - tr(S^-1
  dS))`` and the information ``dmu_i' S^-1 dmu_j + 1/2 tr(S^-1 dS_i S^-1
  dS_j)`` are exact rationals. No filter step and no gain is used;
- ``frozen_base``: the module as of commit fc630761
  (``tests/frozen_state_space_observation_base.py``); a model without a
  :class:`~uncertis.inverse.filtering.PerStep` and without controls must give its
  results bit for bit (compared by ``float.hex``);
- ``kalman_filter``: the controlled filter of the package, with the same
  controls, for the likelihood and for the innovations;
- ``score_simulation``: the mean of the score over seeded records at the true
  parameter is zero and its second moment is the information.

References:
    [EQ-MEAS-DES-090], [EQ-MEAS-DES-091], [EQ-MEAS-DES-092],
    [EQ-MEAS-DES-141], [EQ-MEAS-DES-002].

"""

from __future__ import annotations

import math
import unittest
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any

import frozen_state_space_observation_base as base

from uncertis.inverse.filtering import (
    PerStep,
    StateSpaceObservationModel,
    kalman_filter,
    simulate,
)
from uncertis.numerics.linalg import cholesky

Q = Fraction
Number = Any


class Dual:
    """A number with its derivatives with respect to every parameter.

    Attributes:
        v: The value.
        d: One derivative per parameter.

    References:
        [EQ-MEAS-DES-141]. The product rule.

    """

    def __init__(self, value: Number, derivatives: Sequence[Number]) -> None:
        """Store the value and the derivatives.

        Args:
            value: The value.
            derivatives: One derivative per parameter.

        References:
            [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

        """
        self.v = value
        self.d = list(derivatives)

    def __add__(self, other: Number) -> Dual:
        """Return the sum.

        Args:
            other: A dual or a number.

        Returns:
            The sum with the sum of the derivatives.

        References:
            [EQ-MEAS-DES-141]. The sum rule.

        """
        if isinstance(other, Dual):
            return Dual(
                self.v + other.v,
                [a + b for a, b in zip(self.d, other.d, strict=True)],
            )
        return Dual(self.v + other, self.d)

    __radd__ = __add__

    def __neg__(self) -> Dual:
        """Return the negative.

        Returns:
            The negative.

        References:
            [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

        """
        return Dual(-self.v, [-a for a in self.d])

    def __sub__(self, other: Number) -> Dual:
        """Return the difference.

        Args:
            other: A dual or a number.

        Returns:
            The difference.

        References:
            [EQ-MEAS-DES-141]. The sum rule.

        """
        return self + (-other if isinstance(other, Dual) else -other)

    def __rsub__(self, other: Number) -> Dual:
        """Return ``other - self``.

        Args:
            other: A number.

        Returns:
            The difference.

        References:
            [EQ-MEAS-DES-141]. The sum rule.

        """
        return (-self) + other

    def __mul__(self, other: Number) -> Dual:
        """Return the product.

        Args:
            other: A dual or a number.

        Returns:
            The product with ``d(ab) = da b + a db``.

        References:
            [EQ-MEAS-DES-141]. The product rule.

        """
        if isinstance(other, Dual):
            return Dual(
                self.v * other.v,
                [
                    a * other.v + self.v * b
                    for a, b in zip(self.d, other.d, strict=True)
                ],
            )
        return Dual(self.v * other, [a * other for a in self.d])

    __rmul__ = __mul__


def value(x: Number) -> Number:
    """Return the value of a dual or of a plain number.

    Args:
        x: A dual or a number.

    Returns:
        ``x.v`` or ``x``.

    References:
        [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

    """
    return x.v if isinstance(x, Dual) else x


def deriv(x: Number, i: int) -> Number:
    """Return the ``i``-th derivative of a dual, zero for a plain number.

    Args:
        x: A dual or a number.
        i: Parameter index.

    Returns:
        The derivative.

    References:
        [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

    """
    return x.d[i] if isinstance(x, Dual) else 0


def seeds(theta: Sequence[Number]) -> list[Dual]:
    """Return the parameters as duals with one unit direction each.

    Args:
        theta: Parameter values.

    Returns:
        One dual per parameter.

    References:
        [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

    """
    one = theta[0] * 0 + 1
    zero = theta[0] * 0
    return [
        Dual(v, [one if i == j else zero for j in range(len(theta))])
        for i, v in enumerate(theta)
    ]


def mm(a: Sequence[Sequence[Number]], b: Sequence[Sequence[Number]]) -> list[list[Any]]:
    """Return ``A B`` for entries that may be duals.

    Args:
        a: Left matrix.
        b: Right matrix.

    Returns:
        The product.

    References:
        [EQ-MEAS-DES-141]. The matrix product.

    """
    cols = list(zip(*b, strict=True))
    out: list[list[Any]] = []
    for row in a:
        new_row: list[Any] = []
        for col in cols:
            acc: Any = 0
            for x, y in zip(row, col, strict=True):
                acc = acc + x * y
            new_row.append(acc)
        out.append(new_row)
    return out


def tr(a: Sequence[Sequence[Number]]) -> list[list[Any]]:
    """Return the transpose.

    Args:
        a: Matrix.

    Returns:
        The transpose.

    References:
        [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

    """
    return [list(c) for c in zip(*a, strict=True)]


def madd(
    a: Sequence[Sequence[Number]], b: Sequence[Sequence[Number]]
) -> list[list[Any]]:
    """Return ``A + B`` for entries that may be duals.

    Args:
        a: Matrix.
        b: Matrix of the same shape.

    Returns:
        The sum.

    References:
        [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

    """
    return [
        [x + y for x, y in zip(r, s, strict=True)] for r, s in zip(a, b, strict=True)
    ]


def fraction_inverse(a: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    """Return the exact inverse by Gauss-Jordan elimination.

    Args:
        a: Square matrix of fractions.

    Returns:
        The inverse.

    Raises:
        ZeroDivisionError: If the matrix is singular.

    References:
        [EQ-MEAS-DES-002]. No mathematical equation is evaluated.

    """
    n = len(a)
    work = [
        [Fraction(x) for x in row] + [Fraction(int(i == j)) for j in range(n)]
        for i, row in enumerate(a)
    ]
    for col in range(n):
        pivot = next(r for r in range(col, n) if work[r][col] != 0)
        work[col], work[pivot] = work[pivot], work[col]
        scale = work[col][col]
        work[col] = [x / scale for x in work[col]]
        for r in range(n):
            if r != col and work[r][col] != 0:
                factor = work[r][col]
                work[r] = [
                    x - factor * y for x, y in zip(work[r], work[col], strict=True)
                ]
    return [row[n:] for row in work]


def fraction_det(a: Sequence[Sequence[Fraction]]) -> Fraction:
    """Return the exact determinant by elimination.

    Args:
        a: Square matrix of fractions.

    Returns:
        The determinant.

    References:
        [EQ-MEAS-DES-002]. No mathematical equation is evaluated.

    """
    n = len(a)
    work = [[Fraction(x) for x in row] for row in a]
    det = Fraction(1)
    for col in range(n):
        pivot = next((r for r in range(col, n) if work[r][col] != 0), None)
        if pivot is None:
            return Fraction(0)
        if pivot != col:
            work[col], work[pivot] = work[pivot], work[col]
            det = -det
        det *= work[col][col]
        for r in range(col + 1, n):
            factor = work[r][col] / work[col][col]
            work[r] = [x - factor * y for x, y in zip(work[r], work[col], strict=True)]
    return det


class Spec:
    """A small model family given by functions of the step and the parameters.

    Attributes:
        name: Label.
        n: State dimension.
        m: Observation dimension.
        p: Number of parameters.
        theta: Parameter values, dyadic rationals.
        steps: Number of steps.
        transition: ``F(k, theta)``.
        process: ``Q(k, theta)``.
        observation: ``H(k, theta)``.
        noise: ``R(k, theta)``.
        control: ``B(k, theta)`` or ``None``.
        mean: ``m_0(theta)``.
        covariance: ``P_0(theta)``.
        data: One reading per step (dyadic rationals).
        controls: One control or ``None`` per step, or ``None``.

    References:
        [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

    """

    def __init__(self, **fields: Any) -> None:
        """Store the fields.

        Args:
            **fields: The attributes above.

        References:
            [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

        """
        self.__dict__.update(fields)


def spec_a() -> Spec:
    """Return the two-state model with every object step dependent.

    Returns:
        ``F_k = [[a, 1/2], [0, 1/2 + k b/4]]``, ``Q_k = diag(c (k+1)/8,
        1/16 + d k/16)``, ``H_k = [[1, (k + a)/4]]``, ``R_k = (2 + k d)/8``,
        ``B_k = (k b/4, c/2)'``, ``m_0 = (b, 1/4)`` and ``P_0 =
        diag(1 + d/4, 1/2)`` with ``theta = (a, b, c, d) = (1/2, 1/4, 3/4,
        1/2)``, five steps and one control per step except at two of them.

    References:
        [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

    """
    return Spec(
        name="A",
        n=2,
        m=1,
        p=4,
        theta=(Q(1, 2), Q(1, 4), Q(3, 4), Q(1, 2)),
        steps=5,
        transition=lambda k, th: [[th[0], Q(1, 2)], [0, Q(1, 2) + k * th[1] * Q(1, 4)]],
        process=lambda k, th: [
            [th[2] * Q(k + 1, 8), 0],
            [0, Q(1, 16) + th[3] * Q(k, 16)],
        ],
        observation=lambda k, th: [[1, (k + th[0]) * Q(1, 4)]],
        noise=lambda k, th: [[(2 + k * th[3]) * Q(1, 8)]],
        control=lambda k, th: [[k * th[1] * Q(1, 4)], [th[2] * Q(1, 2)]],
        mean=lambda th: [th[1], Q(1, 4)],
        covariance=lambda th: [[1 + th[3] * Q(1, 4), 0], [0, Q(1, 2)]],
        data=[[Q(1, 2)], [Q(-1, 4)], [Q(1)], [Q(3, 4)], [Q(-1, 2)]],
        controls=[[Q(1, 2)], None, [Q(-1, 4)], [Q(1)], [Q(3, 4)]],
    )


def spec_b() -> Spec:
    """Return the two-state, two-reading model without controls.

    Returns:
        ``F_k = [[a, k/8], [1/4, b]]``, ``Q_k = diag(1/4 + k/16, 1/8 + c/4)``,
        ``H_k = [[1, c k/4], [b, 1]]``, ``R_k = diag((1 + k)/8 + c/4, 1/4)``,
        ``m_0 = (a, 0)`` and ``P_0 = diag(1, 1/2)`` with ``theta = (a, b, c)
        = (3/4, 1/2, 1/4)``, four steps.

    References:
        [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

    """
    return Spec(
        name="B",
        n=2,
        m=2,
        p=3,
        theta=(Q(3, 4), Q(1, 2), Q(1, 4)),
        steps=4,
        transition=lambda k, th: [[th[0], Q(k, 8)], [Q(1, 4), th[1]]],
        process=lambda k, th: [[Q(1, 4) + Q(k, 16), 0], [0, Q(1, 8) + th[2] * Q(1, 4)]],
        observation=lambda k, th: [[1, th[2] * k * Q(1, 4)], [th[1], 1]],
        noise=lambda k, th: [[Q(1 + k, 8) + th[2] * Q(1, 4), 0], [0, Q(1, 4)]],
        control=None,
        mean=lambda th: [th[0], 0],
        covariance=lambda th: [[1, 0], [0, Q(1, 2)]],
        data=[
            [Q(1, 2), Q(-1, 4)],
            [Q(1), Q(1, 8)],
            [Q(-3, 4), Q(1, 2)],
            [Q(1, 4), Q(-1, 2)],
        ],
        controls=None,
    )


def spec_linear() -> Spec:
    """Return a model whose mean is linear in the parameters.

    Returns:
        Fixed covariances and matrices (``F_k = [[1/2 + k/16, 0], [1/4,
        1/2]]``, ``H_k = [[1, k/4]]``), ``B_k = (th_2 k / 4, th_3)'`` and
        ``m_0 = (th_0, th_1)``, with ``theta = (1/2, -1/4, 3/8, 1/2)``; the
        score and the information are exact rationals.

    References:
        [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

    """
    return Spec(
        name="linear",
        n=2,
        m=1,
        p=4,
        theta=(Q(1, 2), Q(-1, 4), Q(3, 8), Q(1, 2)),
        steps=5,
        transition=lambda k, th: [[Q(1, 2) + Q(k, 16), 0], [Q(1, 4), Q(1, 2)]],
        process=lambda k, th: [[Q(1, 4), Q(1, 16)], [Q(1, 16), Q(1, 8) + Q(k, 32)]],
        observation=lambda k, th: [[1, Q(k, 4)]],
        noise=lambda k, th: [[Q(1, 4) + Q(k, 16)]],
        control=lambda k, th: [[th[2] * k * Q(1, 4)], [th[3]]],
        mean=lambda th: [th[0], th[1]],
        covariance=lambda th: [[1, Q(1, 4)], [Q(1, 4), Q(1, 2)]],
        data=[[Q(1, 2)], [Q(-1, 4)], [Q(1)], [Q(3, 4)], [Q(-1, 2)]],
        controls=[[Q(1, 2)], [Q(1, 4)], [Q(-1, 4)], None, [Q(3, 4)]],
    )


def spec_c() -> Spec:
    """Return a model with a two-column control matrix and no step dependence.

    Returns:
        Two states, two readings, three parameters ``(a, b, c) = (1/2, 1/4,
        3/4)`` in every object: ``F = [[a, 1/4], [b, 1/2]]``, ``Q = diag(1/4 +
        c/8, 1/8 + b/4)``, ``H = [[1, b], [c, 1]]``, ``R = [[1/4 + a/4, c/16],
        [c/16, 1/4]]``, ``B = [[a, b], [c, 1/2]]``, ``m_0 = (a, c)`` and
        ``P_0 = [[1 + b/4, b/8], [b/8, 1/2]]``; four steps, two controls of
        length two and one missing.

    References:
        [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

    """
    return Spec(
        name="C",
        n=2,
        m=2,
        p=3,
        theta=(Q(1, 2), Q(1, 4), Q(3, 4)),
        steps=4,
        transition=lambda k, th: [[th[0], Q(1, 4)], [th[1], Q(1, 2)]],
        process=lambda k, th: [
            [Q(1, 4) + th[2] * Q(1, 8), 0],
            [0, Q(1, 8) + th[1] * Q(1, 4)],
        ],
        observation=lambda k, th: [[1, th[1]], [th[2], 1]],
        noise=lambda k, th: [
            [Q(1, 4) + th[0] * Q(1, 4), th[2] * Q(1, 16)],
            [th[2] * Q(1, 16), Q(1, 4)],
        ],
        control=lambda k, th: [[th[0], th[1]], [th[2], Q(1, 2)]],
        mean=lambda th: [th[0], th[2]],
        covariance=lambda th: [
            [1 + th[1] * Q(1, 4), th[1] * Q(1, 8)],
            [th[1] * Q(1, 8), Q(1, 2)],
        ],
        data=[
            [Q(1, 2), Q(-1, 4)],
            [Q(1), Q(1, 8)],
            [Q(-3, 4), Q(1, 2)],
            [Q(1, 4), Q(-1, 2)],
        ],
        controls=[[Q(1, 2), Q(-1, 4)], None, [Q(1), Q(1, 2)], [Q(-1, 2), Q(1, 4)]],
    )


def dense_exact(
    spec: Spec,
    observed: Sequence[int],
    controls: Sequence[Sequence[Fraction] | None] | None,
    data: Sequence[Sequence[Fraction] | None] | None = None,
) -> dict[str, Any]:
    """Return the exact log-density terms, score and information of a record.

    The readings of the steps in ``observed`` are one Gaussian vector; its
    mean and covariance are built from the step matrices without any filter
    recursion, with derivatives by the product rule in ``Fraction``.

    Args:
        spec: The model family.
        observed: One-based steps with a reading.
        controls: Controls per step or ``None``.
        data: Readings per step; the ones of ``spec`` when omitted.

    Returns:
        A dict with ``logdet`` (``Fraction``), ``quadratic`` (``Fraction``),
        ``size`` (the number of readings), ``score`` (list of fractions) and
        ``information`` (matrix of fractions).

    References:
        [EQ-MEAS-DES-002], [EQ-MEAS-DES-141].

    """
    th = seeds([Fraction(v) for v in spec.theta])
    readings = spec.data if data is None else data
    xbar = list(spec.mean(th))
    cov: dict[tuple[int, int], list[list[Any]]] = {(0, 0): spec.covariance(th)}
    means: list[list[Any]] = [xbar]
    for k in range(1, spec.steps + 1):
        f = spec.transition(k, th)
        shift = [0] * spec.n
        control = None if controls is None else controls[k - 1]
        if control is not None:
            b = spec.control(k, th)
            shift = [
                sum(
                    (b[r][c] * control[c] for c in range(len(control))), start=0 * th[0]
                )
                for r in range(spec.n)
            ]
        prev = means[-1]
        means.append(
            [
                sum((f[r][c] * prev[c] for c in range(spec.n)), start=0 * th[0])
                + shift[r]
                for r in range(spec.n)
            ]
        )
        cov[(k, k)] = madd(mm(mm(f, cov[(k - 1, k - 1)]), tr(f)), spec.process(k, th))
        for k2 in range(k):
            block = mm(f, cov[(k - 1, k2)])
            cov[(k, k2)] = block
            cov[(k2, k)] = tr(block)
    mu: list[Any] = []
    for k in observed:
        h = spec.observation(k, th)
        mu.extend(
            sum((h[r][c] * means[k][c] for c in range(spec.n)), start=0 * th[0])
            for r in range(spec.m)
        )
    size = len(mu)
    sigma: list[list[Any]] = [[0] * size for _ in range(size)]
    for ia, a in enumerate(observed):
        for ib, b in enumerate(observed):
            block = mm(
                mm(spec.observation(a, th), cov[(a, b)]), tr(spec.observation(b, th))
            )
            if a == b:
                block = madd(block, spec.noise(a, th))
            for r in range(spec.m):
                for c in range(spec.m):
                    sigma[ia * spec.m + r][ib * spec.m + c] = block[r][c]
    y: list[Fraction] = []
    for k in observed:
        reading = readings[k - 1]
        assert reading is not None
        y.extend(Fraction(v) for v in reading)
    s_val = [[Fraction(value(sigma[r][c])) for c in range(size)] for r in range(size)]
    inv = fraction_inverse(s_val)
    mu_val = [Fraction(value(x)) for x in mu]
    resid = [a - b for a, b in zip(y, mu_val, strict=True)]
    dmu = [[Fraction(deriv(x, i)) for x in mu] for i in range(spec.p)]
    dsig = [
        [[Fraction(deriv(sigma[r][c], i)) for c in range(size)] for r in range(size)]
        for i in range(spec.p)
    ]

    def mv(a: Sequence[Sequence[Fraction]], v: Sequence[Fraction]) -> list[Fraction]:
        """Return ``A v``.

        Args:
            a: Matrix.
            v: Vector.

        Returns:
            The product.

        References:
            [EQ-MEAS-DES-002]. No mathematical equation is evaluated.

        """
        return [
            sum((x * y for x, y in zip(row, v, strict=True)), start=Fraction(0))
            for row in a
        ]

    def dot(a: Sequence[Fraction], b: Sequence[Fraction]) -> Fraction:
        """Return ``a' b``.

        Args:
            a: Vector.
            b: Vector.

        Returns:
            The inner product.

        References:
            [EQ-MEAS-DES-002]. No mathematical equation is evaluated.

        """
        return sum((x * y for x, y in zip(a, b, strict=True)), start=Fraction(0))

    def trace(a: Sequence[Sequence[Fraction]]) -> Fraction:
        """Return the trace.

        Args:
            a: Square matrix.

        Returns:
            The trace.

        References:
            [EQ-MEAS-DES-002]. No mathematical equation is evaluated.

        """
        return sum((a[i][i] for i in range(len(a))), start=Fraction(0))

    def mats(
        a: Sequence[Sequence[Fraction]], b: Sequence[Sequence[Fraction]]
    ) -> list[list[Fraction]]:
        """Return ``A B``.

        Args:
            a: Matrix.
            b: Matrix.

        Returns:
            The product.

        References:
            [EQ-MEAS-DES-002]. No mathematical equation is evaluated.

        """
        cols = list(zip(*b, strict=True))
        return [[dot(row, col) for col in cols] for row in a]

    w = mv(inv, resid)
    left = [mats(inv, dsig[i]) for i in range(spec.p)]
    score = [
        dot(dmu[i], w) + Fraction(1, 2) * (dot(w, mv(dsig[i], w)) - trace(left[i]))
        for i in range(spec.p)
    ]
    info = [
        [
            dot(dmu[i], mv(inv, dmu[j]))
            + Fraction(1, 2) * trace(mats(left[i], left[j]))
            for j in range(spec.p)
        ]
        for i in range(spec.p)
    ]
    return {
        "logdet": fraction_det(s_val),
        "quadratic": dot(resid, w),
        "size": size,
        "score": score,
        "information": info,
    }


def exact_log_likelihood(dense: dict[str, Any]) -> float:
    """Return the Gaussian log-density from the exact terms.

    Args:
        dense: Output of :func:`dense_exact`.

    Returns:
        ``-1/2 (N log 2 pi + log det + quadratic)``.

    References:
        [EQ-MEAS-DES-002], [EQ-FILT-KF-004].

    """
    return -0.5 * (
        dense["size"] * math.log(2.0 * math.pi)
        + math.log(float(dense["logdet"]))
        + float(dense["quadratic"])
    )


def exact_matrices(
    function: Callable[[Sequence[Number]], Sequence[Sequence[Number]]],
) -> Callable[[Sequence[float]], tuple[tuple[tuple[float, ...], ...], ...]]:
    """Return a function giving the exact derivative matrices of ``function``.

    Args:
        function: Parameter to matrix, written with ``+`` and ``*`` only.

    Returns:
        A function from ``theta`` to the ``p`` derivative matrices, by the
        product rule on floats.

    References:
        [EQ-MEAS-DES-141]. The product rule.

    """

    def derivatives(
        theta: Sequence[float],
    ) -> tuple[tuple[tuple[float, ...], ...], ...]:
        """Return the derivative matrices at ``theta``.

        Args:
            theta: Parameter vector.

        Returns:
            One matrix per parameter.

        References:
            [EQ-MEAS-DES-141]. The product rule.

        """
        matrix = function(seeds([float(v) for v in theta]))
        return tuple(
            tuple(tuple(float(deriv(x, i)) for x in row) for row in matrix)
            for i in range(len(theta))
        )

    return derivatives


def exact_vector(
    function: Callable[[Sequence[Number]], Sequence[Number]],
) -> Callable[[Sequence[float]], tuple[tuple[float, ...], ...]]:
    """Return a function giving the exact derivative vectors of ``function``.

    Args:
        function: Parameter to vector, written with ``+`` and ``*`` only.

    Returns:
        A function from ``theta`` to the ``p`` derivative vectors.

    References:
        [EQ-MEAS-DES-141]. The product rule.

    """

    def derivatives(theta: Sequence[float]) -> tuple[tuple[float, ...], ...]:
        """Return the derivative vectors at ``theta``.

        Args:
            theta: Parameter vector.

        Returns:
            One vector per parameter.

        References:
            [EQ-MEAS-DES-141]. The product rule.

        """
        vector = function(seeds([float(v) for v in theta]))
        return tuple(
            tuple(float(deriv(x, i)) for x in vector) for i in range(len(theta))
        )

    return derivatives


def floats(matrix: Sequence[Sequence[Number]]) -> list[list[float]]:
    """Return a matrix of numbers as floats.

    Args:
        matrix: Matrix of numbers.

    Returns:
        The matrix of floats.

    References:
        [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

    """
    return [[float(x) for x in row] for row in matrix]


def library_model(spec: Spec, style: str, exact: bool) -> StateSpaceObservationModel:
    """Build the model of a spec in one of the ways the library accepts.

    Args:
        spec: The model family.
        style: ``"items"`` (a :class:`PerStep` with one function per step),
            ``"function"`` (a :class:`PerStep` given by a function of the
            step) or ``"plain"`` (functions of ``theta`` only, for a spec that
            does not depend on the step; no :class:`PerStep`).
        exact: Whether to pass exact derivatives (``PerStep`` of the same
            form) instead of central differences.

    Returns:
        The model.

    References:
        [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

    """
    if style == "plain":

        def plain(
            build: Callable[[int, Sequence[Number]], Sequence[Sequence[Number]]],
        ) -> tuple[Any, Any]:
            """Return a function of ``theta`` alone and its exact derivatives.

            Args:
                build: ``(k, theta)`` to matrix, independent of ``k``.

            Returns:
                The function and, when ``exact``, its derivative function.

            References:
                [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

            """
            return (
                lambda th: floats(build(1, th)),
                exact_matrices(lambda t: build(1, t)) if exact else None,
            )

        f, df = plain(spec.transition)
        q, dq = plain(spec.process)
        h, dh = plain(spec.observation)
        r, dr = plain(spec.noise)
        b, db = plain(spec.control) if spec.control is not None else (None, None)
        return StateSpaceObservationModel(
            f,
            q,
            r,
            h,
            lambda th: [float(x) for x in spec.mean(th)],
            lambda th: floats(spec.covariance(th)),
            spec.p,
            df,
            dq,
            dr,
            dh,
            exact_vector(spec.mean) if exact else None,
            exact_matrices(spec.covariance) if exact else None,
            control_matrix=b,
            control_matrix_derivatives=db,
        )

    def per_step(
        build: Callable[[int, Sequence[Number]], Sequence[Sequence[Number]]],
    ) -> tuple[PerStep, PerStep | None]:
        """Return the :class:`PerStep` of an object and of its derivatives.

        Args:
            build: ``(k, theta)`` to matrix.

        Returns:
            The object and, when ``exact``, its exact derivatives.

        References:
            [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

        """
        if style == "function":
            obj = PerStep(function=lambda th, k: floats(build(k, th)))
            der = (
                PerStep(
                    function=lambda th, k: exact_matrices(lambda t: build(k, t))(th)
                )
                if exact
                else None
            )
            return obj, der
        obj = PerStep(
            items=[
                (lambda th, k=k: floats(build(k, th))) for k in range(1, spec.steps + 1)
            ]
        )
        der = (
            PerStep(
                items=[
                    exact_matrices(lambda t, k=k: build(k, t))
                    for k in range(1, spec.steps + 1)
                ]
            )
            if exact
            else None
        )
        return obj, der

    f, df = per_step(spec.transition)
    q, dq = per_step(spec.process)
    h, dh = per_step(spec.observation)
    r, dr = per_step(spec.noise)
    b = db = None
    if spec.control is not None:
        b, db = per_step(spec.control)
    return StateSpaceObservationModel(
        f,
        q,
        r,
        h,
        lambda th: [float(x) for x in spec.mean(th)],
        lambda th: floats(spec.covariance(th)),
        spec.p,
        df,
        dq,
        dr,
        dh,
        exact_vector(spec.mean) if exact else None,
        exact_matrices(spec.covariance) if exact else None,
        control_matrix=b,
        control_matrix_derivatives=db,
    )


def flat(x: Any) -> list[str]:
    """Return the float entries of a nested result as hex strings.

    Args:
        x: A float or nested sequences of floats.

    Returns:
        The ``float.hex`` strings in order, ``none`` for a missing reading.

    References:
        [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

    """
    if x is None:
        return ["none"]
    if isinstance(x, float):
        return [x.hex()]
    out: list[str] = []
    for item in x:
        out.extend(flat(item))
    return out


def scaled_error(got: Sequence[Any], want: Sequence[Any]) -> float:
    """Return the largest absolute difference over the largest entry.

    Args:
        got: Computed vector or matrix (nested sequences allowed).
        want: Reference with the same shape.

    Returns:
        ``max |got - want| / max(1, max |want|)``.

    References:
        [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

    """
    pairs: list[tuple[float, float]] = []

    def walk(a: Any, b: Any) -> None:
        """Collect the aligned entries.

        Args:
            a: Computed entry or sequence.
            b: Reference entry or sequence.

        References:
            [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

        """
        if isinstance(a, (list, tuple)):
            for x, y in zip(a, b, strict=True):
                walk(x, y)
        else:
            pairs.append((float(a), float(b)))

    walk(got, want)
    scale = max(1.0, max(abs(w) for _, w in pairs))
    return max(abs(g - w) for g, w in pairs) / scale


OBSERVED_PATTERNS = ((1, 2, 3, 4, 5), (2, 3, 5), (1, 4), (3,), (1, 5), (2, 3, 4))


class DenseExactTests(unittest.TestCase):
    """The score and the information against the dense stacked Gaussian."""

    def check(
        self,
        spec: Spec,
        style: str,
        exact: bool,
        observed: Sequence[int],
        tolerance: float,
        use_controls: bool = True,
    ) -> None:
        """Compare the library with the exact dense route for one case.

        Args:
            spec: The model family.
            style: ``"items"`` or ``"function"``.
            exact: Exact derivatives or central differences.
            observed: One-based steps with a reading.
            tolerance: Largest scaled error allowed.
            use_controls: Whether to pass the controls of the spec.

        References:
            [EQ-MEAS-DES-141].

        """
        controls = spec.controls if use_controls else None
        dense = dense_exact(spec, observed, controls)
        model = library_model(spec, style, exact)
        theta = [float(v) for v in spec.theta]
        record = [
            [float(v) for v in spec.data[k]] if (k + 1) in observed else None
            for k in range(spec.steps)
        ]
        ctrl = (
            None
            if controls is None
            else [None if c is None else [float(v) for v in c] for c in controls]
        )
        label = f"{spec.name} {style} exact={exact} observed={tuple(observed)}"
        self.assertAlmostEqual(
            model.log_likelihood(theta, record, controls=ctrl),
            exact_log_likelihood(dense),
            delta=1e-12 * max(1.0, abs(exact_log_likelihood(dense))),
            msg=label,
        )
        score = model.score(theta, record, controls=ctrl)
        self.assertLess(scaled_error(score, dense["score"]), tolerance, label)
        info = model.information(theta, spec.steps, observed, controls=ctrl)
        self.assertLess(scaled_error(info, dense["information"]), tolerance, label)

    def test_spec_a_exact_derivatives_every_pattern(self) -> None:
        """Model A with controls, exact derivatives: 1e-12 on every pattern.

        References:
            [EQ-MEAS-DES-141], [EQ-MEAS-DES-091], [EQ-MEAS-DES-092].

        """
        for observed in OBSERVED_PATTERNS:
            for style in ("items", "function"):
                self.check(spec_a(), style, True, observed, 1e-12)

    def test_spec_a_without_controls(self) -> None:
        """Model A with the controls left out (``None``) on both routes.

        References:
            [EQ-MEAS-DES-141].

        """
        for observed in ((1, 2, 3, 4, 5), (2, 4)):
            self.check(spec_a(), "items", True, observed, 1e-12, use_controls=False)

    def test_spec_a_central_differences(self) -> None:
        """Model A with central differences (step 1e-6): 1e-9.

        The derivatives are those of rational functions of low degree, so the
        error of the central differences is of the order of the square of the
        step (1e-12) times a third derivative plus 1e-16 over the step
        (1e-10); the measured scaled errors are 4e-11 at most.

        References:
            [EQ-MEAS-DES-090], [EQ-MEAS-DES-141].

        """
        for observed in ((1, 2, 3, 4, 5), (1, 4)):
            self.check(spec_a(), "items", False, observed, 1e-9)

    def test_spec_b_two_readings_per_step(self) -> None:
        """Model B (two readings per step, no controls), exact: 1e-12.

        References:
            [EQ-MEAS-DES-141].

        """
        for observed in ((1, 2, 3, 4), (2, 3), (4,), (1, 3)):
            for style in ("items", "function"):
                self.check(spec_b(), style, True, observed, 1e-12)

    def test_spec_b_central_differences(self) -> None:
        """Model B with central differences: 1e-9.

        References:
            [EQ-MEAS-DES-090], [EQ-MEAS-DES-141].

        """
        self.check(spec_b(), "function", False, (1, 2, 3, 4), 1e-9)

    def test_linear_in_theta_is_exact_rational(self) -> None:
        """Mean linear in ``theta``: score and information to 1e-13.

        The covariances do not depend on ``theta``, so the score is ``dmu' S^-1
        (y - mu)`` and the information ``dmu' S^-1 dmu``, rational numbers; the
        reference is computed in ``Fraction`` arithmetic.

        References:
            [EQ-MEAS-DES-141], [EQ-MEAS-DES-002].

        """
        spec = spec_linear()
        for observed in ((1, 2, 3, 4, 5), (1, 3, 5), (2,), (4, 5)):
            dense = dense_exact(spec, observed, spec.controls)
            for fraction in dense["information"]:
                self.assertTrue(all(isinstance(x, Fraction) for x in fraction))
            self.check(spec, "items", True, observed, 1e-13)
            self.check(spec, "function", True, observed, 1e-13)

    def test_spec_c_plain_path_with_two_column_control(self) -> None:
        """The path without ``PerStep``, a two-column ``B``: exact and central.

        Model C has no step dependence, so it runs on the time-invariant code
        path (``kalman_filter`` with ``controls``) as well as through
        ``PerStep``; both must equal the dense route, for the score and the
        information, on several reading patterns.

        References:
            [EQ-MEAS-DES-141], [EQ-MEAS-DES-091], [EQ-MEAS-DES-092].

        """
        spec = spec_c()
        self.assertFalse(library_model(spec, "plain", True).is_time_varying)
        for observed in ((1, 2, 3, 4), (2, 4), (1,), (3, 4)):
            for style in ("plain", "items", "function"):
                self.check(spec, style, True, observed, 1e-12)
            self.check(spec, "plain", False, observed, 1e-9)

    def test_information_is_symmetric_and_positive_definite(self) -> None:
        """The information of model A is symmetric and has a Cholesky factor.

        References:
            [EQ-MEAS-DES-091].

        """
        spec = spec_a()
        model = library_model(spec, "items", True)
        info = model.information(
            [float(v) for v in spec.theta],
            spec.steps,
            controls=[
                None if c is None else [float(v) for v in c] for c in spec.controls
            ],
        )
        for i in range(spec.p):
            for j in range(spec.p):
                self.assertEqual(info[i][j], info[j][i])
        # A Cholesky factor exists only for a positive definite matrix.
        self.assertEqual(len(cholesky(info)), spec.p)


class FrozenBaseTests(unittest.TestCase):
    """A model without steps and controls gives the results of the base bit for bit."""

    @staticmethod
    def pair(
        exact: bool, flavour: int
    ) -> tuple[StateSpaceObservationModel, Any, tuple[float, ...], int]:
        """Return the current and the frozen model of one time-invariant case.

        Args:
            exact: Exact derivative functions instead of central differences.
            flavour: ``0`` for a scalar model with six parameters, ``1`` for a
                two-state model with three, ``2`` for a model with constant
                ``F``, ``Q``, ``H`` and ``P_0``.

        Returns:
            The current model, the frozen model, a parameter value and the
            number of steps.

        References:
            [EQ-MEAS-DES-091]. No mathematical equation is evaluated.

        """
        if flavour == 0:
            args: tuple[Any, ...] = (
                lambda t: [[t[0]]],
                lambda t: [[t[1]]],
                lambda t: [[t[2]]],
                lambda t: [[t[3]]],
                lambda t: [t[4]],
                lambda t: [[t[5]]],
                6,
            )
            kwargs: dict[str, Any] = {}
            if exact:
                kwargs = {
                    "transition_derivatives": lambda t: [
                        [[1.0]],
                        [[0.0]],
                        [[0.0]],
                        [[0.0]],
                        [[0.0]],
                        [[0.0]],
                    ],
                    "process_covariance_derivatives": lambda t: [
                        [[0.0]],
                        [[1.0]],
                        [[0.0]],
                        [[0.0]],
                        [[0.0]],
                        [[0.0]],
                    ],
                    "observation_covariance_derivatives": lambda t: [
                        [[0.0]],
                        [[0.0]],
                        [[1.0]],
                        [[0.0]],
                        [[0.0]],
                        [[0.0]],
                    ],
                    "observation_matrix_derivatives": lambda t: [
                        [[0.0]],
                        [[0.0]],
                        [[0.0]],
                        [[1.0]],
                        [[0.0]],
                        [[0.0]],
                    ],
                    "initial_mean_derivatives": lambda t: [
                        [0.0],
                        [0.0],
                        [0.0],
                        [0.0],
                        [1.0],
                        [0.0],
                    ],
                    "initial_covariance_derivatives": lambda t: [
                        [[0.0]],
                        [[0.0]],
                        [[0.0]],
                        [[0.0]],
                        [[0.0]],
                        [[1.0]],
                    ],
                }
            return (
                StateSpaceObservationModel(*args, **kwargs),
                base.StateSpaceObservationModel(*args, **kwargs),
                (0.8, 0.3, 0.5, 1.2, 0.2, 0.9),
                6,
            )
        if flavour == 2:
            c_args: tuple[Any, ...] = (
                [[0.8, 0.1], [0.0, 0.7]],
                [[0.2, 0.0], [0.0, 0.1]],
                lambda t: [[t[0]]],
                [[1.0, 0.5]],
                lambda t: [t[1], 0.0],
                [[1.0, 0.0], [0.0, 2.0]],
                2,
            )
            return (
                StateSpaceObservationModel(*c_args),
                base.StateSpaceObservationModel(*c_args),
                (0.5, 0.3),
                3,
            )
        spec = spec_b()
        n_args: tuple[Any, ...] = (
            lambda t: [[t[0], 0.125], [0.25, t[1]]],
            lambda t: [[0.25, 0.0], [0.0, 0.125 + t[2] * 0.25]],
            lambda t: [[0.5 + t[2], 0.0], [0.0, 0.25]],
            lambda t: [[1.0, t[2]], [t[1], 1.0]],
            lambda t: [t[0], 0.0],
            [[1.0, 0.0], [0.0, 0.5]],
            3,
        )
        del spec
        return (
            StateSpaceObservationModel(*n_args),
            base.StateSpaceObservationModel(*n_args),
            (0.75, 0.5, 0.25),
            4,
        )

    def test_grid_of_models_points_and_schedules(self) -> None:
        """Log-likelihood, score, information, ``at`` and ``derivatives``.

        Two models, central and exact derivatives, three parameter points,
        five reading patterns, records drawn by the current ``simulate``:
        every float equals the base by ``float.hex``.

        References:
            [EQ-MEAS-DES-091], [EQ-MEAS-DES-092].

        """
        checked = 0
        for flavour in (0, 1, 2):
            for exact in (False, True) if flavour == 0 else (False,):
                now, then, theta0, steps = self.pair(exact, flavour)
                for scale in (1.0, 0.9, 1.1):
                    theta = tuple(v * scale for v in theta0)
                    for observed in (None, (1, 2, 4), (2,), (1, steps), (3, 4)):
                        observed = (
                            None
                            if observed is None
                            else tuple(i for i in observed if i <= steps)
                        )
                        record = now.simulate(theta, steps, observed, seed=11)
                        self.assertEqual(
                            flat(now.score(theta, record)),
                            flat(then.score(theta, record)),
                        )
                        self.assertEqual(
                            flat(now.information(theta, steps, observed)),
                            flat(then.information(theta, steps, observed)),
                        )
                        self.assertEqual(
                            now.log_likelihood(theta, record).hex(),
                            then.log_likelihood(theta, record).hex(),
                        )
                        checked += 1
                    der_now = now.derivatives(theta)
                    der_then = then.derivatives(theta)
                    self.assertEqual(
                        flat(
                            [
                                der_now.transition,
                                der_now.process_covariance,
                                der_now.observation_covariance,
                                der_now.observation_matrix,
                                der_now.initial_mean,
                                der_now.initial_covariance,
                            ]
                        ),
                        flat(
                            [
                                der_then.transition,
                                der_then.process_covariance,
                                der_then.observation_covariance,
                                der_then.observation_matrix,
                                der_then.initial_mean,
                                der_then.initial_covariance,
                            ]
                        ),
                    )
                    self.assertEqual(der_now.control_matrix, ())
                    model_now = now.at(theta)
                    model_then = then.at(theta)
                    self.assertEqual(
                        flat(
                            [
                                model_now.transition_matrix,
                                model_now.process_covariance,
                                model_now.observation_matrix,
                                model_now.observation_covariance,
                                model_now.initial_mean,
                                model_now.initial_covariance,
                            ]
                        ),
                        flat(
                            [
                                model_then.transition_matrix,
                                model_then.process_covariance,
                                model_then.observation_matrix,
                                model_then.observation_covariance,
                                model_then.initial_mean,
                                model_then.initial_covariance,
                            ]
                        ),
                    )
        self.assertEqual(checked, 60)

    def test_simulation_equals_the_base(self) -> None:
        """The records drawn at a seed are those of the base.

        References:
            [EQ-FILT-SSM-001].

        """
        for flavour in (0, 1, 2):
            now, then, theta, steps = self.pair(False, flavour)
            for seed in (0, 5):
                self.assertEqual(
                    flat([r for r in now.simulate(theta, steps, None, seed=seed)]),
                    flat([r for r in then.simulate(theta, steps, None, seed=seed)]),
                )

    def test_refusals_have_the_message_of_the_base(self) -> None:
        """Errors of the time-invariant model keep their text.

        References:
            [EQ-MEAS-DES-090].

        """
        now, then, theta, steps = self.pair(False, 0)
        cases: list[Callable[[Any], Any]] = [
            lambda m: m.score(theta, []),
            lambda m: m.score(theta[:2], [[0.1]]),
            lambda m: m.information(theta, 0),
            lambda m: m.information(theta, 3, (3, 3)),
            lambda m: m.log_likelihood(theta, [[0.1, 0.2]]),
        ]
        for case in cases:
            with self.assertRaises(ValueError) as new_error:
                case(now)
            with self.assertRaises(ValueError) as old_error:
                case(then)
            self.assertEqual(str(new_error.exception), str(old_error.exception))

    def test_repeated_entries_equal_the_plain_model(self) -> None:
        """A :class:`PerStep` of equal entries gives the plain results.

        The filter of the stepwise route is built from the same functions as
        ``kalman_filter``, so the equality is exact, not within a tolerance.

        References:
            [EQ-MEAS-DES-141].

        """
        now, _, theta, steps = self.pair(False, 1)
        stepwise = StateSpaceObservationModel(
            PerStep(items=[now.transition] * steps),
            PerStep(function=lambda th, k: now.process_covariance(th)),
            PerStep(items=[now.observation_covariance] * steps),
            PerStep(items=[now.observation_matrix] * steps),
            now.initial_mean,
            now.initial_covariance,
            3,
        )
        self.assertTrue(stepwise.is_time_varying)
        self.assertFalse(now.is_time_varying)
        for observed in (None, (1, 3), (4,)):
            record = now.simulate(theta, steps, observed, seed=3)
            self.assertEqual(
                flat(stepwise.score(theta, record)), flat(now.score(theta, record))
            )
            self.assertEqual(
                flat(stepwise.information(theta, steps, observed)),
                flat(now.information(theta, steps, observed)),
            )
            self.assertEqual(
                stepwise.log_likelihood(theta, record).hex(),
                now.log_likelihood(theta, record).hex(),
            )
            self.assertEqual(
                flat([r for r in stepwise.simulate(theta, steps, observed, seed=3)]),
                flat([r for r in record]),
            )


class ControlTests(unittest.TestCase):
    """Known controls against the filter and the dense route."""

    def test_likelihood_equals_the_controlled_kalman_filter(self) -> None:
        """``log_likelihood`` is the log-likelihood of ``kalman_filter(controls=)``.

        References:
            [EQ-FILT-KF-004], [EQ-MEAS-DES-141].

        """
        spec = spec_linear()
        theta = [float(v) for v in spec.theta]
        record = [[float(v) for v in row] for row in spec.data]
        controls = [None if c is None else [float(v) for v in c] for c in spec.controls]
        plain = StateSpaceObservationModel(
            [[0.5, 0.0], [0.25, 0.5]],
            [[0.25, 0.0625], [0.0625, 0.125]],
            [[0.25]],
            [[1.0, 0.25]],
            lambda t: [t[0], t[1]],
            [[1.0, 0.25], [0.25, 0.5]],
            4,
            control_matrix=lambda t: [[t[2] * 0.25], [t[3]]],
        )
        value = plain.log_likelihood(theta, record, controls=controls)
        reference = kalman_filter(plain.at(theta), record, controls=controls)
        self.assertEqual(value.hex(), reference.log_likelihood.hex())
        self.assertNotEqual(value, plain.log_likelihood(theta, record))

    def test_controlled_innovations_do_not_depend_on_the_control_of_the_data(
        self,
    ) -> None:
        """Shifting the data by the response to a control leaves the innovations.

        With ``y_k -> y_k + H_k sum_j Phi_kj B_j du_j`` and ``u -> u + du`` the
        innovations of ``kalman_filter`` are unchanged; the same shift moves
        the likelihood of the library by exactly nothing.

        References:
            [EQ-FILT-KF-004], [EQ-MEAS-DES-141].

        """
        plain = StateSpaceObservationModel(
            [[0.5, 0.0], [0.25, 0.5]],
            [[0.25, 0.0625], [0.0625, 0.125]],
            [[0.25]],
            [[1.0, 0.25]],
            lambda t: [t[0], t[1]],
            [[1.0, 0.25], [0.25, 0.5]],
            4,
            control_matrix=lambda t: [[t[2] * 0.25], [t[3]]],
        )
        theta = (0.5, -0.25, 0.375, 0.5)
        record = [[0.5], [-0.25], [1.0], [0.75], [-0.5]]
        controls = [[0.5], None, [-0.25], [1.0], [0.75]]
        model = plain.at(theta)
        base_run = kalman_filter(model, record, controls=controls)
        zero_run = kalman_filter(model, record)
        # Response of the noise-free state to the controls, by the recursion
        # xbar_k = F xbar_(k-1) + B u_k of the model matrices, written here.
        f, b, h = (
            model.transition_matrix,
            model.control_matrix,
            model.observation_matrix,
        )
        assert b is not None
        xbar = [0.0, 0.0]
        shifted: list[list[float]] = []
        for k, control in enumerate(controls):
            push = (
                [0.0, 0.0]
                if control is None
                else [b[0][0] * control[0], b[1][0] * control[0]]
            )
            xbar = [
                f[0][0] * xbar[0] + f[0][1] * xbar[1] + push[0],
                f[1][0] * xbar[0] + f[1][1] * xbar[1] + push[1],
            ]
            shifted.append([record[k][0] - (h[0][0] * xbar[0] + h[0][1] * xbar[1])])
        removed = kalman_filter(model, shifted)
        for a, c in zip(base_run.innovations, removed.innovations, strict=True):
            assert a is not None and c is not None
            self.assertAlmostEqual(a[0], c[0], delta=1e-13)
        self.assertAlmostEqual(
            base_run.log_likelihood, removed.log_likelihood, delta=1e-12
        )
        self.assertNotAlmostEqual(base_run.log_likelihood, zero_run.log_likelihood)
        self.assertAlmostEqual(
            plain.log_likelihood(theta, record, controls=controls),
            base_run.log_likelihood,
            delta=0.0,
        )

    def test_information_depends_on_the_control_through_b_only(self) -> None:
        """A parameter in ``B`` has information zero without a control.

        References:
            [EQ-MEAS-DES-141].

        """
        spec = spec_linear()
        model = library_model(spec, "items", True)
        theta = [float(v) for v in spec.theta]
        none = model.information(theta, spec.steps)
        self.assertEqual(none[2][2], 0.0)
        self.assertEqual(none[3][3], 0.0)
        self.assertGreater(none[0][0], 0.0)
        controlled = model.information(
            theta,
            spec.steps,
            controls=[
                None if c is None else [float(v) for v in c] for c in spec.controls
            ],
        )
        self.assertGreater(controlled[2][2], 0.0)
        self.assertGreater(controlled[3][3], 0.0)
        zero_controls = [[0.0]] * spec.steps
        self.assertEqual(
            flat(model.information(theta, spec.steps, controls=zero_controls)),
            flat(none),
        )

    def test_controls_do_not_change_the_covariance_part(self) -> None:
        """Controls scale no covariance: a model with ``B = 0`` ignores them.

        References:
            [EQ-MEAS-DES-141].

        """
        theta = (0.5, 0.25)
        controlled = StateSpaceObservationModel(
            lambda t: [[t[0]]],
            [[0.25]],
            [[0.5]],
            [[1.0]],
            [0.0],
            [[1.0]],
            2,
            control_matrix=[[0.0]],
        )
        plain = StateSpaceObservationModel(
            lambda t: [[t[0]]], [[0.25]], [[0.5]], [[1.0]], [0.0], [[1.0]], 2
        )
        record = [[0.2], None, [0.4]]
        controls = [[1.0], [2.0], [3.0]]
        self.assertEqual(
            flat(controlled.score(theta, record, controls=controls)),
            flat(plain.score(theta, record)),
        )
        self.assertEqual(
            flat(controlled.information(theta, 3, (1, 3), controls=controls)),
            flat(plain.information(theta, 3, (1, 3))),
        )


class MixedEntryTests(unittest.TestCase):
    """Constant entries, ``None`` derivatives and functions in one ``PerStep``."""

    def test_constant_steps_and_none_derivatives(self) -> None:
        """Steps with a constant matrix and no derivative agree with the dense route.

        ``F_k = 4/5`` at steps 1 and 2 (a constant entry, derivative ``None``,
        so zero), ``F_k = k theta_0 / 4`` at steps 3 and 4 with exact
        derivatives, ``R = 3/10 + theta_1``; the same model with the constants
        written as functions, and with explicit zero derivatives, gives the
        same bits.

        References:
            [EQ-MEAS-DES-141].

        """
        spec = Spec(
            name="mixed",
            n=1,
            m=1,
            p=2,
            theta=(Q(1, 2), Q(1, 4)),
            steps=4,
            transition=lambda k, th: [[Q(4, 5)]] if k < 3 else [[th[0] * k * Q(1, 4)]],
            process=lambda k, th: [[Q(1, 5)]],
            observation=lambda k, th: [[Q(1)]],
            noise=lambda k, th: [[Q(3, 10) + th[1]]],
            control=None,
            mean=lambda th: [0 * th[0]],
            covariance=lambda th: [[Q(1)]],
            data=[[Q(3, 10)], [Q(1, 10)], None, [Q(1, 2)]],
            controls=None,
        )
        theta = (0.5, 0.25)
        record = [[0.3], [0.1], None, [0.5]]
        zeros = lambda t: [[[0.0]], [[0.0]]]  # noqa: E731
        dyn = lambda k: lambda t: [[t[0] * k * 0.25]]  # noqa: E731
        d_dyn = lambda k: lambda t: [[[k * 0.25]], [[0.0]]]  # noqa: E731

        def build(
            transition: list[Any], derivatives: list[Any]
        ) -> StateSpaceObservationModel:
            """Return the scalar model with the given transition entries.

            Args:
                transition: One entry per step.
                derivatives: One exact-derivative entry per step.

            Returns:
                The model.

            References:
                [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

            """
            return StateSpaceObservationModel(
                PerStep(items=transition),
                [[0.2]],
                lambda t: [[0.3 + t[1]]],
                [[1.0]],
                [0.0],
                [[1.0]],
                2,
                transition_derivatives=PerStep(items=derivatives),
                observation_covariance_derivatives=lambda t: [[[0.0]], [[1.0]]],
            )

        constants = build(
            [[[0.8]], [[0.8]], dyn(3), dyn(4)], [None, None, d_dyn(3), d_dyn(4)]
        )
        as_functions = build(
            [lambda t: [[0.8]], lambda t: [[0.8]], dyn(3), dyn(4)],
            [None, None, d_dyn(3), d_dyn(4)],
        )
        explicit = build(
            [[[0.8]], [[0.8]], dyn(3), dyn(4)], [zeros, zeros, d_dyn(3), d_dyn(4)]
        )
        dense = dense_exact(spec, (1, 2, 4), None)
        for model in (constants, as_functions, explicit):
            self.assertLess(
                scaled_error(model.score(theta, record), dense["score"]), 1e-12
            )
            self.assertLess(
                scaled_error(
                    model.information(theta, 4, (1, 2, 4)), dense["information"]
                ),
                1e-12,
            )
        for model in (as_functions, explicit):
            self.assertEqual(
                flat(model.score(theta, record)), flat(constants.score(theta, record))
            )
            self.assertEqual(
                flat(model.information(theta, 4, (1, 2, 4))),
                flat(constants.information(theta, 4, (1, 2, 4))),
            )


class SimulationTests(unittest.TestCase):
    """The score over seeded records at the true parameter."""

    def test_score_mean_and_second_moment(self) -> None:
        """Mean zero within four standard errors, second moment equals ``I``.

        Model A with controls, exact derivatives, 400 records at the true
        parameter; the second moment of the first component is compared with
        the information to four standard errors of the sample of squares.

        References:
            [EQ-MEAS-DES-092], [EQ-MEAS-DES-091].

        """
        spec = spec_a()
        model = library_model(spec, "items", True)
        theta = [float(v) for v in spec.theta]
        controls = [None if c is None else [float(v) for v in c] for c in spec.controls]
        observed = (1, 2, 4, 5)
        info = model.information(theta, spec.steps, observed, controls=controls)
        records = 400
        scores = [
            model.score(
                theta,
                model.simulate(
                    theta, spec.steps, observed, seed=seed, controls=controls
                ),
                controls=controls,
            )
            for seed in range(records)
        ]
        for i in range(spec.p):
            column = [s[i] for s in scores]
            mean = math.fsum(column) / records
            var = math.fsum((x - mean) ** 2 for x in column) / (records - 1)
            self.assertLess(abs(mean), 4.0 * math.sqrt(var / records), f"mean {i}")
            squares = [x * x for x in column]
            second = math.fsum(squares) / records
            sq_var = math.fsum((x - second) ** 2 for x in squares) / (records - 1)
            self.assertLess(
                abs(second - info[i][i]),
                4.0 * math.sqrt(sq_var / records),
                f"second {i}",
            )

    def test_stepwise_simulation_uses_the_step_factors(self) -> None:
        """A record of model A is not that of any one step's model.

        References:
            [EQ-FILT-SSM-001], [EQ-MEAS-DES-141].

        """
        spec = spec_a()
        model = library_model(spec, "items", False)
        theta = [float(v) for v in spec.theta]
        controls = [None if c is None else [float(v) for v in c] for c in spec.controls]
        draw = model.simulate(theta, spec.steps, seed=2, controls=controls)
        again = model.simulate(theta, spec.steps, seed=2, controls=controls)
        self.assertEqual(flat([r for r in draw]), flat([r for r in again]))
        other = model.simulate(theta, spec.steps, seed=3, controls=controls)
        self.assertNotEqual(flat([r for r in draw]), flat([r for r in other]))
        self.assertEqual(len(draw), spec.steps)
        # The same draws through the model of one step alone give another record.
        for k in range(1, spec.steps + 1):
            single = simulate(
                model.at(theta, k), spec.steps, seed=2, controls=controls
            ).observations
            self.assertNotEqual(flat(list(draw)), flat(list(single)), f"step {k}")
        # Equal entries reproduce filtering.simulate exactly.
        same = StateSpaceObservationModel(
            PerStep(items=[[[0.5]]] * 3),
            [[0.25]],
            [[0.5]],
            PerStep(function=lambda t, k: [[1.0]]),
            [0.0],
            [[1.0]],
            1,
        )
        plain = simulate(same.at((0.1,), 1), 3, seed=4).observations
        self.assertEqual(
            flat(list(same.simulate((0.1,), 3, seed=4))), flat(list(plain))
        )


class RefusalTests(unittest.TestCase):
    """Lengths, shapes, positive definiteness and misuse."""

    def model(self, **changes: Any) -> StateSpaceObservationModel:
        """Return a small two-parameter model with ``PerStep`` objects.

        Args:
            **changes: Constructor arguments to replace.

        Returns:
            A model with four steps whose ``F`` and ``H`` are per-step.

        References:
            [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

        """
        steps = 4
        args: dict[str, Any] = {
            "transition": PerStep(
                items=[
                    (lambda t, k=k: [[t[0] * k, 0.0], [0.0, 0.5]])
                    for k in range(1, steps + 1)
                ]
            ),
            "process_covariance": [[0.25, 0.0], [0.0, 0.25]],
            "observation_covariance": [[0.5]],
            "observation_matrix": PerStep(
                items=[(lambda t, k=k: [[1.0, t[1] * k]]) for k in range(1, steps + 1)]
            ),
            "initial_mean": [0.0, 0.0],
            "initial_covariance": [[1.0, 0.0], [0.0, 1.0]],
            "n_parameters": 2,
            "control_matrix": [[1.0], [0.5]],
        }
        args.update(changes)
        return StateSpaceObservationModel(**args)

    def test_sequence_length_must_match_the_readings(self) -> None:
        """Too few and too many entries are refused, with the counts.

        References:
            [EQ-MEAS-DES-141].

        """
        model = self.model()
        theta = (0.5, 0.25)
        with self.assertRaisesRegex(ValueError, "transition has 4 entries for 3 steps"):
            model.score(theta, [[0.1], [0.2], [0.3]])
        with self.assertRaisesRegex(ValueError, "transition has 4 entries for 3 steps"):
            model.log_likelihood(theta, [[0.1], [0.2], [0.3]])
        with self.assertRaisesRegex(ValueError, "transition has 4 entries for 5 steps"):
            model.information(theta, 5)
        with self.assertRaisesRegex(ValueError, "transition has 4 entries for 6 steps"):
            model.simulate(theta, 6, seed=1)
        short = self.model(
            observation_covariance=PerStep(items=[[[0.5]], [[0.5]]]),
        )
        with self.assertRaisesRegex(
            ValueError, "observation_covariance has 2 entries for 4 steps"
        ):
            short.score(theta, [[0.1]] * 4)

    def test_derivative_sequence_length_is_checked(self) -> None:
        """An exact-derivative sequence of the wrong length is refused.

        References:
            [EQ-MEAS-DES-141].

        """
        model = self.model(
            transition_derivatives=PerStep(
                items=[
                    (
                        lambda t, k=k: [
                            [[float(k), 0.0], [0.0, 0.0]],
                            [[0.0, 0.0], [0.0, 0.0]],
                        ]
                    )
                    for k in range(1, 4)
                ]
            ),
        )
        with self.assertRaisesRegex(
            ValueError, "transition_derivatives has 3 entries for 4 steps"
        ):
            model.score((0.5, 0.25), [[0.1]] * 4)

    def test_wrong_shape_names_the_step(self) -> None:
        """A matrix of the wrong shape at step 3 is refused there.

        References:
            [EQ-MEAS-DES-141].

        """
        steps = 4

        def bad_transition(t: Sequence[float], k: int) -> list[list[float]]:
            """Return a 3 by 3 matrix at step 3 and a 2 by 2 one elsewhere.

            Args:
                t: Parameters.
                k: Step.

            Returns:
                The matrix.

            References:
                [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

            """
            if k == 3:
                return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            return [[t[0], 0.0], [0.0, 0.5]]

        model = self.model(transition=PerStep(function=bad_transition))
        record = [[0.1]] * steps
        with self.assertRaisesRegex(
            ValueError, r"transition must have shape 2 by 2 \(step 3\)"
        ):
            model.score((0.5, 0.25), record)
        with self.assertRaisesRegex(
            ValueError, r"transition must have shape 2 by 2 \(step 3\)"
        ):
            model.log_likelihood((0.5, 0.25), record)
        with self.assertRaisesRegex(
            ValueError, r"transition must have shape 2 by 2 \(step 3\)"
        ):
            model.information((0.5, 0.25), steps)
        wrong_h = self.model(
            observation_matrix=PerStep(
                function=lambda t, k: [[1.0, 0.0]] if k != 2 else [[1.0], [0.0]]
            )
        )
        with self.assertRaisesRegex(
            ValueError, r"observation_matrix must have shape 1 by 2 \(step 2\)"
        ):
            wrong_h.score((0.5, 0.25), record)
        wrong_r = self.model(
            observation_covariance=PerStep(
                function=lambda t, k: [[0.5]] if k != 4 else [[0.5, 0.0], [0.0, 0.5]]
            )
        )
        with self.assertRaisesRegex(
            ValueError, r"observation_covariance must have shape 1 by 1 \(step 4\)"
        ):
            wrong_r.score((0.5, 0.25), record)

    def test_wrong_derivative_shape_names_the_step(self) -> None:
        """An exact derivative of the wrong shape at step 2 is refused there.

        References:
            [EQ-MEAS-DES-141], [EQ-MEAS-DES-090].

        """

        def derivative(t: Sequence[float], k: int) -> list[list[list[float]]]:
            """Return the derivatives of ``F_k``, wrong in shape at step 2.

            Args:
                t: Parameters.
                k: Step.

            Returns:
                Two matrices.

            References:
                [EQ-MEAS-DES-141]. No mathematical equation is evaluated.

            """
            size = 3 if k == 2 else 2
            return [[[0.0] * size for _ in range(size)] for _ in range(2)]

        model = self.model(transition_derivatives=PerStep(function=derivative))
        with self.assertRaisesRegex(
            ValueError, r"transition derivative 0 must have shape 2 by 2 \(step 2\)"
        ):
            model.score((0.5, 0.25), [[0.1]] * 4)

    def test_innovation_covariance_not_positive_definite_names_the_step(self) -> None:
        """An overflowing predicted covariance is refused at its step.

        ``F_1 = F_2 = 1e100`` squares the prior variance to infinity at step
        2, and the reading of step 3 is the first with an innovation matrix.

        References:
            [EQ-FILT-KF-004].

        """
        big = [[1e100]]
        model = StateSpaceObservationModel(
            PerStep(items=[big, big, [[1.0]]]),
            [[0.0]],
            [[1.0]],
            PerStep(items=[[[1.0]], [[1.0]], [[1.0]]]),
            [0.0],
            [[1.0]],
            1,
        )
        record = [None, None, [0.2]]
        with self.assertRaisesRegex(ValueError, "not positive definite at step 3"):
            model.score((1.0,), record)
        with self.assertRaisesRegex(ValueError, "not positive definite at step 3"):
            model.log_likelihood((1.0,), record)
        with self.assertRaisesRegex(ValueError, "not positive definite at step 3"):
            model.information((1.0,), 3, (3,))

    def test_controls_refusals(self) -> None:
        """Controls of the wrong length or without a control matrix.

        References:
            [EQ-MEAS-DES-141].

        """
        model = self.model()
        theta = (0.5, 0.25)
        record = [[0.1]] * 4
        with self.assertRaisesRegex(ValueError, "one entry per time step"):
            model.score(theta, record, controls=[[1.0]] * 3)
        with self.assertRaisesRegex(ValueError, "one entry per time step"):
            model.information(theta, 4, controls=[[1.0]] * 5)
        with self.assertRaisesRegex(ValueError, "one entry per time step"):
            model.log_likelihood(theta, record, controls=[[1.0]] * 3)
        with self.assertRaisesRegex(
            ValueError, r"control length must equal control_matrix columns \(step 1\)"
        ):
            model.score(theta, record, controls=[[1.0, 2.0]] * 4)
        without = self.model(control_matrix=None)
        with self.assertRaisesRegex(ValueError, "no control_matrix"):
            without.score(theta, record, controls=[[1.0]] * 4)
        with self.assertRaisesRegex(ValueError, "no control_matrix"):
            without.information(theta, 4, controls=[[1.0]] * 4)
        wrong = self.model(
            control_matrix=lambda t: [[1.0], [0.5], [0.25]],
        )
        with self.assertRaisesRegex(ValueError, "control_matrix"):
            wrong.score(theta, record, controls=[[1.0]] * 4)

    def test_control_derivative_shape_is_checked(self) -> None:
        """An exact ``dB`` of the wrong shape is refused.

        References:
            [EQ-MEAS-DES-090], [EQ-MEAS-DES-141].

        """
        model = self.model(
            control_matrix=lambda t: [[t[0]], [0.5]],
            control_matrix_derivatives=lambda t: [
                [[1.0], [0.0], [0.0]],
                [[0.0], [0.0]],
            ],
        )
        with self.assertRaisesRegex(ValueError, "control_matrix derivative 0"):
            model.score((0.5, 0.25), [[0.1]] * 4, controls=[[1.0]] * 4)

    def test_construction_misuse(self) -> None:
        """``PerStep`` needs one form; exact derivatives must match the object.

        References:
            [EQ-MEAS-DES-141].

        """
        with self.assertRaises(ValueError):
            PerStep()
        with self.assertRaises(ValueError):
            PerStep(items=[[[1.0]]], function=lambda t, k: [[1.0]])
        with self.assertRaises(ValueError):
            PerStep(items=[])
        with self.assertRaises(ValueError):
            PerStep(function=3)  # type: ignore[arg-type]
        with self.assertRaisesRegex(
            ValueError, "transition_derivatives must be a PerStep"
        ):
            self.model(transition_derivatives=lambda t: [[[0.0]], [[0.0]]])
        with self.assertRaisesRegex(
            ValueError, "process_covariance_derivatives must be a PerStep"
        ):
            self.model(process_covariance_derivatives=PerStep(function=lambda t, k: []))

    def test_step_is_needed_to_evaluate_a_varying_model(self) -> None:
        """``at`` and ``derivatives`` take a step when the model depends on it.

        References:
            [EQ-MEAS-DES-141].

        """
        model = self.model()
        theta = (0.5, 0.25)
        with self.assertRaisesRegex(ValueError, "pass step"):
            model.at(theta)
        with self.assertRaisesRegex(ValueError, "pass step"):
            model.derivatives(theta)
        with self.assertRaisesRegex(ValueError, "step must be an integer"):
            model.at(theta, 0)
        with self.assertRaisesRegex(ValueError, "no entry for step 5"):
            model.at(theta, 5)
        third = model.at(theta, 3)
        self.assertEqual(third.transition_matrix[0][0], 1.5)
        self.assertAlmostEqual(
            model.derivatives(theta, 3).transition[0][0][0], 3.0, delta=1e-8
        )
        plain = StateSpaceObservationModel(
            [[0.5]], [[0.25]], [[0.5]], [[1.0]], [0.0], [[1.0]], 1
        )
        self.assertEqual(plain.at((1.0,)).transition_matrix, ((0.5,),))
        self.assertEqual(plain.at((1.0,), 7).transition_matrix, ((0.5,),))
        for bad in (0, -3, True, "x", 1.0):
            with self.assertRaisesRegex(ValueError, "step must be an integer"):
                plain.at((1.0,), bad)  # type: ignore[arg-type]
            with self.assertRaisesRegex(ValueError, "step must be an integer"):
                plain.derivatives((1.0,), bad)  # type: ignore[arg-type]
        by_function = self.model(
            transition=PerStep(function=lambda t, k: [[t[0] * k, 0.0], [0.0, 0.5]]),
            observation_matrix=[[1.0, 0.0]],
        )
        self.assertEqual(
            by_function.at((0.5, 0.25), 1000).transition_matrix[0][0], 500.0
        )

    def test_prior_cannot_depend_on_the_step(self) -> None:
        """A ``PerStep`` for the prior or its derivatives is refused at once.

        References:
            [EQ-MEAS-DES-141].

        """
        item = PerStep(items=[[[1.0]], [[1.0]]])
        vector = PerStep(items=[[0.0], [0.0]])
        for name, spec in (
            ("initial_covariance", item),
            ("initial_mean", vector),
            ("initial_mean_derivatives", vector),
            ("initial_covariance_derivatives", item),
        ):
            args: dict[str, Any] = {
                "transition": [[0.9]],
                "process_covariance": [[0.1]],
                "observation_covariance": [[0.2]],
                "observation_matrix": [[1.0]],
                "initial_mean": [0.0],
                "initial_covariance": [[1.0]],
                "n_parameters": 1,
            }
            args[name] = spec
            with self.assertRaisesRegex(ValueError, f"{name} cannot be a PerStep"):
                StateSpaceObservationModel(**args)

    def test_exact_derivative_entry_must_be_a_function_or_none(self) -> None:
        """A constant matrix as an exact-derivative entry is refused at its step.

        References:
            [EQ-MEAS-DES-141].

        """
        model = self.model(
            transition_derivatives=PerStep(items=[None, [[0.0]], None, None])
        )
        with self.assertRaisesRegex(
            ValueError, "transition_derivatives entries must be functions or None"
        ):
            model.score((0.5, 0.25), [[0.1]] * 4)

    def test_controls_may_be_an_iterator(self) -> None:
        """``controls`` is read once, so an iterator gives the list's results.

        References:
            [EQ-FILT-KF-004], [EQ-MEAS-DES-141].

        """
        theta = (0.5, 0.25)
        record = [[0.1], [0.2], None, [0.4]]
        controls = [[1.0], [0.5], None, [2.0]]
        for model in (self.model(), self.model(transition=[[0.9, 0.0], [0.0, 0.5]])):
            kept = list(controls)
            self.assertEqual(
                flat(model.score(theta, record, controls=iter(kept))),
                flat(model.score(theta, record, controls=kept)),
            )
            self.assertEqual(
                flat(model.information(theta, 4, controls=iter(kept))),
                flat(model.information(theta, 4, controls=kept)),
            )
            self.assertEqual(
                model.log_likelihood(theta, record, controls=iter(kept)).hex(),
                model.log_likelihood(theta, record, controls=kept).hex(),
            )
            self.assertEqual(
                flat(list(model.simulate(theta, 4, seed=1, controls=iter(kept)))),
                flat(list(model.simulate(theta, 4, seed=1, controls=kept))),
            )

    def test_empty_record_is_refused(self) -> None:
        """An empty record is refused by a model with steps as without.

        References:
            [EQ-MEAS-DES-141].

        """
        with self.assertRaisesRegex(ValueError, "non-empty"):
            self.model().score((0.5, 0.25), [])
        with self.assertRaisesRegex(ValueError, "non-empty"):
            self.model().log_likelihood((0.5, 0.25), [])


if __name__ == "__main__":
    unittest.main()
