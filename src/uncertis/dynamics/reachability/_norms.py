"""Norms ``(x'P x)^(1/2)`` in which the solutions of a system come closer.

References:
    [REF-BLANCHINI-1999].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis.numerics.linalg import cholesky, symmetric_eigen
from uncertis.numerics.verified import (
    Interval,
    smallest_eigenvalue_bound,
    verified_inverse,
)


class WeightedNorm:
    """The norm ``|L'x|`` for a matrix ``P = L L'``.

    References:
        [EQ-REACH-TUBE-001]. No other equation is evaluated.

    """

    @_equation("EQ-REACH-TUBE-001")
    def __init__(self, weight: Sequence[Sequence[float]] | None, n: int) -> None:
        """Factor the matrix and enclose the inverse of the factor.

        References:
            [EQ-REACH-TUBE-001]. No other equation is evaluated.

        """
        unit = tuple(tuple(float(i == j) for j in range(n)) for i in range(n))
        given = unit if weight is None else tuple(tuple(map(float, r)) for r in weight)
        if len(given) != n or any(len(row) != n for row in given):
            raise ValueError("weight must have one row and column per state")
        if min(symmetric_eigen(given)[0]) <= 0.0:
            raise ValueError("weight must be positive definite")
        self.factor = cholesky(given)
        self.size = n
        self.inverse = verified_inverse(self.factor)

    @_equation("EQ-REACH-TUBE-001")
    def of_box(self, sizes: Sequence[float]) -> float:
        """Return a bound of the norm of all vectors with entries up to given sizes.

        References:
            [EQ-REACH-TUBE-001]. No other equation is evaluated.

        """
        total = Interval(0.0)
        for k in range(self.size):
            part = Interval(0.0)
            for i in range(k, self.size):
                part = part + abs(self.factor[i][k]) * Interval(sizes[i])
            total = total + part * part
        return _root(total)

    @_equation("EQ-REACH-TUBE-001")
    def sides(self, radius: float) -> list[float]:
        """Return how large the entries of a vector of a given norm can be.

        References:
            [EQ-REACH-TUBE-001]. No other equation is evaluated.

        """
        found = []
        for i in range(self.size):
            # ``x = L'^(-1) y`` with ``|y| <= radius``.
            total = Interval(0.0)
            for k in range(self.size):
                total = total + self.inverse[k][i] * self.inverse[k][i]
            found.append((Interval(radius) * _root(total)).hi)
        return found

    @_equation("EQ-REACH-TUBE-001")
    def growth(self, matrix: Sequence[Sequence[Interval]]) -> float:
        """Return a bound of the logarithmic norm of all matrices in the intervals.

        It is the largest eigenvalue of the even part of ``L'J L'^(-1)``.

        References:
            [EQ-REACH-TUBE-001]. No other equation is evaluated.

        """
        n = self.size
        left = [
            [
                _total(self.factor[k][i] * matrix[k][j] for k in range(i, n))
                for j in range(n)
            ]
            for i in range(n)
        ]
        turned = [
            [
                _total(left[i][k] * self.inverse[j][k] for k in range(n))
                for j in range(n)
            ]
            for i in range(n)
        ]
        even = [
            [-0.5 * (turned[i][j] + turned[j][i]) for j in range(n)] for i in range(n)
        ]
        return -smallest_eigenvalue_bound(even)


@_equation("EQ-REACH-TUBE-001")
def _total(terms: Any) -> Interval:
    """Return the sum of intervals.

    References:
        [EQ-REACH-TUBE-001]. No other equation is evaluated.

    """
    found = Interval(0.0)
    for v in terms:
        found = found + v
    return found


@_equation("EQ-REACH-TUBE-001")
def _root(square: Interval) -> float:
    """Return an upper bound of a square root.

    References:
        [EQ-REACH-TUBE-001]. No other equation is evaluated.

    """
    return (
        math.nextafter(math.sqrt(max(square.hi, 0.0)), math.inf) if square.hi else 0.0
    )
