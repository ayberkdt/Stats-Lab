"""Block-wise acceptance of the MINRES saddle point solver.

The reference solution of every fixture comes from an exact ``Fraction``
Gaussian elimination written in this file, and the block residuals of a
returned iterate are evaluated in exact arithmetic on its float entries.
"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

from uncertis.numerics.linalg import (
    DenseOperator,
    SaddlePointOperator,
    solve_saddle_point_minres,
)

BLOCK_TOLERANCE = 1e-8
WELL_SCALED_TOLERANCE = 1e-9


def lcg_matrix(rows: int, cols: int, seed: int) -> list[list[float]]:
    """Return a deterministic ``rows x cols`` matrix with entries in (-1, 1)."""
    state = seed
    out: list[list[float]] = []
    for _ in range(rows):
        row = []
        for _ in range(cols):
            state = (1103515245 * state + 12345) % (2**31)
            row.append(2.0 * state / 2**31 - 1.0)
        out.append(row)
    return out


def dense_spd(n: int, seed: int) -> list[list[float]]:
    """Return ``M M' + n I`` (symmetric positive definite) for a seeded ``M``."""
    m = lcg_matrix(n, n, seed)
    return [
        [
            sum(m[i][k] * m[j][k] for k in range(n)) + (n if i == j else 0.0)
            for j in range(n)
        ]
        for i in range(n)
    ]


def tridiagonal(n: int) -> list[list[float]]:
    """Return the SPD tridiagonal matrix with diagonal 4 and off-diagonal -1."""
    return [
        [4.0 if i == j else (-1.0 if abs(i - j) == 1 else 0.0) for j in range(n)]
        for i in range(n)
    ]


def exact_solve(matrix: list[list[Fraction]], rhs: list[Fraction]) -> list[Fraction]:
    """Solve a square system exactly by Gaussian elimination with row swaps."""
    n = len(matrix)
    a = [[*row, rhs[i]] for i, row in enumerate(matrix)]
    for c in range(n):
        p = next(r for r in range(c, n) if a[r][c] != 0)
        a[c], a[p] = a[p], a[c]
        for r in range(c + 1, n):
            f = a[r][c] / a[c][c]
            a[r] = [u - f * v for u, v in zip(a[r], a[c], strict=True)]
    x = [Fraction(0)] * n
    for r in range(n - 1, -1, -1):
        s = a[r][n] - sum(a[r][k] * x[k] for k in range(r + 1, n))
        x[r] = s / a[r][r]
    return x


def fnorm(values: list[Fraction]) -> float:
    """Return the 2-norm of exact values as a float."""
    return math.sqrt(float(sum(v * v for v in values)))


class Fixture:
    """A saddle point system ``[H A'; A 0] (x, y) = (f, g)`` with exact data."""

    def __init__(
        self,
        h: list[list[float]],
        a: list[list[float]],
        f: list[float],
        g: list[float],
    ) -> None:
        """Store the float data, its exact image and the exact solution."""
        self.h, self.a, self.f, self.g = h, a, f, g
        self.n, self.m = len(h), len(a)
        fr = Fraction
        self.hq = [[fr(v) for v in row] for row in h]
        self.aq = [[fr(v) for v in row] for row in a]
        n, m = self.n, self.m
        big = [[Fraction(0)] * (n + m) for _ in range(n + m)]
        for i in range(n):
            for j in range(n):
                big[i][j] = self.hq[i][j]
        for k in range(m):
            for j in range(n):
                big[n + k][j] = self.aq[k][j]
                big[j][n + k] = self.aq[k][j]
        rhs = [fr(v) for v in (*f, *g)]
        exact = exact_solve(big, rhs)
        self.x_star = exact[:n]
        self.y_star = exact[n:]

    def operator(self) -> SaddlePointOperator:
        """Return the saddle point operator of the float data."""
        return SaddlePointOperator(DenseOperator(self.h), DenseOperator(self.a))

    def block_residuals(self, x: tuple, y: tuple) -> tuple[float, float]:
        """Return the exact relative stationarity and feasibility residuals."""
        xq = [Fraction(v) for v in x]
        yq = [Fraction(v) for v in y]
        stat = [
            Fraction(self.f[i])
            - sum(self.hq[i][j] * xq[j] for j in range(self.n))
            - sum(self.aq[k][i] * yq[k] for k in range(self.m))
            for i in range(self.n)
        ]
        feas = [
            Fraction(self.g[k]) - sum(self.aq[k][j] * xq[j] for j in range(self.n))
            for k in range(self.m)
        ]
        return (
            fnorm(stat) / fnorm([Fraction(v) for v in self.f]),
            fnorm(feas) / fnorm([Fraction(v) for v in self.g]),
        )

    def solve(self):
        """Run the solver with a tight Krylov tolerance."""
        return solve_saddle_point_minres(
            self.operator(), self.f, self.g, tolerance=1e-10, max_iterations=400
        )


def build(row_scale: float = 1.0, objective_scale: float = 1.0) -> Fixture:
    """Build the 5 + 2 fixture, scaling constraint row 0 and/or the objective."""
    h = dense_spd(5, 11)
    a = lcg_matrix(2, 5, 23)
    f = [v[0] for v in lcg_matrix(5, 1, 37)]
    g = [v[0] for v in lcg_matrix(2, 1, 41)]
    a[0] = [v * row_scale for v in a[0]]
    g[0] *= row_scale
    h = [[v * objective_scale for v in row] for row in h]
    f = [v * objective_scale for v in f]
    return Fixture(h, a, f, g)


class SaddlePointBlockAcceptance(unittest.TestCase):
    """The acceptance of the solver is decided by each residual block."""

    def check_honest(self, fixture: Fixture, tol: float = BLOCK_TOLERANCE) -> None:
        """Assert that a converged flag is backed by both exact block residuals."""
        r = fixture.solve()
        stat, feas = fixture.block_residuals(r.solution, r.multipliers)
        if r.converged:
            self.assertLessEqual(stat, tol, f"stationarity {stat:.3e}")
            self.assertLessEqual(feas, tol, f"feasibility {feas:.3e}")
        else:
            self.assertNotEqual(r.status, "converged")

    def test_well_scaled_converges_with_both_blocks_small(self) -> None:
        """Scale one: converged, both exact block residuals at most 1e-9."""
        fx = build()
        r = fx.solve()
        self.assertTrue(r.converged)
        stat, feas = fx.block_residuals(r.solution, r.multipliers)
        self.assertLessEqual(stat, WELL_SCALED_TOLERANCE)
        self.assertLessEqual(feas, WELL_SCALED_TOLERANCE)
        for u, v in zip(r.solution, fx.x_star, strict=True):
            self.assertAlmostEqual(u, float(v), delta=1e-8)

    def test_constraint_row_scaled_1e6(self) -> None:
        """A 1e6 row must not be reported converged with a swamped block."""
        self.check_honest(build(row_scale=1e6))

    def test_constraint_row_scaled_1e12(self) -> None:
        """A 1e12 row must not be reported converged with a swamped block."""
        self.check_honest(build(row_scale=1e12))

    def test_objective_scaled_1e12(self) -> None:
        """A 1e12 objective block must not swamp the feasibility block."""
        self.check_honest(build(objective_scale=1e12))

    def test_failure_names_the_block(self) -> None:
        """A declined result names the failing block in its stop reason."""
        r = build(row_scale=1e12).solve()
        if not r.converged:
            self.assertIn(
                r.stop_reason,
                (
                    "stationarity_residual",
                    "feasibility_residual",
                    "unscaled_residual",
                    "max_iterations",
                    "breakdown",
                ),
            )
            self.assertNotEqual(r.stop_reason, "converged")

    def test_result_carries_block_residuals(self) -> None:
        """The result reports relative block residuals close to the exact ones."""
        fx = build()
        r = fx.solve()
        stat, feas = fx.block_residuals(r.solution, r.multipliers)
        self.assertLessEqual(r.stationarity_residual, 1e-9)
        self.assertLessEqual(r.feasibility_residual, 1e-9)
        self.assertLessEqual(stat, 1e-9)
        self.assertLessEqual(feas, 1e-9)

    def test_sparse_like_tridiagonal_converges(self) -> None:
        """A tridiagonal Hessian with sparse constraint rows converges."""
        n = 8
        a = [[0.0] * n for _ in range(2)]
        a[0][0], a[0][1], a[0][2] = 1.0, 1.0, -1.0
        a[1][5], a[1][7] = 2.0, 1.0
        f = [float(i + 1) for i in range(n)]
        fx = Fixture(tridiagonal(n), a, f, [1.0, -2.0])
        r = fx.solve()
        self.assertTrue(r.converged)
        stat, feas = fx.block_residuals(r.solution, r.multipliers)
        self.assertLessEqual(stat, WELL_SCALED_TOLERANCE)
        self.assertLessEqual(feas, WELL_SCALED_TOLERANCE)


if __name__ == "__main__":
    unittest.main()
