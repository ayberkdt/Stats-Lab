"""Convex quadratic programs with mixed scales against exact enumeration.

The reference tries every working set of a small problem in rational
arithmetic and keeps the one whose point is feasible with nonnegative
multipliers. It shares no code with the solver.

References:
    [REF-NOCEDAL-WRIGHT-2006, Section 16.5].

"""

from __future__ import annotations

import itertools
import random
import unittest
from fractions import Fraction
from unittest import mock

from uncertis.numerics.linalg._rational import (
    independent_rows,
    product,
    rational_rows,
    solve_exact,
)
from uncertis.numerics.optimize import solve_convex_qp
from uncertis.numerics.optimize.convex import inequality_qp
from uncertis.numerics.optimize.convex._exact_active_set import refine

Rows = list[list[float]]
ZERO = Fraction(0)


def eliminate(a: list[list[Fraction]], b: list[Fraction]) -> list[Fraction] | None:
    """Solve a square rational system, or return ``None`` when it is singular."""
    n = len(a)
    m = [[*row, v] for row, v in zip(a, b, strict=True)]
    for c in range(n):
        pivot = next((r for r in range(c, n) if m[r][c] != 0), None)
        if pivot is None:
            return None
        m[c], m[pivot] = m[pivot], m[c]
        for r in range(n):
            if r != c and m[r][c] != 0:
                f = m[r][c] / m[c][c]
                m[r] = [u - f * w for u, w in zip(m[r], m[c], strict=True)]
    return [m[i][n] / m[i][i] for i in range(n)]


def enumerate_solution(h: Rows, q: list[float], g: Rows, b: list[float]) -> list:
    """Return the exact minimiser of ``x'Hx/2 + q'x`` with ``G x <= b``."""
    n = len(q)
    hh, gg = ([[Fraction(v) for v in row] for row in rows] for rows in (h, g))
    qq, bb = ([Fraction(v) for v in values] for values in (q, b))
    for size in range(min(n, len(g)) + 1):
        for chosen in itertools.combinations(range(len(g)), size):
            kkt = [[*hh[i], *(gg[w][i] for w in chosen)] for i in range(n)]
            kkt += [[*gg[w], *([ZERO] * size)] for w in chosen]
            z = eliminate(kkt, [-v for v in qq] + [bb[w] for w in chosen])
            if z is None or any(v < 0 for v in z[n:]):
                continue
            if all(
                sum(a * v for a, v in zip(row, z[:n], strict=True)) <= limit
                for row, limit in zip(gg, bb, strict=True)
            ):
                return z[:n]
    raise AssertionError("no optimal working set")


def decimal(rng: random.Random, low: int, high: int) -> float:
    """Return a correctly rounded number with a decade in ``[low, high]``."""
    return float(f"{rng.randint(1000, 9999)}e{rng.randint(low, high) - 3}")


class CoupledProblems(unittest.TestCase):
    """Dense Hessians and rows with linear terms over many decades."""

    def problem(
        self, rng: random.Random, decades: int
    ) -> tuple[Rows, list[float], Rows, list[float]]:
        """Return a strictly convex problem whose start zero is feasible."""
        n = rng.randint(1, 4)
        m = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)]
        h = [
            [
                sum(m[k][min(i, j)] * m[k][max(i, j)] for k in range(n))
                + 0.1 * (i == j)
                for j in range(n)
            ]
            for i in range(n)
        ]
        g = [
            [rng.gauss(0.0, 1.0) * (rng.random() < 0.6) for _ in range(n)]
            for _ in range(rng.randint(1, 5))
        ]
        g = [row for row in g if any(row)] or [[1.0] * n]
        q = [rng.choice((-1.0, 1.0)) * decimal(rng, -3, decades) for _ in range(n)]
        return h, q, g, [decimal(rng, -3, 3) for _ in g]

    def test_every_component_equals_the_enumerated_solution(self) -> None:
        """600 seeded problems converge, each component to ``1e-6`` relative."""
        for decades in (3, 6, 9, 13, 20):
            rng = random.Random(20261222 + decades)
            for case in range(120):
                h, q, g, b = self.problem(rng, decades)
                with self.subTest(decades=decades, case=case):
                    r = solve_convex_qp(h, q, None, None, g, b)
                    self.assertEqual(r.status, "converged", r.stop_reason)
                    exact = enumerate_solution(h, q, g, b)
                    for got, want in zip(r.x, exact, strict=True):
                        self.assertLessEqual(
                            abs(Fraction(got) - want), abs(want) * Fraction(1, 10**6)
                        )

    def test_residuals_of_a_small_row_are_not_hidden(self) -> None:
        """A bound missed by 1 beside a variable of ``1e10`` is a full residual."""
        kkt = inequality_qp._kkt(
            ((1.0, 0.0), (0.0, 1.0)),
            (-1e10, -5.0),
            (),
            (),
            ((0.0, 1.0),),
            (1.0,),
            (1e10, 2.0),
            (),
            (3.0,),
        )
        self.assertEqual(kkt.scaled_inequality, 0.5)
        self.assertEqual(kkt.scaled_complementarity, 0.5)
        self.assertEqual(kkt.scaled_stationarity, 0.0)

    def test_without_the_refinement_the_answer_is_not_called_converged(self) -> None:
        """The stricter residual alone turns a wrong answer into ``stagnation``."""
        h = [[0.006274261863432924, 0.0], [0.0, 0.014636528561925216]]
        q = [-12884678523.474323, -0.05414805716874934]
        rows, u = [[1.0, 0.0], [0.0, 1.0]], [-328.5379618635305, -0.8676465788706976]
        self.assertEqual(solve_convex_qp(h, q, None, None, rows, u).x, (u[0], u[1]))
        with mock.patch.object(inequality_qp, "_EXACT_SIZE", 0):
            r = solve_convex_qp(h, q, None, None, rows, u)
        if r.converged:
            self.assertEqual(r.x, (u[0], u[1]))
        else:
            self.assertEqual(r.stop_reason, "residual_above_tolerance")


class RangeTests(unittest.TestCase):
    """Exact values that a double cannot hold."""

    def test_an_exact_value_out_of_range_is_infinite(self) -> None:
        """``10^400`` rounds to infinity with its sign."""
        huge = Fraction(10**400)
        self.assertEqual(inequality_qp._rounded(huge), float("inf"))
        self.assertEqual(inequality_qp._rounded(-huge), float("-inf"))
        self.assertEqual(inequality_qp._rounded(Fraction(1, 10)), 0.1)


class RefinementTests(unittest.TestCase):
    """The exact iteration on problems solved by hand."""

    IDENTITY = ((1.0, 0.0), (0.0, 1.0))

    def test_projection_on_a_line_and_a_bound(self) -> None:
        """``min |x - (3, 1)|^2 / 2`` with ``x1 + x2 = 2``, ``x1 <= 1``.

        On the line the minimiser is ``(2, 0)``, which breaks the bound, so
        ``x = (1, 1)``. Stationarity ``x - (3, 1) + lambda (1, 1) + nu (1, 0) =
        0`` gives ``lambda = 0`` and ``nu = 2``.
        """
        for start in ((1.0, 1.0), (2.0, 0.0), (-5.0, 40.0)):
            with self.subTest(start=start):
                out = refine(
                    self.IDENTITY,
                    (-3.0, -1.0),
                    ((1.0, 1.0),),
                    (2.0,),
                    ((1.0, 0.0),),
                    (1.0,),
                    start,
                    (),
                    50,
                )
                assert out is not None
                self.assertEqual(out.x, (1, 1))
                self.assertEqual(out.equality_multipliers, (0,))
                self.assertEqual(out.inequality_multipliers, (2,))
                self.assertEqual(out.working, (0,))

    def test_an_infeasible_start_is_repaired_by_the_first_phase(self) -> None:
        """``x >= 1``, ``y >= 2``, ``x + y <= 3`` leave only ``(1, 2)``."""
        rows = ((-1.0, 0.0), (0.0, -1.0), (1.0, 1.0))
        out = refine(
            self.IDENTITY,
            (0.0, 0.0),
            (),
            (),
            rows,
            (-1.0, -2.0, 3.0),
            (0.0, 0.0),
            (),
            50,
        )
        assert out is not None
        self.assertEqual(out.x, (1, 2))

    def test_a_singular_hessian_and_a_linear_program(self) -> None:
        """``min x^2/2 - y`` with ``y <= 3``, then ``min -x - 2 y`` on a triangle."""
        flat = ((1.0, 0.0), (0.0, 0.0))
        out = refine(
            flat, (0.0, -1.0), (), (), ((0.0, 1.0),), (3.0,), (5.0, 0.0), (), 50
        )
        assert out is not None
        self.assertEqual((out.x, out.inequality_multipliers), ((0, 3), (1,)))
        triangle = ((-1.0, 0.0), (0.0, -1.0), (1.0, 1.0))
        out = refine(
            ((0.0, 0.0), (0.0, 0.0)),
            (-1.0, -2.0),
            (),
            (),
            triangle,
            (0.0, 0.0, 1.0),
            (0.0, 0.0),
            (0, 1),
            50,
        )
        assert out is not None
        self.assertEqual(out.x, (0, 1))
        self.assertEqual(out.inequality_multipliers, (1, 0, 2))

    def test_no_answer_without_a_minimiser_or_a_feasible_point(self) -> None:
        """An unbounded, an infeasible and a truncated problem give ``None``."""
        flat = ((0.0,),)
        self.assertIsNone(
            refine(flat, (1.0,), (), (), ((1.0,),), (0.0,), (0.0,), (), 50)
        )
        both = ((1.0,), (-1.0,))
        self.assertIsNone(
            refine(((1.0,),), (0.0,), (), (), both, (0.0, -1.0), (0.0,), (), 50)
        )
        self.assertIsNone(
            refine(
                ((1.0,),), (0.0,), ((1.0,), (1.0,)), (0.0, 1.0), (), (), (0.0,), (), 9
            )
        )
        self.assertIsNone(
            refine(((1.0,),), (5.0,), (), (), ((1.0,),), (0.0,), (0.0,), (), 0)
        )


class RationalAlgebraTests(unittest.TestCase):
    """The fraction-free elimination against substitution."""

    def test_random_systems_of_any_rank(self) -> None:
        """A solution satisfies the system; ``None`` only without one."""
        rng = random.Random(1)
        inconsistent = 0
        for _ in range(500):
            m, n = rng.randint(1, 5), rng.randint(1, 5)
            a = [
                [Fraction(rng.randint(-3, 3), rng.randint(1, 4)) for _ in range(n)]
                for _ in range(m)
            ]
            if m > 1 and rng.random() < 0.4:
                a[-1] = [2 * v for v in a[0]]
            known = [Fraction(rng.randint(-2, 2)) for _ in range(n)]
            b = [product(row, known) for row in a]
            solvable = rng.random() < 0.5
            if not solvable:
                b = [Fraction(rng.randint(-3, 3), 2) for _ in a]
            x = solve_exact(a, b)
            if x is None:
                self.assertFalse(solvable)
                rank = len(independent_rows(a))
                extended = [[*row, v] for row, v in zip(a, b, strict=True)]
                self.assertGreater(len(independent_rows(extended)), rank)
                inconsistent += 1
            else:
                self.assertEqual([product(row, x) for row in a], b)
        self.assertGreater(inconsistent, 50)

    def test_rows_keep_every_bit(self) -> None:
        """``0.1`` is the binary fraction and not one tenth."""
        self.assertEqual(rational_rows([[0.1]])[0][0], Fraction(0.1))
        self.assertNotEqual(rational_rows([[0.1]])[0][0], Fraction(1, 10))


if __name__ == "__main__":
    unittest.main()
