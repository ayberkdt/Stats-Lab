"""Scale robustness of ``solve_convex_qp`` for large linear terms.

The problems are small enough to be solved by hand; every expected value is
the closed form derived in the comment of the test, and the KKT conditions are
re-checked here with plain floats, independently of the library residuals.
"""

from __future__ import annotations

import random
import sys
import unittest

from uncertis.numerics.optimize import solve_convex_qp

EPS = sys.float_info.epsilon
QS = (-2.0, -2e3, -2e6, -2e9, -2e12, -2e15)


def kkt_failures(
    h: list[list[float]],
    q: list[float],
    g: list[list[float]],
    b: list[float],
    x: tuple[float, ...],
    nu: tuple[float, ...],
) -> list[str]:
    """Return the violated KKT conditions of ``(x, nu)`` (empty when optimal).

    Each condition is compared with a scale that the other terms cannot
    inflate: stationarity with the sizes of its own terms, feasibility with the
    row data, the multiplier sign with ``max nu`` and complementarity with
    ``nu_i`` times the size of the row data.
    """
    failures: list[str] = []
    n = len(q)
    for j in range(n):
        terms = [sum(h[j][k] * x[k] for k in range(n)), q[j]]
        terms += [nu[i] * g[i][j] for i in range(len(g))]
        scale = max(abs(t) for t in terms)
        if abs(sum(terms)) > 1e-8 * scale:
            failures.append(f"stationarity[{j}]")
    for i in range(len(g)):
        gx = sum(g[i][j] * x[j] for j in range(n))
        row_scale = max(abs(gx), abs(b[i]), 1e-300)
        slack = b[i] - gx
        if -slack > 1e-8 * row_scale:
            failures.append(f"feasibility[{i}]")
        if nu[i] < -1e-8 * max(nu):
            failures.append(f"sign[{i}]")
        if abs(nu[i] * slack) > 1e-8 * nu[i] * row_scale:
            failures.append(f"complementarity[{i}]")
    return failures


class OneDimensionalLargeLinearTerm(unittest.TestCase):
    """Minimise ``x^2/2 + q x`` subject to ``x <= 1`` over a range of ``q``."""

    def test_solution_and_multiplier_follow_the_closed_form(self) -> None:
        """For ``q <= -1`` the optimum is ``x = 1``, ``nu = -q - 1``."""
        for q in QS:
            with self.subTest(q=q):
                r = solve_convex_qp([[1.0]], [q], None, None, [[1.0]], [1.0])
                self.assertEqual(r.status, "converged")
                assert r.x is not None and r.inequality_multipliers is not None
                self.assertLessEqual(abs(r.x[0] - 1.0), 1e-9)
                nu = r.inequality_multipliers[0]
                self.assertLessEqual(abs(nu - (-q - 1.0)), 1e-8 * abs(q))
                self.assertLessEqual(
                    abs(r.objective - (0.5 + q)), 1e-9 * max(abs(q), 1.0)
                )

    def test_independent_kkt_check_passes(self) -> None:
        """A converged result must satisfy KKT as computed in this file."""
        for q in QS:
            with self.subTest(q=q):
                r = solve_convex_qp([[1.0]], [q], None, None, [[1.0]], [1.0])
                if r.status != "converged":
                    continue
                assert r.x is not None and r.inequality_multipliers is not None
                self.assertEqual(
                    kkt_failures(
                        [[1.0]], [q], [[1.0]], [1.0], r.x, r.inequality_multipliers
                    ),
                    [],
                )

    def test_dual_gap_agrees_with_converged_status(self) -> None:
        """A converged result reports a dual gap that is small, not huge."""
        for q in QS:
            with self.subTest(q=q):
                r = solve_convex_qp([[1.0]], [q], None, None, [[1.0]], [1.0])
                self.assertEqual(r.status, "converged")
                self.assertLessEqual(abs(r.dual_gap), 1e-8 * abs(q))

    def test_complementarity_is_not_judged_small_by_the_q_scale(self) -> None:
        """``nu = 2e12`` times slack ``1`` must not scale to a tiny residual."""
        r = solve_convex_qp([[1.0]], [-2e12], None, None, [[1.0]], [1.0])
        assert r.kkt is not None
        self.assertLessEqual(
            r.kkt.scaled_complementarity, 1e-8, "x is optimal, slack is 0"
        )
        self.assertLessEqual(r.kkt.complementarity, 1e-8 * 2e12)


class TwoVariableMixedActivity(unittest.TestCase):
    """One active and one inactive inequality at three objective scales."""

    # Problem (s is the objective scale):
    #   min  s * (0.5 x1^2 + 0.5 x2^2 - 3 x1 - x2)
    #   s.t. x1 <= 1,  x1 + x2 <= 10.
    # The unconstrained minimiser (3, 1) violates x1 <= 1 and meets
    # x1 + x2 = 4 <= 10. With x1 = 1 active, x2 = 1 and stationarity in x1 gives
    # s * (1 - 3) + nu_1 = 0, so nu_1 = 2 s, nu_2 = 0; objective = s * (-3).

    def _run(self, s: float) -> None:
        """Solve the problem at objective scale ``s`` and check it."""
        h = [[s, 0.0], [0.0, s]]
        q = [-3.0 * s, -1.0 * s]
        g = [[1.0, 0.0], [1.0, 1.0]]
        b = [1.0, 10.0]
        r = solve_convex_qp(h, q, None, None, g, b)
        self.assertEqual(r.status, "converged")
        assert r.x is not None and r.inequality_multipliers is not None
        self.assertLessEqual(abs(r.x[0] - 1.0), 1e-9)
        self.assertLessEqual(abs(r.x[1] - 1.0), 1e-9)
        self.assertLessEqual(abs(r.inequality_multipliers[0] - 2.0 * s), 1e-8 * s)
        self.assertLessEqual(abs(r.inequality_multipliers[1]), 1e-8 * s)
        self.assertLessEqual(abs(r.objective + 3.0 * s), 1e-9 * s)
        self.assertEqual(kkt_failures(h, q, g, b, r.x, r.inequality_multipliers), [])

    def test_objective_scale_one(self) -> None:
        """Objective scale 1."""
        self._run(1.0)

    def test_objective_scale_large(self) -> None:
        """Objective scale 1e9."""
        self._run(1e9)

    def test_objective_scale_small(self) -> None:
        """Objective scale 1e-9."""
        self._run(1e-9)


class RowScaling(unittest.TestCase):
    """Scaling a constraint row must not change the solution."""

    def test_row_factor_leaves_x_unchanged(self) -> None:
        """Rows ``c x <= c`` give ``x = 1`` and ``nu = (-q - 1) / c``."""
        for c in (1e-6, 1.0, 1e6):
            for q in (-2e6, -2e12):
                with self.subTest(c=c, q=q):
                    r = solve_convex_qp([[1.0]], [q], None, None, [[c]], [c])
                    self.assertEqual(r.status, "converged")
                    assert r.x is not None and r.inequality_multipliers is not None
                    self.assertLessEqual(abs(r.x[0] - 1.0), 1e-9)
                    expected = (-q - 1.0) / c
                    self.assertLessEqual(
                        abs(r.inequality_multipliers[0] - expected),
                        1e-8 * expected,
                    )


class UnchangedStatuses(unittest.TestCase):
    """Infeasible and unbounded variants keep their statuses."""

    def test_infeasible_variant(self) -> None:
        """``x <= 1`` and ``x >= 2`` stay certified infeasible."""
        r = solve_convex_qp([[1.0]], [-2e12], None, None, [[1.0], [-1.0]], [1.0, -2.0])
        self.assertEqual(r.status, "infeasible_certified")
        self.assertFalse(r.converged)

    def test_unbounded_variant(self) -> None:
        """``min q x`` with ``x <= 1`` and no curvature stays unbounded."""
        r = solve_convex_qp([[0.0]], [1.0], None, None, [[1.0]], [1.0])
        self.assertEqual(r.status, "unbounded_certified")
        self.assertFalse(r.converged)


def _decimal(rng: random.Random, low: int, high: int) -> float:
    """Return a correctly rounded ``m * 10^k`` with ``k`` in ``[low, high]``."""
    return float(f"{rng.randint(1000, 9999)}e{rng.randint(low, high) - 3}")


class SeparableBoxWithMixedScales(unittest.TestCase):
    """Minimise ``sum h_i x_i^2 / 2 + q_i x_i`` subject to ``x_i <= u_i``.

    The problem separates, so the solution is ``x_i = min(-q_i / h_i, u_i)``.
    The linear terms span many decades, which puts variables of very different
    sizes in one problem.
    """

    def check(self, h: list[float], q: list[float], u: list[float]) -> bool:
        """Assert a converged answer is the closed form; return ``converged``.

        The allowance of a component is ``1e-6`` relative plus the rounding of
        the whole problem: 32 ulps of the largest length ``L = max(|x|, |q| /
        |H|, |u|)``, or of ``max(|H| L, |q|) / h_i`` for a free variable.
        """
        n = len(q)
        hessian = [[h[i] if i == j else 0.0 for j in range(n)] for i in range(n)]
        rows = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        r = solve_convex_qp(hessian, q, None, None, rows, u)
        if not r.converged:
            self.assertNotEqual(r.status, "converged")
            return False
        exact = [min(-q[i] / h[i], u[i]) for i in range(n)]
        q_norm = max(abs(v) for v in q)
        length = max(max(abs(v) for v in r.x), q_norm / max(h), max(abs(v) for v in u))
        gradient_scale = max(max(h) * length, q_norm)
        for i in range(n):
            allowance = 1e-6 * abs(exact[i]) + 32.0 * EPS * max(
                length, gradient_scale / h[i]
            )
            self.assertLessEqual(abs(r.x[i] - exact[i]), allowance, (i, r.x, exact))
        return True

    def test_small_variable_beside_a_large_one_is_not_left_at_its_start(self) -> None:
        """The second variable ends on its bound although ``q_1`` is ``1e10``."""
        self.check(
            [0.006274261863432924, 0.014636528561925216],
            [-12884678523.474323, -0.05414805716874934],
            [-328.5379618635305, -0.8676465788706976],
        )

    def test_violated_bound_of_a_small_variable_is_not_accepted(self) -> None:
        """A bound of ``-16.9`` is enforced beside a variable of ``-1.7e12``."""
        self.check(
            [
                0.062048800042289645,
                0.14693985546921023,
                0.00990230600123249,
                0.007485338716662617,
            ],
            [
                -204.01955479666796,
                -3432916.2522226525,
                0.011385686166777112,
                12482144168.133848,
            ],
            [
                0.7664275716755168,
                0.012842200337252646,
                -16.904985587704008,
                -0.03444221041861722,
            ],
        )

    def test_seeded_problems_up_to_nine_and_thirteen_decades(self) -> None:
        """No converged answer is wrong, and most problems still converge."""
        for decades, least in ((9, 0.9), (13, 0.75)):
            rng = random.Random(20261206 + decades)
            converged = 0
            total = 150
            for case in range(total):
                n = rng.randint(1, 4)
                h = [_decimal(rng, -3, 3) for _ in range(n)]
                q = [
                    rng.choice((-1.0, 1.0)) * _decimal(rng, -3, decades)
                    for _ in range(n)
                ]
                u = [rng.choice((-1.0, 1.0)) * _decimal(rng, -3, 3) for _ in range(n)]
                with self.subTest(decades=decades, case=case):
                    converged += self.check(h, q, u)
            self.assertGreaterEqual(converged, least * total)


class RowJustInsideTheStart(unittest.TestCase):
    """A bound a few ``1e-10`` from the start, beside a right-hand side of one.

    The start ``x = 0`` is feasible, and the slack of the near bound is far
    below the feasibility tolerance times the largest right-hand side. A row
    placed in the working set at the start keeps its slack to the end, so the
    near bound must be reached by a step and not assumed active: otherwise
    the answer is the start, which is wrong by the whole size of the step.
    """

    def test_one_variable_reaches_the_near_bound(self) -> None:
        """``min x^2/2 - x`` with ``x <= d`` and ``-x <= 1`` gives ``x = d``.

        The unconstrained minimiser is 1, so the bound ``x <= d`` is active:
        ``x = d`` and ``nu_1 = 1 - d``, ``nu_2 = 0``.
        """
        for d in (4e-10, 1e-12, 3e-15, 1e-30, 1e-200):
            with self.subTest(d=d):
                h, q = [[1.0]], [-1.0]
                g, b = [[1.0], [-1.0]], [d, 1.0]
                r = solve_convex_qp(h, q, None, None, g, b)
                self.assertEqual(r.status, "converged")
                assert r.x is not None and r.inequality_multipliers is not None
                self.assertLessEqual(abs(r.x[0] - d), 4.0 * EPS * d)
                self.assertLessEqual(abs(r.inequality_multipliers[0] - 1.0), 1e-9)
                self.assertEqual(r.inequality_multipliers[1], 0.0)
                self.assertEqual(
                    kkt_failures(h, q, g, b, r.x, r.inequality_multipliers), []
                )

    def test_two_variables_with_a_coupling_term(self) -> None:
        """The step along the near bound is found, not left at the start.

        ``min x1^2 + x1 x2 + x2^2 - x1 + c x2`` with ``x1 <= d`` and
        ``-x1 - x2 <= 1``, where ``c = 1e-9``: with ``x1 = d`` active,
        stationarity in ``x2`` gives ``x2 = -(d + c)/2``, and stationarity in
        ``x1`` gives ``nu_1 = 1 - 2 d - x2``. The largest right-hand side is
        1, so the steps are computed at that scale and ``x`` is compared at
        a few rounding units of 1, not of ``d``; assuming the bound active
        at the start left an error of ``d`` itself.
        """
        c = 1e-9
        for d in (4e-10, 2e-13):
            with self.subTest(d=d):
                h = [[2.0, 1.0], [1.0, 2.0]]
                q = [-1.0, c]
                g, b = [[1.0, 0.0], [-1.0, -1.0]], [d, 1.0]
                r = solve_convex_qp(h, q, None, None, g, b)
                self.assertEqual(r.status, "converged")
                assert r.x is not None and r.inequality_multipliers is not None
                x2 = -0.5 * (d + c)
                self.assertLessEqual(abs(r.x[0] - d), 8.0 * EPS)
                self.assertLessEqual(abs(r.x[1] - x2), 8.0 * EPS)
                self.assertLessEqual(
                    abs(r.inequality_multipliers[0] - (1.0 - 2.0 * d - x2)), 1e-12
                )
                self.assertEqual(r.inequality_multipliers[1], 0.0)
                self.assertLessEqual(r.kkt.scaled_complementarity, 1e-8)

    def test_slack_at_rounding_level_is_still_taken_as_active(self) -> None:
        """A start one unit in the last place inside the row needs no step.

        ``min |x|^2/2 - 2 x1 - 2 x2`` with ``x1 + x2 <= b`` from
        ``(0.7, 0.3)``: the minimiser is ``(b/2, b/2)``. With ``b = 1 + eps``
        the row is active from the start and nothing is added; with
        ``b = 1 + 1000 eps`` the row is reached by a step and added once.
        """
        h, q = [[1.0, 0.0], [0.0, 1.0]], [-2.0, -2.0]
        for b, additions in ((1.0 + EPS, 0), (1.0 + 1000.0 * EPS, 1)):
            with self.subTest(b=b):
                r = solve_convex_qp(h, q, None, None, [[1.0, 1.0]], [b], x0=[0.7, 0.3])
                self.assertEqual(r.status, "converged")
                assert r.x is not None
                self.assertEqual(r.additions, additions)
                self.assertLessEqual(abs(r.x[0] + r.x[1] - b), 8.0 * EPS)
                self.assertLessEqual(abs(r.x[0] - r.x[1]), 8.0 * EPS)


if __name__ == "__main__":
    unittest.main()
