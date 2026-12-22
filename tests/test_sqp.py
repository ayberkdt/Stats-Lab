"""Tests of the sequential quadratic programming method (ADR-0428).

Fixtures MI-23 to MI-30 of the mathematical-infrastructure specification
through the SQP route, plus an inconsistent linearization at a feasible
problem (elastic mode), a nonconvex Lagrangian Hessian (recorded shift), the
Maratos problem, failure semantics and negative controls.

Every expected value comes from an independent route: the closed forms of the
fixtures (``math_infra_oracles``), the exact enumeration of the active sets of
small convex quadratic programs in ``Fraction`` arithmetic, the KKT residual
recomputed here in ``Fraction`` from the returned point and multipliers, an
independent damped BFGS formula in ``Fraction``, and the interior-point method
as a second solver (agreement within a stated tolerance). Nothing is taken
from the module under test, except where a test says that it checks the
module's own record against the independent one.
"""

from __future__ import annotations

import dataclasses
import math
import random
import unittest
from fractions import Fraction
from unittest import mock

import math_infra_oracles as oracles
from test_interior_point import (
    enumerate_qp,
    exact_residual,
    mi23,
    mi24,
    mi25,
    mi26,
    mi27,
    mi28,
    mi29,
    mi30,
    qp_problem,
    random_qp,
    zero_hessian,
)

from uncertis.numerics.optimize import (
    ConstraintBlock,
    NonlinearProblem,
    minimize_interior_point,
    minimize_sqp,
    nlp_kkt_residual,
)
from uncertis.numerics.optimize.constrained.sqp import (
    _bfgs_update,
    _is_positive_definite,
)

F = Fraction
TOL = 1e-8


def exact_kkt_ok(result, grad, jac_eq, c, jac_in, g, tol: float = 5e-8) -> None:
    """Recompute the KKT residual in exact arithmetic from the returned values."""
    values = exact_residual(
        grad,
        jac_eq,
        result.equality_multipliers,
        c,
        jac_in,
        result.inequality_multipliers,
        g,
    )
    assert all(v <= F(tol) for v in values), values


def maratos() -> NonlinearProblem:
    """Min 2 (x^2 + y^2 - 1) - x subject to x^2 + y^2 - 1 = 0 (Maratos effect).

    The solution is (1, 0); with ``L = f + lambda c``: ``(4x - 1, 4y) +
    lambda (2x, 2y) = 0`` gives ``3 + 2 lambda = 0``, ``lambda = -3/2``.
    """
    return NonlinearProblem(
        2,
        lambda x: 2.0 * (x[0] ** 2 + x[1] ** 2 - 1.0) - x[0],
        lambda x: (4.0 * x[0] - 1.0, 4.0 * x[1]),
        hessian=lambda x: ((4.0, 0.0), (0.0, 4.0)),
        equality=ConstraintBlock(
            "equality",
            1,
            lambda x: (x[0] ** 2 + x[1] ** 2 - 1.0,),
            jacobian=lambda x: ((2.0 * x[0], 2.0 * x[1]),),
            hessian=lambda x, w: ((2.0 * w[0], 0.0), (0.0, 2.0 * w[0])),
        ),
    )


def hyperbola() -> NonlinearProblem:
    """Min x^2 + y^2 subject to x y = 1 (minimizers (1, 1), (-1, -1), lambda -2)."""
    return NonlinearProblem(
        2,
        lambda x: x[0] ** 2 + x[1] ** 2,
        lambda x: (2.0 * x[0], 2.0 * x[1]),
        hessian=lambda x: ((2.0, 0.0), (0.0, 2.0)),
        equality=ConstraintBlock(
            "equality",
            1,
            lambda x: (x[0] * x[1] - 1.0,),
            jacobian=lambda x: ((x[1], x[0]),),
            hessian=lambda x, w: ((0.0, w[0]), (w[0], 0.0)),
        ),
    )


def inconsistent_start() -> NonlinearProblem:
    """Min (x - 2)^2 subject to x^2 - 1 = 0, started at x = 0.

    At ``x = 0`` the linearized equality is ``0 p - 1 = 0``: inconsistent,
    although the nonlinear equality has the solutions +-1; ``f(1) = 1 <
    f(-1) = 9``; ``2 (x - 2) + 2 lambda x = 0`` at ``x = 1`` gives ``lambda = 1``.
    """
    return NonlinearProblem(
        1,
        lambda x: (x[0] - 2.0) ** 2,
        lambda x: (2.0 * (x[0] - 2.0),),
        hessian=lambda x: ((2.0,),),
        equality=ConstraintBlock(
            "equality",
            1,
            lambda x: (x[0] ** 2 - 1.0,),
            jacobian=lambda x: ((2.0 * x[0],),),
            hessian=lambda x, w: ((2.0 * w[0],),),
        ),
    )


def log_barrier_like() -> NonlinearProblem:
    """Min 5 x - log x on x > 0: x = 1/5; a QP step from x = 1 leaves the domain."""
    return NonlinearProblem(
        1,
        lambda x: 5.0 * x[0] - math.log(x[0]),
        lambda x: (5.0 - 1.0 / x[0],),
        hessian=lambda x: ((1.0 / x[0] ** 2,),),
    )


class FixtureTests(unittest.TestCase):
    """MI-23 to MI-30 against their closed forms, for both Hessian options."""

    def test_mi23_active_inequality(self) -> None:
        """MI-23: x = 1, nu = 2, objective 1, from three starts."""
        o = oracles.mi_23()
        for hessian in ("bfgs", "exact"):
            for x0 in (0.0, 5.0, -3.0):
                r = minimize_sqp(mi23(), (x0,), hessian=hessian)
                self.assertEqual((r.status, r.converged), ("converged", True))
                self.assertAlmostEqual(r.x[0], float(o["x"]), delta=1e-8)
                self.assertAlmostEqual(
                    r.inequality_multipliers[0], float(o["multiplier"]), delta=1e-8
                )
                self.assertAlmostEqual(r.value, float(o["value"]), delta=1e-8)
                x = r.x[0]
                exact_kkt_ok(r, (2.0 * (x - 2.0),), (), (), ((1.0,),), (x - 1.0,))

    def test_mi24_equality_multiplier_sign(self) -> None:
        """MI-24: (1/2, 1/2), lambda = -1 (L = f + lambda c)."""
        o = oracles.mi_24()
        for hessian in ("bfgs", "exact"):
            for x0 in ((3.0, -2.0), (0.0, 0.0), (-40.0, 25.0)):
                r = minimize_sqp(mi24(), x0, hessian=hessian)
                self.assertEqual(r.status, "converged", x0)
                for a, b in zip(r.x, o["x"], strict=True):
                    self.assertAlmostEqual(a, float(b), delta=1e-8)
                self.assertAlmostEqual(
                    r.equality_multipliers[0], float(o["multiplier"]), delta=1e-8
                )
                x, y = r.x
                exact_kkt_ok(r, (2 * x, 2 * y), ((1.0, 1.0),), (x + y - 1.0,), (), ())

    def test_mi25_nonlinear_active_constraint(self) -> None:
        """MI-25: (1, 0), nu = 1; the Lagrangian Hessian there is 4 I."""
        o = oracles.mi_25()
        for hessian in ("bfgs", "exact"):
            for x0 in ((0.0, 0.5), (3.0, 3.0), (-1.0, -0.4)):
                r = minimize_sqp(mi25(), x0, hessian=hessian)
                self.assertEqual(r.status, "converged", (hessian, x0))
                for a, b in zip(r.x, o["x"], strict=True):
                    self.assertAlmostEqual(a, float(b), delta=1e-7)
                self.assertAlmostEqual(
                    r.inequality_multipliers[0], float(o["multiplier"]), delta=1e-7
                )
                self.assertAlmostEqual(r.value, float(o["value"]), delta=1e-7)
                x, y = r.x
                exact_kkt_ok(
                    r,
                    (2 * (x - 2), 2 * y),
                    (),
                    (),
                    ((2 * x, 2 * y),),
                    (x * x + y * y - 1.0,),
                )

    def test_mi26_two_local_roots_no_uniqueness_claim(self) -> None:
        """MI-26: roots +-1, the side depends on the start; no uniqueness asserted."""
        o = oracles.mi_26()
        for hessian in ("bfgs", "exact"):
            sides = {}
            for x0 in (0.5, 2.0, -0.5, -3.0):
                r = minimize_sqp(mi26(), (x0,), hessian=hessian)
                self.assertEqual(r.status, "converged", (hessian, x0))
                self.assertAlmostEqual(abs(r.x[0]), 1.0, delta=1e-7)
                self.assertAlmostEqual(
                    r.equality_multipliers[0], float(o["multiplier"]), delta=1e-7
                )
                self.assertAlmostEqual(r.value, float(o["value"]), delta=1e-7)
                sides[x0] = math.copysign(1.0, r.x[0])
            # Local method: it stays on the side of the start.
            self.assertEqual(sides, {0.5: 1.0, 2.0: 1.0, -0.5: -1.0, -3.0: -1.0})

    def test_mi27_infeasible_pair_certified_only_by_the_linear_certificate(
        self,
    ) -> None:
        """MI-27: x >= 1 and x <= 0; only the exact Farkas vector certifies."""
        o = oracles.mi_27()
        for hessian in ("bfgs", "exact"):
            r = minimize_sqp(mi27(), (0.5,), hessian=hessian)
            self.assertEqual(r.status, "infeasible_certified", hessian)
            self.assertFalse(r.converged)
            cert = r.certificate
            self.assertEqual(cert.verification, "exact")
            y = list(cert.exact_inequality)
            a = [F(-1), F(1)]
            b = [F(1), F(0)]
            self.assertTrue(all(v >= 0 for v in y))
            self.assertEqual(sum(ai * yi for ai, yi in zip(a, y, strict=True)), 0)
            self.assertGreater(sum(bi * yi for bi, yi in zip(b, y, strict=True)), 0)
            # A positive multiple of the oracle vector (1, 1).
            self.assertEqual(
                y[0] * F(int(o["certificate"][1])), y[1] * F(int(o["certificate"][0]))
            )
            # The QP statuses record the infeasible linearization; they did not
            # decide the status (the elastic subproblem ran).
            self.assertTrue(
                any(s.startswith(("infeasible", "suspected")) for s, _ in r.qp_statuses)
            )
            self.assertGreaterEqual(r.elastic_iterations, 1)

    def test_nonlinear_infeasibility_is_never_certified(self) -> None:
        """x^2 + 1 <= 0: every linearization near 0 is QP infeasible; no certificate.

        The QP statuses contain an ``infeasible_certified`` entry (the Farkas
        vector of the LINEARIZED rows), and the NLP status is still only
        ``suspected_infeasible``.
        """
        problem = NonlinearProblem(
            1,
            lambda x: x[0],
            lambda x: (1.0,),
            hessian=lambda x: ((0.0,),),
            inequality=ConstraintBlock(
                "inequality",
                1,
                lambda x: (x[0] ** 2 + 1.0,),
                jacobian=lambda x: ((2.0 * x[0],),),
                hessian=lambda x, w: ((2.0 * w[0],),),
            ),
        )
        for hessian in ("bfgs", "exact"):
            r = minimize_sqp(problem, (1.0,), hessian=hessian)
            self.assertEqual(r.status, "suspected_infeasible", hessian)
            self.assertIsNone(r.certificate)
            self.assertFalse(r.converged)
            self.assertGreater(r.infeasibility, 0.9)
            self.assertIn("not a proof", r.message)
            self.assertIn("no certificate", r.message)

    def test_mi28_singular_jacobian_is_reported(self) -> None:
        """MI-28: x -> 0, the active Jacobian 2x vanishes; LICQ reported failing."""
        o = oracles.mi_28()
        for hessian in ("bfgs", "exact"):
            r = minimize_sqp(mi28(), (1.0,), hessian=hessian)
            self.assertEqual(r.status, "converged", hessian)
            self.assertIn("LICQ fails", r.message)
            self.assertAlmostEqual(r.x[0], float(o["x"]), delta=2e-4)
            self.assertEqual(r.diagnostics.licq, "fails")
            self.assertEqual(r.diagnostics.derivative_claim, "none")
            # Stationarity holds for any multiplier at x = 0.
            residual = nlp_kkt_residual(mi28(), (0.0,), (5.0,), ())
            self.assertEqual(residual.stationarity, 0.0)

    def test_mi29_domain_trial_is_rejected_and_state_kept(self) -> None:
        """MI-29: -log x on 0 < x <= 2 (as a row and as a bound), x = 2, nu = 1/2."""
        o = oracles.mi_29()
        for hessian in ("bfgs", "exact"):
            r = minimize_sqp(mi29(), (1.0,), hessian=hessian)
            self.assertEqual(r.status, "converged", hessian)
            self.assertAlmostEqual(r.x[0], float(o["x"]), delta=1e-8)
            self.assertAlmostEqual(
                r.inequality_multipliers[0], float(o["multiplier"]), delta=1e-8
            )
            self.assertAlmostEqual(r.value, o["value_float"], delta=1e-8)
            b = minimize_sqp(mi29(False), (1.0,), hessian=hessian)
            self.assertEqual(b.status, "converged", hessian)
            self.assertAlmostEqual(b.upper_multipliers[0], 0.5, delta=1e-8)
            self.assertEqual(b.lower_multipliers, (0.0,))
        # A step that leaves the domain of the objective: rejected, state kept.
        s = minimize_sqp(log_barrier_like(), (1.0,))
        self.assertEqual(s.status, "converged")
        self.assertGreaterEqual(s.rejected_steps, 1)
        self.assertGreaterEqual(s.counts.failures, 1)
        self.assertAlmostEqual(s.x[0], 0.2, delta=1e-8)
        self.assertTrue(s.x[0] > 0.0)
        self.assertTrue(any(rec.trials >= 2 for rec in s.history))
        self.assertTrue(
            all(math.isfinite(rec.merit_trial) for rec in s.history if rec.accepted)
        )

    def test_mi30_weakly_active_bound_and_redundant_rows(self) -> None:
        """MI-30: duplicated equality, weak bound; the solution is (0, 1), nu_lo 0."""
        oracle = oracles.mi_30()
        expected = tuple(float(v) for v in oracle["x"])
        for hessian in ("bfgs", "exact"):
            for scale in (1.0, float(oracle["row_scale"])):
                r = minimize_sqp(mi30(scale), (2.0, 3.0), hessian=hessian)
                self.assertEqual(r.status, "converged", (hessian, scale))
                for a, b in zip(r.x, expected, strict=True):
                    self.assertAlmostEqual(a, b, delta=1e-8)
                d = r.diagnostics
                self.assertEqual(d.weakly_active, ("lower[0]",))
                self.assertFalse(d.strict_complementarity)
                self.assertEqual(d.licq, "fails")
                self.assertAlmostEqual(r.lower_multipliers[0], 0.0, delta=1e-8)
                # Only lambda_1 + scale lambda_2 is determined (stationarity).
                lam = r.equality_multipliers
                x, y = r.x
                combined = lam[0] + scale * lam[1]
                self.assertLess(
                    max(
                        abs(x + combined - r.lower_multipliers[0]),
                        abs(y - 1 + combined),
                    ),
                    1e-8,
                )


class IndependentSolverTests(unittest.TestCase):
    """Agreement with the interior-point method and with exact enumeration."""

    def test_agreement_with_the_interior_point_method(self) -> None:
        """Solution and multipliers agree within 5e-8 (measured maximum 1.1e-8)."""
        cases = (
            (mi23(), (0.0,)),
            (mi24(), (3.0, -2.0)),
            (mi25(), (0.0, 0.5)),
            (mi29(), (1.0,)),
        )
        for problem, x0 in cases:
            ip = minimize_interior_point(problem, x0)
            self.assertEqual(ip.status, "converged")
            for hessian in ("bfgs", "exact"):
                sq = minimize_sqp(problem, x0, hessian=hessian)
                self.assertEqual(sq.status, "converged")
                for a, b in zip(sq.x, ip.x, strict=True):
                    self.assertAlmostEqual(a, b, delta=5e-8)
                for a, b in zip(
                    sq.inequality_multipliers + sq.equality_multipliers,
                    ip.inequality_multipliers + ip.equality_multipliers,
                    strict=True,
                ):
                    self.assertAlmostEqual(a, b, delta=5e-8)
                self.assertAlmostEqual(sq.value, ip.value, delta=5e-8)
                self.assertLessEqual(sq.kkt.max_unscaled, TOL)
                self.assertLessEqual(ip.kkt.max_unscaled, 5e-8)

    def test_random_convex_qps_against_exact_enumeration(self) -> None:
        """Twenty QPs: x, nu and the objective equal the exact KKT point."""
        for seed in range(20):
            data = random_qp(seed)
            x_exact, nu_exact, objective = enumerate_qp(*data)[0]
            for hessian in ("bfgs", "exact"):
                r = minimize_sqp(qp_problem(*data), (2.0, -3.0, 1.5), hessian=hessian)
                self.assertEqual(r.status, "converged", (seed, hessian))
                for a, b in zip(r.x, x_exact, strict=True):
                    self.assertAlmostEqual(a, float(b), delta=1e-6, msg=seed)
                for a, b in zip(r.inequality_multipliers, nu_exact, strict=True):
                    self.assertAlmostEqual(a, float(b), delta=1e-6, msg=seed)
                self.assertAlmostEqual(r.value, float(objective), delta=1e-6, msg=seed)

    def test_agreement_with_the_interior_point_method_on_random_qps(self) -> None:
        """Five QPs: the two solvers agree within 5e-8 in x and nu."""
        for seed in range(5):
            problem = qp_problem(*random_qp(seed))
            ip = minimize_interior_point(problem, (2.0, -3.0, 1.5))
            sq = minimize_sqp(problem, (2.0, -3.0, 1.5))
            self.assertEqual((ip.status, sq.status), ("converged", "converged"))
            for a, b in zip(sq.x, ip.x, strict=True):
                self.assertAlmostEqual(a, b, delta=5e-8, msg=seed)
            for a, b in zip(
                sq.inequality_multipliers, ip.inequality_multipliers, strict=True
            ):
                self.assertAlmostEqual(a, b, delta=5e-8, msg=seed)

    def test_nonconvex_problems_from_seeded_starts(self) -> None:
        """X y = 1: every seeded start reaches (1, 1) or (-1, -1) with lambda = -2."""
        rng = random.Random(1)
        for _ in range(8):
            start = (rng.uniform(-6.0, 6.0), rng.uniform(-6.0, 6.0))
            for hessian in ("bfgs", "exact"):
                r = minimize_sqp(hyperbola(), start, hessian=hessian)
                self.assertEqual(r.status, "converged", (start, hessian))
                self.assertAlmostEqual(abs(r.x[0]), 1.0, delta=1e-6)
                self.assertAlmostEqual(r.x[0], r.x[1], delta=1e-6)
                self.assertAlmostEqual(r.equality_multipliers[0], -2.0, delta=1e-6)
        # The linear objective on the disc from far outside: x = (1, 2)/sqrt 5.
        root = math.sqrt(5.0)
        disc = NonlinearProblem(
            2,
            lambda x: -x[0] - 2.0 * x[1],
            lambda x: (-1.0, -2.0),
            hessian=lambda x: ((0.0, 0.0), (0.0, 0.0)),
            inequality=ConstraintBlock(
                "inequality",
                1,
                lambda x: (x[0] ** 2 + x[1] ** 2 - 1.0,),
                jacobian=lambda x: ((2.0 * x[0], 2.0 * x[1]),),
                hessian=lambda x, w: ((2.0 * w[0], 0.0), (0.0, 2.0 * w[0])),
            ),
        )
        for start in ((10.0, 10.0), (30.0, -20.0), (-5.0, 8.0), (3.0, 0.0)):
            for hessian in ("bfgs", "exact"):
                r = minimize_sqp(disc, start, hessian=hessian)
                self.assertEqual(r.status, "converged", (start, hessian))
                self.assertAlmostEqual(r.x[0], 1.0 / root, delta=1e-6)
                self.assertAlmostEqual(r.x[1], 2.0 / root, delta=1e-6)
                self.assertAlmostEqual(
                    r.inequality_multipliers[0], root / 2.0, delta=1e-6
                )


class ElasticAndShiftTests(unittest.TestCase):
    """Inconsistent linearization (elastic mode) and a nonconvex Hessian (shift)."""

    def test_inconsistent_linearization_at_a_feasible_problem_recovers(self) -> None:
        """Start x = 0: Jc = 0, c = -1, so the QP is infeasible; the NLP is not."""
        problem = inconsistent_start()
        # The data of the start, independently: Jc(0) = 2 * 0 = 0, c(0) = -1.
        self.assertEqual((2 * 0, 0**2 - 1), (0, -1))
        for hessian in ("bfgs", "exact"):
            r = minimize_sqp(problem, (0.0,), hessian=hessian)
            self.assertEqual(r.status, "converged", hessian)
            self.assertAlmostEqual(r.x[0], 1.0, delta=1e-8)
            self.assertAlmostEqual(r.equality_multipliers[0], 1.0, delta=1e-8)
            self.assertGreaterEqual(r.elastic_iterations, 1)
            self.assertEqual(r.elastic_phases[0][0], 1)
            statuses = dict(r.qp_statuses)
            self.assertTrue(
                statuses.get("infeasible_certified", 0)
                + statuses.get("suspected_infeasible", 0)
                >= 1
            )
            first = r.history[0]
            self.assertTrue(first.elastic)
            self.assertGreaterEqual(first.elastic_penalty, 10.0)
            self.assertGreaterEqual(r.final_penalty, first.elastic_penalty)
            exact_kkt_ok(
                r, (2 * (r.x[0] - 2),), ((2 * r.x[0],),), (r.x[0] ** 2 - 1,), (), ()
            )
            self.assertEqual(
                [rec.elastic for rec in r.history[: r.elastic_phases[0][1]]],
                [True] * r.elastic_phases[0][1],
            )

    def test_nonconvex_lagrangian_hessian_gets_a_recorded_shift(self) -> None:
        """Minimize -x^2 on [-1, 2]: Hessian -2, shifted; x = 2, nu_up = 4."""
        problem = NonlinearProblem(
            1,
            lambda x: -(x[0] ** 2),
            lambda x: (-2.0 * x[0],),
            hessian=lambda x: ((-2.0,),),
            lower=(-1.0,),
            upper=(2.0,),
        )
        r = minimize_sqp(problem, (0.5,), hessian="exact")
        self.assertEqual(r.status, "converged")
        self.assertAlmostEqual(r.x[0], 2.0, delta=1e-8)
        self.assertAlmostEqual(r.upper_multipliers[0], 4.0, delta=1e-8)
        self.assertEqual(r.hessian_kind, "exact")
        self.assertGreater(r.max_hessian_shift, 0.0)
        self.assertTrue(r.hessian_shifts)
        self.assertEqual(r.hessian_shifts[0][0], 1)
        self.assertTrue(any(rec.hessian_shift > 0 for rec in r.history))
        self.assertIn("CONVEXIFIED", r.message)
        # The matrix of the subproblem is -2 + shift, not the exact Hessian -2.
        self.assertGreater(r.last_hessian[0][0], 0.0)
        self.assertEqual(r.diagnostics.regularization_events, len(r.hessian_shifts))
        # The shift is not in the residual: the KKT point of the ORIGINAL problem.
        check = nlp_kkt_residual(
            problem, r.x, (), (), r.lower_multipliers, r.upper_multipliers
        )
        self.assertLessEqual(check.max_unscaled, TOL)
        # The damped BFGS route has positive definite matrices and no shift.
        b = minimize_sqp(problem, (0.5,))
        self.assertEqual(b.status, "converged")
        self.assertEqual(b.hessian_shifts, ())
        self.assertEqual(b.hessian_kind, "damped_bfgs")

    def test_indefinite_hessian_of_the_lagrangian_with_a_constraint(self) -> None:
        """MI-26 with exact Hessians: 2 + 2 lambda is negative for lambda < -1."""
        found = False
        for x0 in (0.5, 2.0, -0.5, -3.0):
            r = minimize_sqp(mi26(), (x0,), hessian="exact")
            self.assertEqual(r.status, "converged")
            found = found or r.max_hessian_shift > 0.0
        self.assertTrue(found)


class MaratosTests(unittest.TestCase):
    """The Maratos problem: the second-order correction removes rejected steps."""

    def test_solution_in_exact_arithmetic(self) -> None:
        """(1, 0), lambda = -3/2 satisfy the KKT conditions exactly."""
        x, y, lam = F(1), F(0), F(-3, 2)
        self.assertEqual((4 * x - 1 + lam * 2 * x, 4 * y + lam * 2 * y), (0, 0))
        self.assertEqual(x * x + y * y - 1, 0)

    def test_correction_reduces_rejected_steps(self) -> None:
        """Four starts on the circle: fewer rejected trials and steps with SOC."""
        total_with = total_without = 0
        for hessian in ("bfgs", "exact"):
            for angle in (0.3, 0.8):
                start = (math.cos(angle), math.sin(angle))
                on = minimize_sqp(maratos(), start, hessian=hessian)
                off = minimize_sqp(
                    maratos(), start, hessian=hessian, second_order_correction=False
                )
                for r in (on, off):
                    self.assertEqual(r.status, "converged", (hessian, angle))
                    self.assertAlmostEqual(r.x[0], 1.0, delta=1e-8)
                    self.assertAlmostEqual(r.x[1], 0.0, delta=1e-8)
                    self.assertAlmostEqual(r.equality_multipliers[0], -1.5, delta=1e-8)
                self.assertEqual(off.second_order_tried, 0)
                self.assertGreaterEqual(on.second_order_accepted, 1)
                self.assertLessEqual(on.second_order_accepted, on.second_order_tried)
                self.assertLessEqual(on.accepted_steps, off.accepted_steps)
                self.assertLess(on.rejected_steps, off.rejected_steps)
                total_with += on.accepted_steps
                total_without += off.accepted_steps
        self.assertLess(total_with, total_without)


class QuasiNewtonTests(unittest.TestCase):
    """The damped BFGS update and the sign of the multipliers inside it."""

    @staticmethod
    def reference_update(b, s, y):
        """Independent damped BFGS in Fraction arithmetic."""
        n = len(s)
        bs = [sum(b[i][j] * s[j] for j in range(n)) for i in range(n)]
        sbs = sum(s[i] * bs[i] for i in range(n))
        sy = sum(s[i] * y[i] for i in range(n))
        theta = F(1) if sy >= F(1, 5) * sbs else F(4, 5) * sbs / (sbs - sy)
        r = [theta * y[i] + (1 - theta) * bs[i] for i in range(n)]
        sr = sum(s[i] * r[i] for i in range(n))
        new = [
            [b[i][j] - bs[i] * bs[j] / sbs + r[i] * r[j] / sr for j in range(n)]
            for i in range(n)
        ]
        return new, theta < 1, r

    def test_damped_update_against_the_fraction_formula(self) -> None:
        """Damped and undamped cases; positive definiteness; B+ s = r."""
        rng = random.Random(7)
        saw = {True: 0, False: 0}
        for _ in range(60):
            n = 3
            a = [[rng.randint(-3, 3) for _ in range(n)] for _ in range(n)]
            b = [
                [
                    sum(a[k][i] * a[k][j] for k in range(n)) + (2 if i == j else 0)
                    for j in range(n)
                ]
                for i in range(n)
            ]
            s = [rng.randint(-4, 4) for _ in range(n)]
            if not any(s):
                continue
            y = [rng.randint(-6, 6) for _ in range(n)]
            if _ % 2:  # a secant pair near B s: the undamped branch
                y = [
                    sum(b[i][j] * s[j] for j in range(n)) + rng.randint(-1, 1)
                    for i in range(n)
                ]
            ref, damped, r = self.reference_update(
                [[F(v) for v in row] for row in b], [F(v) for v in s], [F(v) for v in y]
            )
            new, got_damped, skipped = _bfgs_update(
                tuple(tuple(float(v) for v in row) for row in b),
                tuple(float(v) for v in s),
                tuple(float(v) for v in y),
            )
            self.assertFalse(skipped)
            self.assertEqual(got_damped, damped)
            saw[damped] += 1
            for i in range(n):
                for j in range(n):
                    self.assertAlmostEqual(new[i][j], float(ref[i][j]), delta=1e-9)
            # Secant-type identity of the damped pair: B+ s = r (exact).
            for i in range(n):
                self.assertEqual(sum(ref[i][j] * s[j] for j in range(n)), r[i])
            # Leading principal minors of the reference are positive.
            for k in range(1, n + 1):
                self.assertGreater(_det([row[:k] for row in ref[:k]]), 0)
        self.assertGreater(saw[True], 3)
        self.assertGreater(saw[False], 3)

    def test_bfgs_matrix_learns_the_lagrangian_hessian_not_the_objective_one(
        self,
    ) -> None:
        """MI-25: ``y = (2 + 2 nu) s`` along the explored direction, so B_11 -> 4.

        The Hessian of the Lagrangian there is 2 I + 2 nu I = 4 I (oracle); the
        objective alone has 2 I. A multiplier sign error in ``y`` gives
        ``(2 - 2 nu) s`` and a value near zero.
        """
        o = oracles.mi_25()
        target = float(o["lagrangian_hessian"][0][0])
        for start in ((0.0, 0.5), (3.0, 3.0)):
            r = minimize_sqp(mi25(), start)
            self.assertEqual(r.status, "converged")
            self.assertAlmostEqual(r.last_hessian[0][0], target, delta=1e-3)
            self.assertGreaterEqual(r.bfgs_updates, 3)
            self.assertEqual(r.bfgs_skipped, 0)

    def test_merit_model_and_records_are_consistent(self) -> None:
        """Every accepted step with a step satisfies the Armijo test on its record.

        ``merit = f + rho theta`` is recomputed here from the record's own
        objective and infeasibility; the recorded slope is negative for every
        step; the accepted merit decreased by the Armijo amount.
        """
        for problem, start in (
            (mi25(), (3.0, 3.0)),
            (hyperbola(), (4.0, -3.0)),
            (qp_problem(*random_qp(1)), (2.0, -3.0, 1.5)),
            (maratos(), (math.cos(0.8), math.sin(0.8))),
        ):
            r = minimize_sqp(problem, start)
            self.assertEqual(r.status, "converged")
            steps = [rec for rec in r.history if rec.accepted and rec.trials > 0]
            self.assertTrue(steps)
            for rec in steps:
                self.assertAlmostEqual(
                    rec.merit,
                    rec.objective + rec.penalty * rec.infeasibility,
                    delta=1e-9 * (1 + abs(rec.merit)),
                )
                self.assertLess(rec.merit_slope, 1e-9)
                self.assertLessEqual(
                    rec.merit_trial,
                    rec.merit
                    + 1e-4 * rec.step_length * min(rec.merit_slope, 0.0)
                    + 1e-9 * (1 + abs(rec.merit)),
                )
            # The first iteration from an infeasible start strictly decreases phi.
            self.assertLess(steps[0].merit_trial, steps[0].merit)
            # The penalty never decreases and its history is consistent.
            rhos = [rho for _, rho in r.penalty_history]
            self.assertEqual(rhos, sorted(rhos))
            self.assertEqual(r.final_penalty, rhos[-1])


def _det(m) -> Fraction:
    """Return the exact determinant of a small Fraction matrix (Laplace)."""
    n = len(m)
    if n == 1:
        return m[0][0]
    return sum(
        ((-1) ** j) * m[0][j] * _det([row[:j] + row[j + 1 :] for row in m[1:]])
        for j in range(n)
    )


class FailureSemanticsTests(unittest.TestCase):
    """Failure is never success; the last valid state is kept."""

    def test_iteration_limit_is_not_success(self) -> None:
        """One iteration from a far start: max_iterations, converged False."""
        r = minimize_sqp(mi25(), (3.0, 3.0), max_iterations=1)
        self.assertEqual(
            (r.status, r.stop_reason), ("max_iterations", "max_iterations")
        )
        self.assertFalse(r.converged)
        self.assertGreater(r.kkt.max_unscaled, TOL)

    def test_a_small_step_alone_is_not_convergence(self) -> None:
        """x^2 + 1 <= 0: the steps shrink to 1e-6 while the KKT residual stays."""
        problem = NonlinearProblem(
            1,
            lambda x: x[0],
            lambda x: (1.0,),
            hessian=lambda x: ((0.0,),),
            inequality=ConstraintBlock(
                "inequality",
                1,
                lambda x: (x[0] ** 2 + 1.0,),
                jacobian=lambda x: ((2.0 * x[0],),),
                hessian=lambda x, w: ((2.0 * w[0],),),
            ),
        )
        r = minimize_sqp(problem, (1.0,))
        self.assertFalse(r.converged)
        self.assertLess(abs(r.x[0]), 1e-4)
        self.assertGreater(r.kkt.max_unscaled, 0.5)
        accepted = [
            rec.step_norm * rec.step_length for rec in r.history if rec.accepted
        ]
        self.assertGreater(len(accepted), 3)
        self.assertLess(accepted[-1], 1e-3)
        self.assertEqual(r.status, "suspected_infeasible")

    def test_budget_exhausted_keeps_the_last_valid_state(self) -> None:
        """A budget of 25 evaluations: the returned point is a finite valid state."""
        problem = mi25()
        limited = NonlinearProblem(
            problem.dimension,
            problem.objective,
            problem.gradient,
            hessian=problem.hessian,
            inequality=problem.inequality,
            max_evaluations=25,
        )
        r = minimize_sqp(limited, (3.0, 3.0))
        self.assertEqual((r.status, r.stop_reason), ("budget_exhausted", "budget"))
        self.assertFalse(r.converged)
        self.assertLessEqual(r.counts.total, 25)
        self.assertTrue(all(math.isfinite(v) for v in r.x))
        # The returned value is the objective of the returned point.
        x, y = r.x
        self.assertAlmostEqual(r.value, (x - 2) ** 2 + y**2, delta=1e-12)

    def test_start_outside_the_domain_and_unsupported_requests(self) -> None:
        """Nonfinite start, missing or asymmetric exact Hessian, wrong derivative."""
        r = minimize_sqp(mi29(), (-1.0,))
        self.assertEqual((r.status, r.converged), ("nonfinite", False))
        self.assertEqual(r.x, (-1.0,))
        self.assertTrue(math.isnan(r.value))
        no_hessian = NonlinearProblem(1, lambda x: x[0] ** 2, lambda x: (2.0 * x[0],))
        u = minimize_sqp(no_hessian, (1.0,), hessian="exact")
        self.assertEqual(u.status, "unsupported")
        self.assertIn("no approximation", u.message)
        # BFGS needs no Hessian callback and solves it.
        ok = minimize_sqp(no_hessian, (1.0,))
        self.assertEqual(ok.status, "converged")
        self.assertAlmostEqual(ok.x[0], 0.0, delta=1e-7)
        asym = NonlinearProblem(
            2,
            lambda x: x[0] ** 2 + x[1] ** 2,
            lambda x: (2.0 * x[0], 2.0 * x[1]),
            hessian=lambda x: ((2.0, 1.0), (0.0, 2.0)),
        )
        a = minimize_sqp(asym, (1.0, 1.0), hessian="exact")
        self.assertEqual(a.status, "invalid_structure")
        wrong = NonlinearProblem(
            1,
            lambda x: x[0] ** 2,
            lambda x: (3.0 * x[0],),
            hessian=lambda x: ((2.0,),),
        )
        d = minimize_sqp(wrong, (1.0,), check_derivatives=True)
        self.assertEqual(d.status, "invalid_structure")

    def test_wrong_sign_of_the_problem_is_not_hidden(self) -> None:
        """A constraint declared with the opposite sign gives the other problem.

        ``min (x - 2)^2`` with ``1 - x <= 0`` (that is ``x >= 1``) has the
        unconstrained minimizer ``x = 2`` and ``nu = 0``; the solver does not
        turn it into the MI-23 answer.
        """
        flipped = NonlinearProblem(
            1,
            lambda x: (x[0] - 2.0) ** 2,
            lambda x: (2.0 * (x[0] - 2.0),),
            hessian=lambda x: ((2.0,),),
            inequality=ConstraintBlock(
                "inequality",
                1,
                lambda x: (1.0 - x[0],),
                jacobian=lambda x: ((-1.0,),),
                hessian=zero_hessian(1),
            ),
        )
        r = minimize_sqp(flipped, (0.0,))
        self.assertEqual(r.status, "converged")
        self.assertAlmostEqual(r.x[0], 2.0, delta=1e-8)
        self.assertAlmostEqual(r.inequality_multipliers[0], 0.0, delta=1e-8)

    def test_determinism_and_argument_validation(self) -> None:
        """Two runs give identical records; invalid arguments are refused."""
        a = minimize_sqp(mi25(), (0.0, 0.5))
        b = minimize_sqp(mi25(), (0.0, 0.5))
        self.assertEqual(repr(a), repr(b))
        with self.assertRaises(ValueError):
            minimize_sqp(mi25(), (0.0, 0.5), hessian="newton")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            minimize_sqp(mi25(), (0.0, 0.5), tolerance=0.0)
        with self.assertRaises(ValueError):
            minimize_sqp(mi25(), (0.0,))
        with self.assertRaises(ValueError):
            minimize_sqp(mi25(), (0.0, 0.5), inequality_multipliers0=(-1.0,))
        with self.assertRaises(TypeError):
            minimize_sqp(mi25(), (0.0, 0.5), max_iterations=1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            minimize_sqp(mi25(), (0.0, 0.5), kkt_residual="other")  # type: ignore[arg-type]

    def test_result_record_conventions(self) -> None:
        """Counts and bookkeeping of the record are consistent."""
        r = minimize_sqp(mi25(), (3.0, 3.0))
        self.assertEqual(r.method, "sqp")
        self.assertEqual(r.iterations, r.accepted_steps)
        self.assertEqual(r.evaluations, r.counts.total)
        self.assertEqual(r.accepted_steps, sum(1 for rec in r.history if rec.accepted))
        self.assertEqual(sum(n for _, n in r.qp_statuses), r.qp_solves)
        self.assertGreaterEqual(r.qp_iterations, r.qp_solves)
        self.assertEqual(r.hessian_kind, "damped_bfgs")
        # The record reproduces the KKT residual from fresh evaluations.
        fresh = nlp_kkt_residual(
            mi25(),
            r.x,
            (),
            r.inequality_multipliers,
            r.lower_multipliers,
            r.upper_multipliers,
        )
        self.assertEqual(fresh.max_unscaled, r.kkt.max_unscaled)
        self.assertEqual(r.diagnostics.derivative_claim, "none")
        # The scaled option decides on the scaled measure (same fixture).
        s = minimize_sqp(mi25(), (3.0, 3.0), kkt_residual="scaled")
        self.assertEqual(s.status, "converged")
        self.assertLessEqual(s.kkt.max_scaled, TOL)


def circle_sum() -> NonlinearProblem:
    """Min x1 + x2 subject to x1^2 + x2^2 = 2: (-1, -1), lambda = 1/2.

    ``1 + 2 lambda x = 0`` at ``x = -1`` gives ``lambda = 1/2``.
    """
    return NonlinearProblem(
        2,
        lambda x: x[0] + x[1],
        lambda x: (1.0, 1.0),
        hessian=lambda x: ((0.0, 0.0), (0.0, 0.0)),
        equality=ConstraintBlock(
            "equality",
            1,
            lambda x: (x[0] ** 2 + x[1] ** 2 - 2.0,),
            jacobian=lambda x: ((2.0 * x[0], 2.0 * x[1]),),
            hessian=lambda x, w: ((2.0 * w[0], 0.0), (0.0, 2.0 * w[0])),
        ),
    )


def linear_on_parabola() -> NonlinearProblem:
    """Min x subject to x^2 - 1 = 0: x = -1, lambda = 1/2 (1 + 2 lambda x = 0)."""
    return NonlinearProblem(
        1,
        lambda x: x[0],
        lambda x: (1.0,),
        hessian=lambda x: ((0.0,),),
        equality=ConstraintBlock(
            "equality",
            1,
            lambda x: (x[0] ** 2 - 1.0,),
            jacobian=lambda x: ((2.0 * x[0],),),
            hessian=lambda x, w: ((2.0 * w[0],),),
        ),
    )


class ReviewFixTests(unittest.TestCase):
    """Elastic QP with a singular Hessian, BFGS guard, labels, hand-computed step."""

    def test_elastic_qp_with_a_singular_exact_hessian_is_regularized(self) -> None:
        """x0 = 0: W = 0 and the linearization is inconsistent; not suspected.

        ``min p + rho_e (u + v)`` with ``-u + v = 1`` is unbounded (the
        direction ``d = -1`` has ``B d = 0``, ``Jc d = 0`` and a negative slope);
        the retry with a recorded shift gives a step and the run converges to
        the solution ``x = -1``, ``lambda = 1/2`` of the FEASIBLE problem.
        """
        r = minimize_sqp(linear_on_parabola(), (0.0,), hessian="exact")
        self.assertEqual(r.status, "converged")
        self.assertAlmostEqual(r.x[0], -1.0, delta=1e-7)
        self.assertAlmostEqual(r.equality_multipliers[0], 0.5, delta=1e-7)
        statuses = dict(r.qp_statuses)
        self.assertGreaterEqual(statuses.get("unbounded_certified", 0), 1)
        self.assertEqual(r.qp_regularization_shifts[0][0], 1)
        self.assertGreater(r.qp_regularization_shifts[0][1], 0.0)
        self.assertEqual(r.history[0].qp_shift, r.qp_regularization_shifts[0][1])
        self.assertTrue(r.history[0].elastic)
        self.assertIn("regularization shift", r.message)
        exact_kkt_ok(
            r,
            (1.0,),
            ((2 * r.x[0],),),
            (r.x[0] ** 2 - 1,),
            (),
            (),
        )
        b = minimize_sqp(linear_on_parabola(), (0.0,))
        self.assertEqual(b.status, "converged")
        self.assertEqual(b.qp_regularization_shifts, ())

    def test_bfgs_matrix_guard_resets_a_degenerate_matrix(self) -> None:
        """The reviewer's case: damped updates with s'y < 0 drive lambda_min to 0.

        Without the guard the run ends in ``max_iterations`` after about 180
        recorded shifts; with it the matrix is reset, the reset is counted,
        and the run converges to (-1, -1), lambda = 1/2. The constant 3 keeps
        the objective above one, so the run stays in the unit of the case.
        """
        problem = dataclasses.replace(
            circle_sum(), objective=lambda x: x[0] + x[1] + 3.0
        )
        r = minimize_sqp(problem, (-0.2, -0.1))
        self.assertEqual(r.status, "converged")
        self.assertGreaterEqual(r.bfgs_guard_resets, 1)
        self.assertEqual(r.hessian_shifts, ())
        self.assertLessEqual(len(r.qp_regularization_shifts), 3)
        self.assertAlmostEqual(r.x[0], -1.0, delta=1e-6)
        self.assertAlmostEqual(r.x[1], -1.0, delta=1e-6)
        self.assertAlmostEqual(r.equality_multipliers[0], 0.5, delta=1e-6)
        self.assertTrue(_is_positive_definite(r.last_hessian))
        self.assertFalse(_is_positive_definite(((1.0, 1.0), (1.0, 1.0))))
        self.assertFalse(_is_positive_definite(((1.0, 0.0), (0.0, -1.0))))
        self.assertTrue(_is_positive_definite(((2.0, 1.0), (1.0, 2.0))))

    def test_recovery_shifts_are_not_called_convexification(self) -> None:
        """A positive semidefinite exact Hessian (W = 0) with an unbounded QP."""
        r = minimize_sqp(circle_sum(), (-0.2, -0.1), hessian="exact")
        self.assertEqual(r.status, "converged")
        self.assertEqual(r.hessian_shifts, ())
        self.assertEqual(r.max_hessian_shift, 0.0)
        self.assertGreaterEqual(len(r.qp_regularization_shifts), 1)
        self.assertNotIn("CONVEXIFIED", r.message)
        self.assertIn("regularization shift", r.message)
        self.assertTrue(all(rec.hessian_shift == 0.0 for rec in r.history))
        self.assertTrue(any(rec.qp_shift > 0.0 for rec in r.history))

    def test_one_step_against_hand_computed_slope_penalty_and_correction(self) -> None:
        """Min (x-3)^2 + (y-2)^2, x^2 + y^2 <= 5, x <= 3/2, from (1, 1), exact W.

        By hand: f = 5, grad = (-4, -2), g = -3 and x - 3/2 = -1/2 inactive, W
        = 2 I (nu = 0). The QP step is p = (1/2, 1) with the bound active:
        stationarity in x, -4 + 2 (1/2) + nu_up = 0, gives nu_up = 3; the
        slope is grad'p = -2 - 2 = -4; theta = theta_lin = 0; the penalty is
        rho = 1.1 * 3 = 3.3; phi0 = 5. The full step (3/2, 2) has g = 5/4 > 0
        and phi = 9/4 + 3.3 * 5/4 = 6.375 > 5, so it is rejected. The
        correction asks Jg d <= Jg p - g(x + p) = (1 + 2) - 5/4 = 7/4 for the
        row (1, 2) and d_x <= 3/2; its solution d = (1/2, 3/8) lies on both
        rows, and phi = 9/4 + (5/8)^2 = 2.640625 (g = 1.5^2 + 1.375^2 - 5 < 0).
        """
        problem = NonlinearProblem(
            2,
            lambda x: (x[0] - 3.0) ** 2 + (x[1] - 2.0) ** 2,
            lambda x: (2.0 * (x[0] - 3.0), 2.0 * (x[1] - 2.0)),
            hessian=lambda x: ((2.0, 0.0), (0.0, 2.0)),
            inequality=ConstraintBlock(
                "inequality",
                1,
                lambda x: (x[0] ** 2 + x[1] ** 2 - 5.0,),
                jacobian=lambda x: ((2.0 * x[0], 2.0 * x[1]),),
                hessian=lambda x, w: ((2.0 * w[0], 0.0), (0.0, 2.0 * w[0])),
            ),
            upper=(1.5, math.inf),
        )
        r = minimize_sqp(problem, (1.0, 1.0), hessian="exact", max_iterations=1)
        rec = r.history[0]
        self.assertAlmostEqual(rec.merit, 5.0, delta=1e-12)
        self.assertAlmostEqual(rec.merit_slope, -4.0, delta=1e-9)
        self.assertAlmostEqual(rec.penalty, 3.3, delta=1e-9)
        self.assertAlmostEqual(rec.step_norm, 1.0, delta=1e-9)
        self.assertTrue(rec.second_order)
        self.assertAlmostEqual(rec.merit_trial, 2.640625, delta=1e-9)
        self.assertEqual(r.rejected_steps, 1)
        self.assertAlmostEqual(r.x[0], 1.5, delta=1e-9)
        self.assertAlmostEqual(r.x[1], 1.375, delta=1e-9)
        # The merit of the rejected full step, independently: 6.375 > 5 - 4e-4.
        self.assertGreater((1.5 - 3) ** 2 + 0.0 + 3.3 * (1.5**2 + 2**2 - 5), 5.0)

    def test_violation_stationary_but_not_minimal_keeps_the_original_status(
        self,
    ) -> None:
        """A failed QP is a breakdown; the label is kept and said."""
        real = __import__(
            "uncertis.numerics.optimize.constrained.sqp", fromlist=["x"]
        ).solve_convex_qp

        def failing(*args, **kwargs):
            return dataclasses.replace(
                real(*args, **kwargs), status="breakdown", x=None, converged=False
            )

        with mock.patch(
            "uncertis.numerics.optimize.constrained.sqp.solve_convex_qp", failing
        ):
            r = minimize_sqp(mi25(), (3.0, 3.0))
        self.assertEqual(r.status, "breakdown")
        self.assertFalse(r.converged)
        self.assertEqual(r.stop_reason, "breakdown")
        self.assertIn("could not be solved", r.message)
        self.assertEqual(r.x, (3.0, 3.0))
        self.assertEqual(r.history[0].qp_status, "breakdown")

    def test_suspected_infeasible_names_the_evidence_and_the_original_status(
        self,
    ) -> None:
        """x^2 + 1 <= 0: the original status stays in the message."""
        problem = NonlinearProblem(
            1,
            lambda x: x[0],
            lambda x: (1.0,),
            hessian=lambda x: ((0.0,),),
            inequality=ConstraintBlock(
                "inequality",
                1,
                lambda x: (x[0] ** 2 + 1.0,),
                jacobian=lambda x: ((2.0 * x[0],),),
                hessian=lambda x, w: ((2.0 * w[0],),),
            ),
        )
        r = minimize_sqp(problem, (1.0,))
        self.assertEqual(r.status, "suspected_infeasible")
        self.assertIn("no probed direction decreases it", r.message)
        self.assertIn("not a proof", r.message)
        # Original statuses are named (stagnation or max_iterations).
        self.assertTrue(
            r.message.startswith(("stagnation", "max_iterations", "breakdown"))
        )

    def test_option_validation(self) -> None:
        """activity_tolerance and licq_tolerance are validated."""
        for name in ("activity_tolerance", "licq_tolerance"):
            for bad in (-1.0, math.nan, 0.0, math.inf):
                with self.assertRaises(ValueError, msg=(name, bad)):
                    minimize_sqp(mi25(), (0.0, 0.5), **{name: bad})


if __name__ == "__main__":
    unittest.main()
