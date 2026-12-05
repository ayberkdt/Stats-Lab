"""Tests of integrated case B2, the constrained design of a serial elastic bar.

Reference values come from routes written here: the KKT point by enumeration of
the active sets in exact ``fractions.Fraction`` arithmetic (stationarity solved
per candidate set, no ordering rule, no module import), hand-derived values for
the named cases, exact optimality by sampling feasible designs, the series-bar
displacements ``u_i = F sum_(e <= i) h_e / (E_e a_e)``, and, for the scenario
study, a rewrite of the flexibility sampler, the scenario compliance and the
conditional value-at-risk (tail mean with a split atom). The stored result file
of ``benchmarks/case_b2_elastic_bar.py`` is checked for its layout and
recomputed from its own rows; no test asserts the outcome of the scenario
comparison, which is a result of the study.

References:
    [EQ-LINALG-SPARSE-004], [EQ-OPT-NLP-001], [EQ-OPT-NLP-002],
    [EQ-OPT-QP-002], [EQ-RISK-CVAROPT-001].

"""

from __future__ import annotations

import json
import math
import random
import sys
import unittest
from fractions import Fraction as Q
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from linalg_helpers import no_dense_guard  # noqa: E402

from benchmarks import case_b2_elastic_bar as bench  # noqa: E402
from uncertis.foundations import RandomStream  # noqa: E402

STORED = ROOT / "benchmarks" / "results" / "case_b2_elastic_bar.json"


def _isqrt_exact(value: Q) -> Q:
    """Return the rational square root of a rational square, or raise."""
    top, bottom = math.isqrt(value.numerator), math.isqrt(value.denominator)
    if top * top != value.numerator or bottom * bottom != value.denominator:
        raise ValueError("not a rational square")
    return Q(top, bottom)


def enumerate_kkt(h, modulus, force, a_min, volume):
    """Return every KKT point found by enumerating the bounded sets.

    For a bounded set ``B`` (not all elements) the volume row is active, the free
    areas are ``a_i = F / sqrt(nu E_i)`` and the volume equation fixes
    ``sqrt(nu)``; the point is kept if the free areas are at least ``a_min`` and
    the lower-bound multipliers are nonnegative. Returns ``(a, nu, mu)`` triples.
    """
    n = len(h)
    found = []
    for size in range(n):
        for bounded in combinations(range(n), size):
            free = [i for i in range(n) if i not in bounded]
            room = volume - a_min * sum(h[i] for i in bounded)
            if room <= 0:
                continue
            root = [_isqrt_exact(modulus[i]) for i in range(n)]
            sqrt_nu = force * sum(h[i] / root[i] for i in free) / room
            nu = sqrt_nu * sqrt_nu
            areas = [a_min] * n
            for i in free:
                areas[i] = force / (sqrt_nu * root[i])
            mu = [Q(0)] * n
            for i in bounded:
                mu[i] = h[i] * (nu - force * force / (modulus[i] * a_min * a_min))
            if all(areas[i] >= a_min for i in free) and all(m >= 0 for m in mu):
                found.append((tuple(areas), nu, tuple(mu)))
    return found


def compliance_exact(h, modulus, force, areas):
    """Return ``F^2 sum h_i / (E_i a_i)`` in exact arithmetic."""
    return (
        force
        * force
        * sum(hi / (ei * ai) for hi, ei, ai in zip(h, modulus, areas, strict=True))
    )


def case_by_name(name):
    """Return the deterministic case ``name`` of the benchmark."""
    return next(c for c in bench.deterministic_cases() if c["name"] == name)


class ExactSolutionTests(unittest.TestCase):
    """The closed-form KKT solution against enumeration and hand values."""

    def test_rational_sqrt_refuses_a_non_square(self):
        """A modulus that is not a rational square is refused, not rounded."""
        self.assertEqual(bench.rational_sqrt(Q(9, 4)), Q(3, 2))
        with self.assertRaises(ValueError):
            bench.rational_sqrt(Q(2))

    def test_uniform_for_equal_moduli(self):
        """Equal moduli give ``a_i = V / sum(h)`` and the Cauchy-Schwarz bound."""
        case = case_by_name("uniform")
        h, e, f, amin, v = (case[k] for k in ("h", "E", "F", "a_min", "V"))
        out = bench.water_filling(h, e, f, amin, v, bench.rational_sqrt)
        self.assertEqual(out["a"], [v / sum(h)] * 4)
        # Jensen / Cauchy-Schwarz: sum h/a >= (sum h)^2 / sum h a, so
        # C >= F^2 (sum h)^2 / (E V), with equality at the uniform design.
        bound = f * f * sum(h) ** 2 / (e[0] * v)
        self.assertEqual(out["compliance"], bound)
        self.assertEqual(out["bounded"], ())

    def test_nonuniform_free_design_by_hand(self):
        """Moduli 1, 4, 9, 16: ``s = 18/13`` and ``a = s / sqrt(E)``."""
        case = case_by_name("nonuniform")
        out = bench.water_filling(
            case["h"], case["E"], case["F"], case["a_min"], case["V"],
            bench.rational_sqrt,
        )  # fmt: skip
        self.assertEqual(out["a"], [Q(18, 13), Q(9, 13), Q(6, 13), Q(9, 26)])
        self.assertEqual(out["nu"], Q(169, 324))
        self.assertEqual(out["compliance"], Q(169, 108))
        self.assertEqual(out["bounded"], ())
        ratios = {a * s for a, s in zip(out["a"], (1, 2, 3, 4), strict=True)}
        self.assertEqual(ratios, {Q(18, 13)})

    def test_bounds_active_design_by_hand(self):
        """With ``a_min = 1/2`` the two stiffest elements sit at the bound."""
        case = case_by_name("bounds_active")
        out = bench.water_filling(
            case["h"], case["E"], case["F"], case["a_min"], case["V"],
            bench.rational_sqrt,
        )  # fmt: skip
        self.assertEqual(out["a"], [Q(6, 5), Q(3, 5), Q(1, 2), Q(1, 2)])
        self.assertEqual(out["nu"], Q(25, 36))
        self.assertEqual(out["mu"], [Q(0), Q(0), Q(1, 2), Q(4, 9)])
        self.assertEqual(out["bounded"], (2, 3))
        # The Cauchy-Schwarz bound is strict once a bound is active.
        bound = Q(169, 108)
        self.assertGreater(out["compliance"], bound)

    def test_weakly_active_bound_has_a_zero_multiplier(self):
        """``a_min = 9/26`` equals the free value of the stiffest element."""
        case = case_by_name("weakly_active")
        out = bench.water_filling(
            case["h"], case["E"], case["F"], case["a_min"], case["V"],
            bench.rational_sqrt,
        )  # fmt: skip
        self.assertEqual(out["a"], [Q(18, 13), Q(9, 13), Q(6, 13), Q(9, 26)])
        self.assertEqual(out["mu"], [Q(0)] * 4)
        self.assertEqual(out["a"][3], case["a_min"])
        # The Cauchy-Schwarz bound stays tight: a bound with a zero multiplier
        # does not make it strict.
        self.assertEqual(out["compliance"], Q(169, 108))

    def test_volume_within_rounding_of_saturation_does_not_raise(self):
        """V one ulp above ``a_min sum h`` gives the one-point design."""
        args = (
            [2.4574225079869345, 1.988148726190706],
            [8.16558757601674, 1.2579037111898002],
            1.0,
            0.5882436534584351,
        )
        volume = math.nextafter(args[3] * sum(args[0]), math.inf)
        out = bench.water_filling(*args, volume, math.sqrt)
        self.assertEqual(out["a"], [args[3]] * 2)
        self.assertIsNone(out["nu"])
        rng = random.Random(5)
        for _ in range(2000):
            n = rng.randint(1, 5)
            h = [0.1 + 3 * rng.random() for _ in range(n)]
            e = [0.1 + 9 * rng.random() for _ in range(n)]
            amin = 0.1 + rng.random()
            volume = math.nextafter(amin * sum(h), math.inf)
            out = bench.water_filling(h, e, 1.0, amin, volume, math.sqrt)
            for a in out["a"]:
                self.assertGreaterEqual(a, amin * (1 - 1e-9))
            used = sum(hi * ai for hi, ai in zip(h, out["a"], strict=True))
            self.assertLessEqual(used, volume * (1 + 1e-9))

    def test_no_slack_and_infeasible(self):
        """``a_min sum h = V`` fixes the design; ``>`` is refused."""
        slack = case_by_name("no_slack")
        out = bench.water_filling(
            slack["h"], slack["E"], slack["F"], slack["a_min"], slack["V"],
            bench.rational_sqrt,
        )  # fmt: skip
        self.assertEqual(out["a"], [slack["a_min"]] * 4)
        self.assertIsNone(out["nu"])
        bad = case_by_name("infeasible")
        with self.assertRaises(ValueError):
            bench.water_filling(
                bad["h"], bad["E"], bad["F"], bad["a_min"], bad["V"],
                bench.rational_sqrt,
            )  # fmt: skip

    def test_matches_enumeration_on_named_and_random_cases(self):
        """The closed form equals every KKT point found by enumeration."""
        rng = random.Random(7)
        cases = []
        for name in ("uniform", "nonuniform", "bounds_active", "weakly_active"):
            c = case_by_name(name)
            cases.append((c["h"], c["E"], c["F"], c["a_min"], c["V"]))
        for _ in range(300):
            n = rng.randint(2, 6)
            h = [Q(rng.randint(1, 6), rng.randint(1, 4)) for _ in range(n)]
            e = [Q(rng.randint(1, 5), rng.randint(1, 3)) ** 2 for _ in range(n)]
            force = Q(rng.randint(1, 4), rng.randint(1, 3))
            amin = Q(rng.randint(1, 8), 10)
            volume = amin * sum(h) * (1 + Q(rng.randint(1, 30), 10))
            cases.append((h, e, force, amin, volume))
        for h, e, force, amin, volume in cases:
            exact = bench.water_filling(h, e, force, amin, volume, bench.rational_sqrt)
            found = enumerate_kkt(h, e, force, amin, volume)
            self.assertTrue(found)
            for areas, nu, mu in found:
                self.assertEqual(list(areas), exact["a"])
                self.assertEqual(nu, exact["nu"])
                self.assertEqual(list(mu), exact["mu"])
            viol = bench.kkt_violations(
                h, e, force, amin, volume, exact["a"], exact["nu"], exact["mu"]
            )
            self.assertEqual(set(viol.values()), {Q(0)})

    def test_no_feasible_design_has_a_smaller_compliance(self):
        """Sampled feasible designs never beat the exact optimum (exact check)."""
        rng = random.Random(11)
        for name in ("uniform", "nonuniform", "bounds_active"):
            c = case_by_name(name)
            h, e, f, amin, v = (c[k] for k in ("h", "E", "F", "a_min", "V"))
            best = bench.water_filling(h, e, f, amin, v, bench.rational_sqrt)
            optimum = compliance_exact(h, e, f, best["a"])
            room = v - amin * sum(h)
            for _ in range(400):
                weights = [Q(rng.randint(0, 50)) for _ in h]
                if sum(weights) == 0:
                    continue
                share = rng.randint(1, 100)
                areas = [
                    amin + room * Q(share, 100) * w / (sum(weights) * hi)
                    for w, hi in zip(weights, h, strict=True)
                ]
                self.assertLessEqual(
                    sum(hi * a for hi, a in zip(h, areas, strict=True)), v
                )
                self.assertGreaterEqual(compliance_exact(h, e, f, areas), optimum)

    def test_float_arithmetic_gives_the_same_design(self):
        """The same routine in floats (used for the mean design) agrees."""
        c = case_by_name("bounds_active")
        exact = bench.water_filling(
            c["h"], c["E"], c["F"], c["a_min"], c["V"], bench.rational_sqrt
        )
        got = bench.water_filling(
            [float(x) for x in c["h"]], [float(x) for x in c["E"]], 1.0, 0.5, 3.0,
            math.sqrt,
        )  # fmt: skip
        for a, b in zip(got["a"], exact["a"], strict=True):
            self.assertAlmostEqual(a, float(b), places=14)
        self.assertAlmostEqual(got["nu"], float(exact["nu"]), places=14)


class InteriorPointTests(unittest.TestCase):
    """Interior-point and QP routes against the exact KKT point."""

    @classmethod
    def setUpClass(cls):
        """Solve the six cases once."""
        cls.solved = {
            c["name"]: bench.solve_deterministic_case(c)
            for c in bench.deterministic_cases()
        }

    def _check(self, name, x_tol, mult_tol):
        out = self.solved[name]
        ipm, exact = out["ipm"], out["exact"]
        self.assertEqual(ipm["status"], "converged")
        self.assertLessEqual(ipm["kkt"]["max_scaled"], 1e-8)
        for got, want in zip(ipm["x"], exact["a"], strict=True):
            self.assertAlmostEqual(got, float(Q(want)), delta=x_tol)
        self.assertAlmostEqual(
            ipm["volume_multiplier"], float(Q(exact["nu"])), delta=mult_tol
        )
        for got, want in zip(ipm["lower_multipliers"], exact["mu"], strict=True):
            self.assertAlmostEqual(got, float(Q(want)), delta=mult_tol)
        self.assertLessEqual(abs(ipm["objective_gap"]), 1e-7)
        return out

    def test_uniform_case(self):
        """No bound active, uniform design, volume multiplier ``F^2 E^-1 (H/V)^2``."""
        out = self._check("uniform", 1e-7, 1e-7)
        self.assertEqual(out["ipm"]["active_inequalities"], ["g[0]"])
        self.assertAlmostEqual(out["ipm"]["volume_multiplier"], 0.25, delta=1e-7)

    def test_nonuniform_case(self):
        """Areas follow ``1 / sqrt(E)``; only the volume row is active."""
        out = self._check("nonuniform", 1e-7, 1e-7)
        self.assertEqual(out["ipm"]["active_inequalities"], ["g[0]"])
        self.assertAlmostEqual(out["ipm"]["volume_multiplier"], 169 / 324, delta=1e-7)

    def test_bounds_active_case(self):
        """The active bounds, their multipliers and complementarity."""
        out = self._check("bounds_active", 1e-7, 1e-6)
        ipm = out["ipm"]
        self.assertEqual(
            sorted(ipm["active_inequalities"]), ["g[0]", "lower[2]", "lower[3]"]
        )
        self.assertEqual(ipm["weakly_active"], [])
        self.assertLessEqual(ipm["kkt"]["complementarity"], 1e-8)
        self.assertLessEqual(ipm["kkt"]["inequality_violation"], 1e-12)
        self.assertLessEqual(ipm["kkt"]["dual_sign_violation"], 1e-12)
        self.assertAlmostEqual(ipm["lower_multipliers"][2], 0.5, delta=1e-6)
        self.assertAlmostEqual(ipm["lower_multipliers"][3], 4 / 9, delta=1e-6)

    def test_weakly_active_case_is_flagged_and_less_accurate(self):
        """A zero multiplier at an active bound is reported as weakly active."""
        out = self._check("weakly_active", 3e-5, 1e-4)
        self.assertEqual(out["ipm"]["weakly_active"], ["lower[3]"])
        self.assertEqual(out["ipm"]["active_inequalities"], ["g[0]"])

    def test_no_slack_case_has_no_unique_multipliers(self):
        """One feasible point: the design is found, the diagnostics say LICQ fails."""
        out = self.solved["no_slack"]
        self.assertIsNone(out["exact"]["nu"])
        for value in out["ipm"]["x"]:
            self.assertAlmostEqual(value, 0.5, delta=1e-6)
        self.assertEqual(out["ipm"]["licq"], "fails")

    def test_infeasible_case_is_not_success(self):
        """``a_min sum h > V`` is refused with the affine certificate."""
        out = self.solved["infeasible"]
        self.assertFalse(out["exact"]["feasible"])
        self.assertNotEqual(out["ipm"]["status"], "converged")
        self.assertEqual(out["ipm"]["status"], "infeasible_certified")
        self.assertEqual(Q(out["certificate"]["margin"]), Q(5, 2))

    def test_qp_model_returns_the_zero_step_and_the_multipliers(self):
        """The SQP subproblem at the solution has step zero and the same multipliers."""
        for name, exact_nu in (("nonuniform", 169 / 324), ("bounds_active", 25 / 36)):
            qp = self.solved[name]["qp_model"]
            mu = self.solved[name]["exact"]["mu"]
            self.assertEqual(qp["at_exact"]["status"], "converged")
            self.assertLessEqual(qp["at_exact"]["step_norm_max"], 1e-12)
            self.assertAlmostEqual(
                qp["at_exact"]["volume_multiplier"], exact_nu, delta=1e-9
            )
            for got, want in zip(qp["at_exact"]["lower_multipliers"], mu, strict=True):
                self.assertAlmostEqual(got, float(Q(want)), delta=1e-9)
            self.assertEqual(qp["at_ipm"]["status"], "converged")
            self.assertLessEqual(qp["at_ipm"]["step_norm_max"], 1e-7)

    def test_convexity_certificate_is_stated(self):
        """The global certificate is claimed only where an exact KKT point exists."""
        self.assertIn(
            "global minimizer", self.solved["bounds_active"]["global_certificate"]
        )
        self.assertNotIn("global_certificate", self.solved["infeasible"])


def _series_displacements(h, modulus, force, areas):
    """Return ``u_i = F sum_(e <= i) h_e / (E_e a_e)`` in exact arithmetic."""
    out, acc = [], Q(0)
    for hi, ei, ai in zip(h, modulus, areas, strict=True):
        acc += force * hi / (ei * ai)
        out.append(acc)
    return out


class AssemblyTests(unittest.TestCase):
    """The sparse assembled bar against the direct formulas."""

    def test_displacements_equal_the_series_formula(self):
        """The solve of ``K u = f`` reproduces the exact element-by-element sum."""
        h = [Q(1), Q(1, 2), Q(2), Q(1), Q(3, 2), Q(1, 4)]
        e = [Q(1), Q(4), Q(9), Q(2), Q(3), Q(5)]
        a = [Q(1), Q(2), Q(1, 2), Q(4), Q(3, 2), Q(1, 3)]
        bar = bench.AssembledBar(
            [float(x) for x in h], [float(x) for x in e], 3.0, [float(x) for x in a]
        )
        want = _series_displacements(h, e, Q(3), a)
        for got, ref in zip(bar.u, want, strict=True):
            self.assertLess(abs(got - float(ref)) / float(ref), 1e-13)
        self.assertLess(
            abs(bar.compliance() - float(compliance_exact(h, e, Q(3), a)))
            / bar.compliance(),
            1e-13,
        )

    def test_gradient_and_hessian_products_on_a_small_bar(self):
        """Adjoint gradient and two-solve HVP equal the closed formulas."""
        rng = random.Random(3)
        n = 7
        h = [0.5 + rng.random() for _ in range(n)]
        e = [float(rng.choice((1, 4, 9))) for _ in range(n)]
        a = [0.5 + rng.random() for _ in range(n)]
        force = 1.7
        bar = bench.AssembledBar(h, e, force, a)
        grad = bar.gradient()
        for i in range(n):
            want = -(force**2) * h[i] / (e[i] * a[i] ** 2)
            self.assertLess(abs(grad[i] - want) / abs(want), 1e-12)
        v = [rng.uniform(-1, 1) for _ in range(n)]
        hv = bar.hessian_vector(v)
        for i in range(n):
            want = 2 * force**2 * h[i] / (e[i] * a[i] ** 3) * v[i]
            self.assertLess(abs(hv[i] - want), 1e-11 * (1 + abs(want)))
        self.assertEqual(bar.solves, 2)

    def test_hessian_vector_is_not_the_diagonal_shortcut(self):
        """A direction on one element does not leak into the others.

        The assembled product returns zero off the diagonal for a series bar
        (the flexibility matrix is diagonal in the element forces); this pins
        that property rather than assuming it.
        """
        n = 5
        bar = bench.AssembledBar([1.0] * n, [4.0] * n, 1.0, [1.0] * n)
        for k in range(n):
            v = [0.0] * n
            v[k] = 1.0
            hv = bar.hessian_vector(v)
            for i in range(n):
                if i != k:
                    self.assertLess(abs(hv[i]), 1e-13)
            self.assertAlmostEqual(hv[k], 2 * 1.0 / (4.0 * 1.0), places=13)

    def test_large_bar_under_the_dense_guard(self):
        """N = 2000 elements: assembled values equal the formulas, nothing dense."""
        with no_dense_guard() as record:
            out = bench.derivative_study(2000, RandomStream(5))
        self.assertEqual(record.refused, [])
        self.assertLess(out["compliance_relative_error"], 1e-8)
        self.assertLess(out["gradient_max_relative_error"], 1e-8)
        self.assertLess(out["hvp_max_relative_error"], 1e-8)
        self.assertEqual(out["fill_in"], 0)
        self.assertLess(out["nnz_factor"], 3 * 2000)
        self.assertEqual(out["solves"], 2)

    def test_callbacks_match_central_differences(self):
        """The gradient, volume Jacobian and Hessian callbacks pass the check."""
        out = bench.callback_check(RandomStream(9))
        self.assertTrue(out["ok"])
        self.assertLess(out["gradient_error"], 1e-6)
        self.assertLess(out["hessian_error"], 1e-6)


def _flexibility(stream, count, sigma):
    """Rewrite of the flexibility sampler: ``exp(-sigma z + sigma^2 / 2)``."""
    gen = stream.generator()
    rows = []
    for _ in range(count):
        row = []
        for s in sigma:
            z = gen.gauss(0.0, 1.0)
            row.append(math.exp(-s * z + s * s / 2.0))
        rows.append(row)
    return rows


def _losses(h, e, force, areas, flex):
    """Scenario compliances ``F^2 sum_i h_i phi_i / (E_i a_i)``."""
    return [
        sum(force**2 * h[i] * row[i] / (e[i] * areas[i]) for i in range(len(h)))
        for row in flex
    ]


def _cvar(values, alpha):
    """CVaR as the mean of the worst ``1 - alpha`` share (split atom)."""
    ordered = sorted(values, reverse=True)
    mass = 1.0 - alpha
    take = mass * len(ordered)
    whole = int(math.floor(take + 1e-12))
    total = sum(ordered[:whole])
    if whole < len(ordered):
        total += (take - whole) * ordered[whole]
    return total / take


class ScenarioStudyTests(unittest.TestCase):
    """The reduced scenario study: designs, evidence and independence."""

    @classmethod
    def setUpClass(cls):
        """Run the reduced study once."""
        cls.config = bench.study_config(smoke=True)
        cls.root = RandomStream(bench.ROOT_SEED)
        cls.study = bench.uncertainty_study(cls.config, cls.root)

    def test_all_replicates_converged_and_none_excluded(self):
        """Failures are counted, never dropped; here none occur."""
        self.assertEqual(self.study["excluded_replicates"], 0)
        self.assertEqual(self.study["converged_replicates"], self.config["replicates"])
        for row in self.study["replicates"]:
            self.assertEqual(row["cvar_ipm_status"], "converged")

    def test_designs_are_feasible_and_saturate_the_volume(self):
        """Every design respects the bound and uses the whole volume."""
        h, amin, v = self.config["h"], self.config["a_min"], self.config["V"]
        for row in self.study["replicates"]:
            for name, areas in row["areas"].items():
                self.assertGreaterEqual(min(areas), amin - 1e-9, name)
                used = sum(hi * a for hi, a in zip(h, areas, strict=True))
                self.assertAlmostEqual(used, v, delta=1e-6, msg=name)

    def test_deterministic_design_is_uniform_for_equal_nominal_moduli(self):
        """Equal nominal moduli and lengths give the uniform design."""
        areas = self.study["replicates"][0]["areas"]["deterministic"]
        for a in areas:
            self.assertAlmostEqual(a, 1.0, places=12)

    def test_cvar_objective_equals_the_cvar_of_the_returned_design(self):
        """The Rockafellar-Uryasev optimum is the tail mean of the design's losses."""
        cfg = self.config
        train = _flexibility(self.root.child("train", 0), cfg["n_train"], cfg["sigma"])
        row = self.study["replicates"][0]
        losses = _losses(cfg["h"], cfg["E"], cfg["F"], row["areas"]["cvar"], train)
        independent = _cvar(losses, cfg["alpha"])
        self.assertAlmostEqual(row["ipm_objective"], independent, delta=1e-6)
        self.assertAlmostEqual(row["train"]["cvar"]["cvar"], independent, delta=1e-9)
        evidence = self.study["first_replicate_solver_evidence"]
        self.assertLess(evidence["ru_gap"], 1e-6)
        self.assertLessEqual(evidence["kkt"]["max_scaled"], 1e-7)

    def test_cvar_design_is_certified_by_weak_duality(self):
        """The dual bound, recomputed here, certifies the design on its sample.

        For ``q`` in the envelope ``0 <= q_s <= 1 / ((1 - alpha) S)``,
        ``sum q = 1``: ``min CVaR >= min_a sum_s q_s C_s(a)``, and without the
        lower bound the minimum is ``(sum_i h_i sqrt(g_i))^2 / V`` with
        ``g_i = F^2 sum_s q_s phi_is / E_i`` (Cauchy-Schwarz).
        """
        cfg = self.config
        h, e, f, v = cfg["h"], cfg["E"], cfg["F"], cfg["V"]
        count = cfg["n_train"]
        train = _flexibility(self.root.child("train", 0), count, cfg["sigma"])
        row = self.study["replicates"][0]
        q = row["dual_bound"]["q"]
        cap = 1.0 / ((1.0 - cfg["alpha"]) * count)
        self.assertAlmostEqual(sum(q), 1.0, places=12)
        self.assertGreaterEqual(min(q), 0.0)
        self.assertLessEqual(max(q), cap + 1e-12)
        g = [
            f * f * sum(q[s] * train[s][i] for s in range(count)) / e[i]
            for i in range(len(h))
        ]
        bound = sum(hi * math.sqrt(gi) for hi, gi in zip(h, g, strict=True)) ** 2 / v
        self.assertAlmostEqual(bound, row["dual_bound"]["lower_bound"], delta=1e-12)
        for name in ("deterministic", "saa_mean", "cvar"):
            value = _cvar(_losses(h, e, f, row["areas"][name], train), cfg["alpha"])
            self.assertLessEqual(bound, value + 1e-9, name)
        best = _cvar(_losses(h, e, f, row["areas"]["cvar"], train), cfg["alpha"])
        self.assertLess(best - bound, 1e-6)
        self.assertAlmostEqual(
            row["dual_bound"]["certified_gap"], best - bound, delta=1e-9
        )
        # Weak duality also holds against arbitrary feasible designs.
        rng = random.Random(21)
        room = v - cfg["a_min"] * sum(h)
        for _ in range(100):
            w = [rng.random() ** 2 for _ in h]
            areas = [
                cfg["a_min"] + room * wi / (sum(w) * hi)
                for wi, hi in zip(w, h, strict=True)
            ]
            self.assertGreaterEqual(
                _cvar(_losses(h, e, f, areas, train), cfg["alpha"]), bound - 1e-9
            )

    def test_test_sample_error_is_reported_beside_the_replicate_error(self):
        """The influence-function error of the test CVaR is recomputed here."""
        cfg = self.config
        test_flex = _flexibility(self.root.child("test"), cfg["n_test"], cfg["sigma"])
        row = self.study["replicates"][0]
        areas = row["areas"]["cvar"]
        losses = _losses(cfg["h"], cfg["E"], cfg["F"], areas, test_flex)
        ordered = sorted(losses)
        # lower alpha quantile of equally weighted losses
        eta = ordered[math.ceil(cfg["alpha"] * len(losses) - 1e-9) - 1]
        psi = [eta + max(x - eta, 0.0) / (1.0 - cfg["alpha"]) for x in losses]
        mean = sum(psi) / len(psi)
        sd = math.sqrt(sum((x - mean) ** 2 for x in psi) / (len(psi) - 1))
        stored = row["test_sample_mcse"]["single"]["cvar"]["cvar"]
        self.assertAlmostEqual(stored, sd / math.sqrt(len(psi)), delta=1e-9)
        summary = self.study["summary"]["paired_test_cvar_cvar_minus_saa_mean"]
        self.assertAlmostEqual(
            summary["se_combined"],
            math.hypot(summary["se"], summary["test_sample_mcse"]),
            delta=1e-15,
        )
        self.assertGreater(summary["se_combined"], summary["se"])

    def test_mean_design_is_the_closed_form_and_optimal_for_the_sample_mean(self):
        """The mean design uses ``E_i / mean(phi_i)``; random designs do not beat it."""
        cfg = self.config
        h, e, f = cfg["h"], cfg["E"], cfg["F"]
        train = _flexibility(self.root.child("train", 0), cfg["n_train"], cfg["sigma"])
        areas = self.study["replicates"][0]["areas"]["saa_mean"]
        mean_loss = sum(_losses(h, e, f, areas, train)) / len(train)
        rng = random.Random(33)
        room = cfg["V"] - cfg["a_min"] * sum(h)
        for _ in range(300):
            weights = [rng.random() ** 2 for _ in h]
            other = [
                cfg["a_min"] + room * w / (sum(weights) * hi)
                for w, hi in zip(weights, h, strict=True)
            ]
            value = sum(_losses(h, e, f, other, train)) / len(train)
            self.assertGreaterEqual(value, mean_loss - 1e-12)
        # The same design from the interior-point solver on the effective moduli.
        eff = [
            e[i] / (sum(row[i] for row in train) / len(train)) for i in range(len(h))
        ]
        problem = bench.design_problem(h, eff, f, cfg["a_min"], cfg["V"])
        result = bench.minimize_interior_point(
            problem, [0.5 * cfg["V"] / sum(h)] * len(h), tolerance=1e-10
        )
        self.assertTrue(result.converged)
        for got, want in zip(result.x, areas, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-7)

    def test_test_sample_is_independent_of_the_training_samples(self):
        """The streams differ and the test sample reproduces the stored statistics."""
        cfg = self.config
        test_seed = self.root.child("test").seed
        for r in range(cfg["replicates"]):
            self.assertNotEqual(self.root.child("train", r).seed, test_seed)
        test_flex = _flexibility(self.root.child("test"), 2000, cfg["sigma"])
        train_flex = _flexibility(self.root.child("train", 0), 2000, cfg["sigma"])
        self.assertNotEqual(test_flex[0], train_flex[0])
        for i, s in enumerate(cfg["sigma"]):
            col = [row[i] for row in test_flex]
            mean = sum(col) / len(col)
            sd = math.sqrt(sum((x - mean) ** 2 for x in col) / (len(col) - 1))
            self.assertLess(
                abs(mean - math.exp(s * s)), 6 * sd / math.sqrt(len(col)), f"sigma {s}"
            )

    def test_reported_test_losses_equal_a_rewrite_on_the_test_sample(self):
        """The stored per-design test mean and CVaR come from the independent sample."""
        cfg = self.config
        test_flex = _flexibility(self.root.child("test"), cfg["n_test"], cfg["sigma"])
        row = self.study["replicates"][1]
        for name in ("deterministic", "saa_mean", "cvar"):
            losses = _losses(
                cfg["h"], cfg["E"], cfg["F"], row["areas"][name], test_flex
            )
            self.assertAlmostEqual(
                row["test"][name]["mean"], sum(losses) / len(losses), delta=1e-9
            )
            self.assertAlmostEqual(
                row["test"][name]["cvar"], _cvar(losses, cfg["alpha"]), delta=1e-9
            )
            self.assertAlmostEqual(row["test"][name]["worst"], max(losses), delta=1e-12)


class StoredReportTests(unittest.TestCase):
    """The stored JSON file: layout and internal consistency."""

    REQUIRED = (
        "schema_version", "case", "profile", "command", "problem_definition",
        "units", "assumptions", "derivative_provider", "backend",
        "optimizer_settings", "linear_solver_settings",
        "model_and_mesh_version", "seed_lineage", "budgets", "failure_handling",
        "objective_history", "kkt_or_residual_evidence", "studies",
        "validation_plan", "unresolved_findings", "timing_seconds",
    )  # fmt: skip

    @classmethod
    def setUpClass(cls):
        """Load the stored report."""
        cls.report = json.loads(STORED.read_text(encoding="utf-8"))

    def test_layout(self):
        """Every field of the shared report format is present."""
        for key in self.REQUIRED:
            self.assertIn(key, self.report)
        self.assertEqual(self.report["schema_version"], bench.SCHEMA_VERSION)
        self.assertEqual(self.report["command"], bench.COMMAND)
        self.assertEqual(self.report["profile"], "full")
        self.assertEqual(self.report["seed_lineage"]["root_seed"], bench.ROOT_SEED)

    def test_stored_designs_equal_the_enumeration(self):
        """The stored exact designs are the enumerated KKT points."""
        for case in self.report["studies"]["deterministic_cases"]:
            data = case["data"]
            if not case["exact"]["feasible"]:
                continue
            h, e = [Q(x) for x in data["h"]], [Q(x) for x in data["E"]]
            args = (h, e, Q(data["F"]), Q(data["a_min"]), Q(data["V"]))
            if case["name"] == "no_slack":
                self.assertEqual(case["exact"]["a"], [data["a_min"]] * 4)
                continue
            (areas, nu, _), *_ = enumerate_kkt(*args)
            self.assertEqual([Q(x) for x in case["exact"]["a"]], list(areas))
            self.assertEqual(Q(case["exact"]["nu"]), nu)

    def test_stored_solver_statuses_are_recorded_not_assumed(self):
        """Statuses come from the file; the infeasible case is not converged."""
        by_name = {c["name"]: c for c in self.report["studies"]["deterministic_cases"]}
        for name in ("uniform", "nonuniform", "bounds_active", "weakly_active"):
            self.assertEqual(by_name[name]["ipm"]["status"], "converged")
            self.assertTrue(by_name[name]["ipm"]["history"])
        self.assertNotEqual(by_name["infeasible"]["ipm"]["status"], "converged")

    def test_stored_summaries_recompute_from_the_rows(self):
        """Each summary mean is the mean of the stored replicate rows."""
        study = self.report["studies"]["uncertainty_study"]
        rows = [r for r in study["replicates"] if r["cvar_ipm_status"] == "converged"]
        self.assertEqual(len(rows), study["converged_replicates"])
        self.assertEqual(
            len(study["replicates"]) - len(rows), study["excluded_replicates"]
        )
        for name in ("deterministic", "saa_mean", "cvar"):
            mean = sum(r["test"][name]["cvar"] for r in rows) / len(rows)
            self.assertAlmostEqual(
                study["summary"]["test_cvar"][name]["mean"], mean, delta=1e-12
            )
        diffs = [
            r["test"]["cvar"]["cvar"] - r["test"]["saa_mean"]["cvar"] for r in rows
        ]
        stored = study["summary"]["paired_test_cvar_cvar_minus_saa_mean"]
        self.assertAlmostEqual(stored["mean"], sum(diffs) / len(diffs), delta=1e-12)
        self.assertEqual(
            stored["replicates_left_lower"], float(sum(1 for d in diffs if d < 0))
        )

    def test_stored_dual_bounds_certify_every_cvar_design(self):
        """Every stored CVaR design has a small nonnegative certified gap."""
        study = self.report["studies"]["uncertainty_study"]
        gaps = [r["dual_bound"]["certified_gap"] for r in study["replicates"]]
        self.assertEqual(len(gaps), len(study["replicates"]))
        for r, gap in zip(study["replicates"], gaps, strict=True):
            self.assertGreaterEqual(gap, -1e-9)
            self.assertLess(gap, 1e-5)
            self.assertLessEqual(
                r["dual_bound"]["lower_bound"], r["train"]["cvar"]["cvar"] + 1e-9
            )
        self.assertEqual(study["summary"]["dual_bound_certified_gap"]["max"], max(gaps))

    def test_stored_combined_errors_include_the_test_sample(self):
        """The combined error is the root sum of squares and is not smaller."""
        summary = self.report["studies"]["uncertainty_study"]["summary"]
        for block in ("test_cvar", "test_mean"):
            for entry in summary[block].values():
                self.assertAlmostEqual(
                    entry["se_combined"],
                    math.hypot(entry["se"], entry["test_sample_mcse"]),
                    delta=1e-15,
                )
        for key, entry in summary.items():
            if key.startswith("paired_"):
                self.assertGreaterEqual(entry["se_combined"], entry["se"])

    def test_stored_derivative_study_levels(self):
        """The stored sparse-versus-formula errors are small at every size."""
        rows = self.report["studies"]["derivative_verification"]["assembled_vs_formula"]
        self.assertEqual([r["n"] for r in rows][-1], 10000)
        for r in rows:
            self.assertLess(r["compliance_relative_error"], 1e-8)
            self.assertLess(r["gradient_max_relative_error"], 1e-8)
            self.assertLess(r["hvp_max_relative_error"], 1e-8)
            self.assertEqual(r["fill_in"], 0)

    def test_report_is_strict_json(self):
        """A freshly built reduced report has no NaN or infinity."""
        fresh = bench.build_report(smoke=True)
        text = json.dumps(fresh, allow_nan=False)
        self.assertIn('"schema_version": 1', text)
        self.assertEqual(fresh["command"], bench.SMOKE_COMMAND)
        self.assertEqual(fresh["profile"], "smoke")


if __name__ == "__main__":
    unittest.main()
