"""Tests for the normal-mean e-process, Monte Carlo assurance and sequential plans.

Every expected number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with its ID in
the test name where one exists; analytic values are compared at relative
1e-12 (or the stated tolerance) with the formula recomputed here, stored
values within half a unit of their last digit. Simulations are independent
checks within four standard errors, with a fixed seed, never expected values.

References:
    [REF-HOWARD-ETAL-2021], [REF-RAMDAS-ETAL-2023],
    [REF-OHAGAN-STEVENS-CAMPBELL-2005], [REF-LAN-DEMETS-1983].

"""

from __future__ import annotations

import math
import random
import unittest
from statistics import NormalDist

from uncertis.measurement.design import (
    ExperimentProtocol,
    MixtureDesignPrior,
    ProtocolFactor,
    SequentialPlan,
    StudentTDesignPrior,
    attach_sequential_plan,
    mixture_assurance,
    monte_carlo_assurance,
    normal_assurance,
    normal_mean_e_process,
    normal_mixture_log_e_value,
    normal_mixture_radius,
    sequential_crossing_probability,
    sequential_plan,
    sequential_plan_of,
    simulate_e_process_type_i_error,
    tune_prior_count,
)

N01 = NormalDist()
LOOKS = [0.2, 0.4, 0.6, 0.8, 1.0]


def half_unit(text: str) -> float:
    """Return half a unit of the last digit of a stored decimal.

    Args:
        text: The stored value as written in the fixture.

    Returns:
        Half a unit in the last place.

    References:
        [REF-LAN-DEMETS-1983]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


def simpson(f: object, a: float, b: float, n: int) -> float:
    """Return the composite Simpson integral of a callable.

    Args:
        f: Callable of one float.
        a: Lower limit.
        b: Upper limit.
        n: Even number of panels.

    Returns:
        The approximate integral.

    References:
        [EQ-MEAS-PLAN-016]. Composite Simpson rule.

    """
    assert callable(f)
    h = (b - a) / n
    total = f(a) + f(b)
    for k in range(1, n):
        total += (4.0 if k % 2 else 2.0) * f(a + k * h)
    return total * h / 3.0


class EProcessTests(unittest.TestCase):
    """E-process of a normal mean with known variance [EQ-MEAS-PLAN-015]."""

    def test_closed_form_matches_numerical_mixture(self) -> None:
        """The closed form equals the integral of the exponential martingale.

        References:
            [EQ-MEAS-PLAN-015].

        """
        n, total, sigma, m = 7, 3.2, 1.5, 2.5
        sd = 1.0 / math.sqrt(m * sigma**2)

        def integrand(lam: float) -> float:
            """Return martingale times the mixing density.

            References:
                [EQ-MEAS-PLAN-015].

            """
            density = math.exp(-0.5 * (lam / sd) ** 2) / (sd * math.sqrt(2 * math.pi))
            return math.exp(lam * total - lam**2 * n * sigma**2 / 2.0) * density

        numeric = simpson(integrand, -30.0, 30.0, 60_000)
        closed = math.exp(normal_mixture_log_e_value(n, total, sigma, m))
        self.assertAlmostEqual(closed / numeric, 1.0, delta=1e-9)

    def test_starts_at_one_with_zero_sum_scaling(self) -> None:
        """With no evidence the e-value is below one and equals sqrt(m/(n+m)).

        References:
            [EQ-MEAS-PLAN-015].

        """
        value = normal_mixture_log_e_value(4, 0.0, 2.0, 6.0)
        self.assertAlmostEqual(value, 0.5 * math.log(6.0 / 10.0), delta=1e-14)

    def test_boundary_is_the_confidence_sequence_radius(self) -> None:
        """At the radius of EQ-MEAS-PLAN-013 the e-value is exactly 1/alpha.

        References:
            [EQ-MEAS-PLAN-015], [EQ-MEAS-PLAN-013].

        """
        for n in (1, 5, 30):
            r = normal_mixture_radius(n, 1.3, 0.05, 4.0)
            log_e = normal_mixture_log_e_value(n, n * r, 1.3, 4.0)
            self.assertAlmostEqual(log_e, math.log(20.0), delta=1e-12)

    def test_stop_index_is_first_confidence_sequence_exclusion(self) -> None:
        """Ville's stopping index is the first n with the null outside.

        References:
            [EQ-MEAS-PLAN-015], [EQ-MEAS-PLAN-013].

        """
        rng = random.Random(11)
        data = [rng.gauss(0.8, 1.0) for _ in range(40)]
        result = normal_mean_e_process(
            data, null_mean=0.0, sigma=1.0, alpha=0.05, prior_count=3.0
        )
        running = 0.0
        expected = None
        for n, x in enumerate(data, start=1):
            running += x
            if abs(running / n) >= normal_mixture_radius(n, 1.0, 0.05, 3.0):
                expected = n
                break
        self.assertIsNotNone(expected)
        self.assertEqual(result.stop_index, expected)
        self.assertTrue(result.rejects)
        self.assertAlmostEqual(
            result.anytime_p_value, math.exp(-max(result.log_e_values)), delta=1e-15
        )

    def test_no_evidence_gives_unit_p_value_and_no_stop(self) -> None:
        """Readings at the null mean never reach 1/alpha and give p = 1.

        References:
            [EQ-MEAS-PLAN-015].

        """
        result = normal_mean_e_process(
            [0.0] * 10, null_mean=0.0, sigma=1.0, prior_count=2.0
        )
        self.assertIsNone(result.stop_index)
        self.assertFalse(result.rejects)
        self.assertEqual(result.anytime_p_value, 1.0)

    def test_type_i_error_against_exact_horizon_crossing(self) -> None:
        """Seeded null simulation agrees with the exact crossing probability.

        References:
            [EQ-MEAS-PLAN-015], [EQ-MEAS-PLAN-005].

        """
        m = tune_prior_count(30.0, 0.05)
        sim = simulate_e_process_type_i_error(
            30, alpha=0.05, prior_count=m, replications=4000, seed=20260113
        )
        self.assertLess(sim.exact_horizon_rate, 0.05)
        self.assertLessEqual(
            abs(sim.rate - sim.exact_horizon_rate), 4.0 * sim.mcse + 1e-12
        )
        self.assertEqual(sim.replications, 4000)

    def test_invalid_inputs_raise(self) -> None:
        """Unsupported inputs raise ValueError.

        References:
            [EQ-MEAS-PLAN-015]. No mathematical equation is evaluated.

        """
        with self.assertRaises(ValueError):
            normal_mean_e_process([], null_mean=0.0, sigma=1.0)
        with self.assertRaises(ValueError):
            normal_mean_e_process([1.0], null_mean=0.0, sigma=0.0)
        with self.assertRaises(ValueError):
            normal_mean_e_process([1.0], null_mean=0.0, sigma=1.0, alpha=1.0)
        with self.assertRaises(ValueError):
            normal_mean_e_process([1.0], null_mean=0.0, sigma=1.0, prior_count=-1.0)
        with self.assertRaises(ValueError):
            normal_mean_e_process([math.nan], null_mean=0.0, sigma=1.0)
        with self.assertRaises(ValueError):
            normal_mixture_log_e_value(0, 1.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            simulate_e_process_type_i_error(
                0, alpha=0.05, prior_count=1.0, replications=10, seed=1
            )


class AssuranceTests(unittest.TestCase):
    """Monte Carlo assurance under non-normal design priors [EQ-MEAS-PLAN-016]."""

    def test_single_component_mixture_equals_normal_closed_form(self) -> None:
        """One component reduces to EQ-MEAS-PLAN-007 exactly.

        References:
            [EQ-MEAS-PLAN-016], [EQ-MEAS-PLAN-007].

        """
        prior = MixtureDesignPrior((1.0,), (0.4,), (0.2,))
        exact = mixture_assurance(prior, 1.0, 50)
        self.assertAlmostEqual(exact / normal_assurance(0.4, 0.2, 1.0, 50), 1.0, 12)

    def test_mixture_exact_is_weighted_sum(self) -> None:
        """Assurance is linear in the prior.

        References:
            [EQ-MEAS-PLAN-016], [EQ-MEAS-PLAN-007].

        """
        prior = MixtureDesignPrior((0.7, 0.3), (0.3, 1.0), (0.2, 0.5))
        expected = 0.7 * normal_assurance(0.3, 0.2, 1.0, 50) + 0.3 * normal_assurance(
            1.0, 0.5, 1.0, 50
        )
        self.assertAlmostEqual(mixture_assurance(prior, 1.0, 50) / expected, 1.0, 12)

    def test_monte_carlo_mixture_within_mcse_of_exact(self) -> None:
        """Seeded Monte Carlo agrees with the exact mixture assurance.

        References:
            [EQ-MEAS-PLAN-016].

        """
        prior = MixtureDesignPrior((0.7, 0.3), (0.3, 1.0), (0.2, 0.5))
        mc = monte_carlo_assurance(prior, 1.0, 50, replications=20_000, seed=1)
        exact = mixture_assurance(prior, 1.0, 50)
        self.assertLessEqual(abs(mc.assurance - exact), 4.0 * mc.mcse)
        self.assertGreater(mc.mcse, 0.0)

    def test_student_t_prior_against_quadrature(self) -> None:
        """Seeded Monte Carlo agrees with Simpson quadrature of the t prior.

        References:
            [EQ-MEAS-PLAN-016].

        """
        loc, scale, df, sigma, n = 0.4, 0.2, 5.0, 1.0, 50
        z = N01.inv_cdf(0.95)
        log_c = (
            math.lgamma((df + 1) / 2)
            - math.lgamma(df / 2)
            - 0.5 * math.log(df * math.pi)
            - math.log(scale)
        )

        def integrand(theta: float) -> float:
            """Return power times the scaled t density.

            References:
                [EQ-MEAS-PLAN-016].

            """
            u = (theta - loc) / scale
            density = math.exp(log_c - (df + 1) / 2 * math.log1p(u * u / df))
            return density * N01.cdf(theta * math.sqrt(n) / sigma - z)

        quad = simpson(integrand, loc - 200 * scale, loc + 200 * scale, 40_000)
        mc = monte_carlo_assurance(
            StudentTDesignPrior(loc, scale, df), sigma, n, replications=20_000, seed=1
        )
        self.assertLessEqual(abs(mc.assurance - quad), 4.0 * mc.mcse)

    def test_normal_limit_of_student_t(self) -> None:
        """A t prior with huge df matches the normal closed form.

        References:
            [EQ-MEAS-PLAN-016], [EQ-MEAS-PLAN-007].

        """
        mc = monte_carlo_assurance(
            StudentTDesignPrior(0.4, 0.2, 1.0e6), 1.0, 50, replications=20_000, seed=1
        )
        exact = normal_assurance(0.4, 0.2, 1.0, 50)
        self.assertLessEqual(abs(mc.assurance - exact), 4.0 * mc.mcse)

    def test_heavier_tails_change_the_assurance(self) -> None:
        """The t prior with 3 df differs from its normal limit beyond MCSE.

        References:
            [EQ-MEAS-PLAN-016].

        """
        heavy = monte_carlo_assurance(
            StudentTDesignPrior(0.4, 0.2, 3.0), 1.0, 50, replications=20_000, seed=2
        )
        normal = normal_assurance(0.4, 0.2, 1.0, 50)
        self.assertGreater(abs(heavy.assurance - normal), 4.0 * heavy.mcse)

    def test_seed_reproducible(self) -> None:
        """The same seed gives identical results.

        References:
            [EQ-MEAS-PLAN-016]. No mathematical equation is evaluated.

        """
        prior = StudentTDesignPrior(0.4, 0.2, 5.0)
        a = monte_carlo_assurance(prior, 1.0, 30, replications=500, seed=9)
        b = monte_carlo_assurance(prior, 1.0, 30, replications=500, seed=9)
        self.assertEqual(a, b)

    def test_invalid_inputs_raise(self) -> None:
        """Unsupported priors and arguments raise ValueError.

        References:
            [EQ-MEAS-PLAN-016]. No mathematical equation is evaluated.

        """
        with self.assertRaises(ValueError):
            MixtureDesignPrior((0.5, 0.4), (0.0, 1.0), (1.0, 1.0))
        with self.assertRaises(ValueError):
            MixtureDesignPrior((1.0,), (0.0, 1.0), (1.0,))
        with self.assertRaises(ValueError):
            MixtureDesignPrior((1.0,), (0.0,), (-1.0,))
        with self.assertRaises(ValueError):
            StudentTDesignPrior(0.0, 0.0, 3.0)
        with self.assertRaises(ValueError):
            StudentTDesignPrior(0.0, 1.0, -3.0)
        with self.assertRaises(ValueError):
            monte_carlo_assurance("normal", 1.0, 10)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            monte_carlo_assurance(StudentTDesignPrior(0.0, 1.0, 3.0), 1.0, 0)
        with self.assertRaises(ValueError):
            monte_carlo_assurance(
                StudentTDesignPrior(0.0, 1.0, 3.0), 1.0, 10, replications=1
            )
        with self.assertRaises(ValueError):
            monte_carlo_assurance(
                StudentTDesignPrior(0.0, 1.0, 3.0), 1.0, 10, replications=3_000_000
            )
        with self.assertRaises(ValueError):
            mixture_assurance(StudentTDesignPrior(0.0, 1.0, 3.0), 1.0, 10)  # type: ignore[arg-type]


class SequentialPlanTests(unittest.TestCase):
    """Sequential plan fixed in the protocol fingerprint [EQ-MEAS-PLAN-017]."""

    @staticmethod
    def protocol() -> ExperimentProtocol:
        """Return a small protocol without a plan.

        Returns:
            The protocol.

        References:
            [EQ-MEAS-DOE-014]. No mathematical equation is evaluated.

        """
        return ExperimentProtocol(
            name="drift trial",
            factors=(ProtocolFactor("arm", ("control", "treated")),),
            response="offset / mV",
            analysis="two-sample z test",
        )

    def assertStored(self, actual: float, text: str, extra: float = 0.0) -> None:
        """Assert ``actual`` equals ``text`` to half a unit plus ``extra``.

        Args:
            actual: Computed value.
            text: Stored value.
            extra: Additional tolerance for declared rounding.

        References:
            [REF-LAN-DEMETS-1983]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text) + extra, msg=f"{actual}"
        )

    def test_fx_08_group_seq_pocock_constant_plan(self) -> None:
        """FX-08-GROUP-SEQ: the Pocock constant 2.41318 at five looks.

        References:
            [EQ-MEAS-PLAN-017], [EQ-MEAS-PLAN-005].

        """
        plan = sequential_plan(LOOKS, rule="pocock-constant")
        for value in plan.boundaries:
            self.assertStored(value, "2.41318", 1e-6)

    def test_fx_08_group_seq_obrien_fleming_constant_plan(self) -> None:
        """FX-08-GROUP-SEQ: OBF 4.56174, 3.22564, 2.63372, 2.28087, 2.04007.

        References:
            [EQ-MEAS-PLAN-017], [EQ-MEAS-PLAN-005].

        """
        plan = sequential_plan(LOOKS, rule="obrien-fleming-constant")
        texts = ("4.56174", "3.22564", "2.63372", "2.28087", "2.04007")
        for value, text in zip(plan.boundaries, texts, strict=True):
            self.assertStored(value, text, 1e-6)

    def test_fx_08_group_seq_declared_plan_controls_peeking(self) -> None:
        """FX-08-GROUP-SEQ: 1.96 at five looks gives 0.1417; the plan gives 0.05.

        References:
            [EQ-MEAS-PLAN-017], [EQ-MEAS-PLAN-005].

        """
        naive = sequential_crossing_probability([1.96] * 5, LOOKS, panels=4)
        self.assertLessEqual(abs(naive - 0.1417), half_unit("0.1417"))
        for rule in ("pocock", "obrien-fleming", "pocock-constant"):
            plan = sequential_plan(LOOKS, rule=rule)
            achieved = sequential_crossing_probability(
                plan.boundaries, plan.information_fractions, panels=4
            )
            self.assertAlmostEqual(achieved, 0.05, delta=1e-5)
            self.assertTrue(plan.reproduces_boundaries())

    def test_fingerprint_fixes_the_plan_before_data(self) -> None:
        """The protocol fingerprint changes with every part of the plan.

        References:
            [EQ-MEAS-PLAN-017], [EQ-MEAS-DOE-014].

        """
        base = self.protocol()
        plan = sequential_plan(LOOKS, rule="obrien-fleming")
        attached = attach_sequential_plan(base, plan)
        self.assertNotEqual(attached.fingerprint(), base.fingerprint())
        again = attach_sequential_plan(base, sequential_plan(LOOKS))
        self.assertEqual(attached.fingerprint(), again.fingerprint())
        variants = (
            sequential_plan(LOOKS, rule="pocock"),
            sequential_plan(LOOKS, alpha=0.01),
            sequential_plan([0.25, 0.5, 0.75, 1.0]),
        )
        prints = {attach_sequential_plan(base, v).fingerprint() for v in variants}
        prints.add(attached.fingerprint())
        self.assertEqual(len(prints), 4)
        self.assertEqual(attached.factors, base.factors)
        self.assertEqual(attached.version, base.version)

    def test_plan_round_trips_from_the_protocol(self) -> None:
        """The declared plan is recovered unchanged from the analysis text.

        References:
            [EQ-MEAS-PLAN-017].

        """
        plan = sequential_plan(LOOKS, rule="pocock")
        attached = attach_sequential_plan(self.protocol(), plan)
        self.assertEqual(sequential_plan_of(attached), plan)
        self.assertEqual(sequential_plan_of(attached).fingerprint(), plan.fingerprint())

    def test_refusals(self) -> None:
        """Unsupported plans and protocols raise ValueError.

        References:
            [EQ-MEAS-PLAN-017]. No mathematical equation is evaluated.

        """
        base = self.protocol()
        plan = sequential_plan(LOOKS)
        with self.assertRaises(ValueError):
            sequential_plan(LOOKS, rule=lambda t: 0.05 * t)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            sequential_plan(LOOKS, rule="lan-demets-custom")
        with self.assertRaises(ValueError):
            sequential_plan([0.2, 0.2, 1.0])
        with self.assertRaises(ValueError):
            sequential_plan([0.5, 0.8], rule="pocock-constant")
        with self.assertRaises(ValueError):
            sequential_plan(LOOKS, alpha=0.0)
        forged = SequentialPlan(
            plan.information_fractions,
            plan.alpha,
            plan.rule,
            (4.0, 3.1, 2.6, 2.3, 2.1),
        )
        with self.assertRaises(ValueError):
            attach_sequential_plan(base, forged)
        with self.assertRaises(ValueError):
            attach_sequential_plan(attach_sequential_plan(base, plan), plan)
        with self.assertRaises(ValueError):
            sequential_plan_of(base)
        broken = ExperimentProtocol(
            name=base.name,
            factors=base.factors,
            response=base.response,
            analysis="z test\nSequential plan: {not json",
        )
        with self.assertRaises(ValueError):
            sequential_plan_of(broken)


if __name__ == "__main__":
    unittest.main()
