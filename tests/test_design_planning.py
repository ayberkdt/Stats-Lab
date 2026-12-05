"""Tests for prospective planning: power, precision and group-sequential looks.

Every expected number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with its ID in
the test name; analytic values are compared at relative 1e-12 with the
formula recomputed here, stored values within half a unit of their last
digit. Monte Carlo runs are independent checks within their standard error,
never expected values.

References:
    [REF-NIST-SEMATECH-SAMPLE-SIZE], [REF-POCOCK-1977],
    [REF-OBRIEN-FLEMING-1979], [REF-SCHUIRMANN-1987].

"""

from __future__ import annotations

import math
import random
import unittest
from statistics import NormalDist

from uncertis.measurement.design import (
    anova_power,
    design_effect,
    effective_sample_size,
    exact_binomial_power,
    group_sequential_boundaries,
    normal_assurance,
    proportion_sample_size,
    sequential_crossing_probability,
    shared_bias_sample_size,
    shift_sample_size,
    tost_power,
)
from uncertis.numerics import integrate

N01 = NormalDist()
LOOKS = [0.2, 0.4, 0.6, 0.8, 1.0]


def half_unit(text: str) -> float:
    """Return half a unit of the last digit of a stored decimal.

    Args:
        text: The stored value as written in the fixture.

    Returns:
        Half a unit in the last place.

    References:
        [REF-NIST-SEMATECH-SAMPLE-SIZE]. No mathematical equation is
        evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


class StoredMixin(unittest.TestCase):
    """Comparison of a computed value with a stored decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` agrees with ``text`` within half a unit.

        Args:
            actual: Computed value.
            text: Stored value as written.

        References:
            [REF-NIST-SEMATECH-SAMPLE-SIZE]. No mathematical equation is
            evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), f"{actual} vs {text}"
        )


class PowerTests(StoredMixin):
    """Exact power of ANOVA and equivalence tests."""

    def test_fx_08_anova_power_noncentral_f(self) -> None:
        """FX-08-ANOVA-POWER: lambda 5, F_crit 3.354130829, power 0.4579922752."""
        r = anova_power([0.0, 0.5, 1.0], 10, 1.0, alpha=0.05)
        self.assertTrue(
            math.isclose(r.noncentrality, 10 * (0.25 + 0.0 + 0.25), rel_tol=1e-12)
        )
        self.assertStored(r.noncentrality, "5.0")
        self.assertEqual(r.df, (2, 27))
        self.assertStored(r.f_critical, "3.354130829")
        self.assertStored(r.power, "0.4579922752")

    def test_fx_08_anova_power_zero_effect_gives_alpha(self) -> None:
        """FX-08-ANOVA-POWER: with equal means the power is the level 0.05."""
        r = anova_power([1.0, 1.0, 1.0], 10, 1.0, alpha=0.05)
        self.assertTrue(math.isclose(r.power, 0.05, rel_tol=1e-9))

    def test_fx_08_tost_power_joint_probability(self) -> None:
        """FX-08-TOST-POWER: margin 0.5, se 0.15, difference 0.1 give 0.8373075964."""
        p = tost_power(0.5, 0.15, 0.1, alpha=0.05)
        z = N01.inv_cdf(0.95)
        formula = N01.cdf((0.5 - z * 0.15 - 0.1) / 0.15) - N01.cdf(
            (-0.5 + z * 0.15 - 0.1) / 0.15
        )
        self.assertTrue(math.isclose(p, formula, rel_tol=1e-12))
        self.assertStored(p, "0.8373075964")
        rng = random.Random(8)
        draws = 200_000
        hits = 0
        for _ in range(draws):
            d = rng.gauss(0.1, 0.15)
            hits += -0.5 + z * 0.15 < d < 0.5 - z * 0.15
        mcse = math.sqrt(p * (1 - p) / draws)
        self.assertLess(abs(hits / draws - p), 4 * mcse)


class PrecisionTests(StoredMixin):
    """Precision floors and design effects."""

    def test_fx_08_shared_floor_feasible_and_infeasible_targets(self) -> None:
        """FX-08-SHARED-FLOOR: 45 readings for u = 0.25; u = 0.20 is infeasible."""
        plan = shared_bias_sample_size(1.0, 0.2, 0.25)
        self.assertTrue(plan.feasible)
        self.assertEqual(plan.n, 45)
        self.assertGreater(1.0 / 44 + 0.04, 0.25**2)
        floor = shared_bias_sample_size(1.0, 0.2, 0.2)
        self.assertFalse(floor.feasible)
        self.assertIsNone(floor.n)
        self.assertStored(floor.floor_u**2, "0.04000000000000001")

    def test_fx_08_design_effect_and_its_limits(self) -> None:
        """FX-08-DESIGN-EFFECT: m 5, rho 0.1 give 1.4 and 71.42857143 of 100."""
        self.assertTrue(math.isclose(design_effect(5, 0.1), 1 + 4 * 0.1, rel_tol=1e-12))
        self.assertStored(design_effect(5, 0.1), "1.4")
        self.assertStored(effective_sample_size(100, 5, 0.1), "71.42857143")
        self.assertEqual(design_effect(5, 0.0), 1.0)
        self.assertEqual(design_effect(5, 1.0), 5.0)
        with self.assertRaises(ValueError):
            design_effect(5, -0.3)


class GroupSequentialTests(StoredMixin):
    """Boundaries for five equally spaced looks at two-sided 0.05."""

    def test_fx_08_group_seq_naive_peeking_inflates_the_error(self) -> None:
        """FX-08-GROUP-SEQ: 1.96 at each of five looks gives 0.1417."""
        self.assertStored(sequential_crossing_probability([1.96] * 5, LOOKS), "0.1417")

    def test_fx_08_group_seq_pocock_constant(self) -> None:
        """FX-08-GROUP-SEQ: Pocock's constant is 2.41318."""
        g = group_sequential_boundaries(LOOKS, alpha=0.05, kind="pocock")
        self.assertStored(g.constant, "2.41318")
        self.assertTrue(math.isclose(g.achieved_alpha, 0.05, rel_tol=1e-8))
        # Commonly tabulated value, recalled rather than read: three decimals.
        self.assertStored(g.constant, "2.413")

    def test_fx_08_group_seq_obrien_fleming_boundaries(self) -> None:
        """FX-08-GROUP-SEQ: 4.56174, 3.22564, 2.63372, 2.28087, 2.04007."""
        g = group_sequential_boundaries(LOOKS, alpha=0.05, kind="obrien-fleming")
        for value, text in zip(
            g.boundaries,
            ["4.56174", "3.22564", "2.63372", "2.28087", "2.04007"],
            strict=True,
        ):
            self.assertStored(value, text)
        self.assertStored(g.constant, "2.04007")

    def test_fx_08_group_seq_quadrature_is_converged(self) -> None:
        """FX-08-GROUP-SEQ: doubling the panels moves the naive rate below 1e-10."""
        coarse = sequential_crossing_probability([1.96] * 5, LOOKS, panels=12)
        fine = sequential_crossing_probability([1.96] * 5, LOOKS, panels=24)
        self.assertLess(abs(coarse - fine), 1e-10)

    def test_fx_08_group_seq_simulation_check(self) -> None:
        """FX-08-GROUP-SEQ: simulated crossing rates agree within 4 MCSE."""
        pocock = group_sequential_boundaries(LOOKS, kind="pocock").boundaries
        rng = random.Random(2026)
        draws = 100_000
        naive = pocock_hits = 0
        for _ in range(draws):
            b = 0.0
            crossed_naive = crossed_pocock = False
            for k, t in enumerate(LOOKS):
                b += rng.gauss(0.0, math.sqrt(0.2))
                z = abs(b) / math.sqrt(t)
                crossed_naive |= z >= 1.96
                crossed_pocock |= z >= pocock[k]
            naive += crossed_naive
            pocock_hits += crossed_pocock
        exact = sequential_crossing_probability([1.96] * 5, LOOKS)
        for count, p in ((naive, exact), (pocock_hits, 0.05)):
            mcse = math.sqrt(p * (1 - p) / draws)
            self.assertLess(abs(count / draws - p), 4 * mcse)


class SampleSizeTests(StoredMixin):
    """NIST handbook sample-size examples with exact power beside them."""

    def test_fx_08_nist_samplesize_mean_shift(self) -> None:
        """FX-08-NIST-SAMPLESIZE: 8.5638, t step 10.6 -> [9, 11, 11], power 0.9245."""
        r = shift_sample_size(1.0, alpha=0.05, beta=0.1, sided="one")
        formula = (N01.inv_cdf(0.95) + N01.inv_cdf(0.9)) ** 2
        self.assertTrue(math.isclose(r.n_normal, formula, rel_tol=1e-12))
        self.assertStored(r.n_normal, "8.5638")
        self.assertStored(r.n_t_first_iteration, "10.6")
        self.assertEqual(r.t_history, (9, 11, 11))
        self.assertStored(r.exact_power, "0.9245")

    def test_fx_08_nist_samplesize_proportion(self) -> None:
        """FX-08-NIST-SAMPLESIZE: 101.22 -> 102, 112 corrected; exact 0.8901, 0.8785."""
        r = proportion_sample_size(0.1, 0.2, alpha=0.05, beta=0.1)
        self.assertStored(r.n_normal, "101.22")
        self.assertEqual(r.n, 102)
        self.assertEqual(r.n_continuity, 112)
        self.assertStored(r.exact_power, "0.8901")
        self.assertStored(r.exact_power_continuity, "0.8785")
        self.assertLess(r.exact_power, 0.9)

    def test_fx_08_nist_samplesize_exact_power_is_not_monotone(self) -> None:
        """FX-08-NIST-SAMPLESIZE: power path, randomized 0.8941, smallest n is 109."""
        path = {
            102: "0.8901",
            109: "0.9009",
            110: "0.9085",
            112: "0.8785",
            115: "0.9032",
        }
        for n, text in path.items():
            self.assertStored(exact_binomial_power(n, 0.1, 0.2), text)
        self.assertStored(
            exact_binomial_power(102, 0.1, 0.2, randomized=True), "0.8941"
        )
        smallest = next(
            n for n in range(1, 200) if exact_binomial_power(n, 0.1, 0.2) >= 0.9
        )
        self.assertEqual(smallest, 109)


class AssuranceTests(unittest.TestCase):
    """Assurance under a normal design prior."""

    def test_assurance_matches_quadrature_of_the_power(self) -> None:
        """The closed form equals the prior average of the z-test power."""
        m, v_sd, sigma, n = 0.4, 0.3, 1.0, 25
        critical = N01.inv_cdf(0.95) * sigma / math.sqrt(n)

        def integrand(theta: float) -> float:
            power = 1.0 - N01.cdf((critical - theta) / (sigma / math.sqrt(n)))
            return power * N01.pdf((theta - m) / v_sd) / v_sd

        quad = integrate(
            integrand, m - 12 * v_sd, m + 12 * v_sd, abs_tol=1e-13, rel_tol=1e-12
        )
        self.assertTrue(
            math.isclose(normal_assurance(m, v_sd, sigma, n), quad.value, rel_tol=1e-9)
        )
        formula = N01.cdf((m - critical) / math.sqrt(v_sd**2 + sigma**2 / n))
        self.assertTrue(
            math.isclose(normal_assurance(m, v_sd, sigma, n), formula, rel_tol=1e-12)
        )
        self.assertTrue(
            math.isclose(
                normal_assurance(m, 0.0, sigma, n),
                1.0 - N01.cdf((critical - m) / (sigma / math.sqrt(n))),
                rel_tol=1e-12,
            )
        )


if __name__ == "__main__":
    unittest.main()
