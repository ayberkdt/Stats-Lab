"""Tests for futility boundaries, confidence sequences and dropout power.

Every expected number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with its ID in
the test name where one exists; analytic values are compared at relative
1e-12 (or the stated tolerance) with the formula recomputed here, stored
values within half a unit of their last digit. Simulations are independent
checks within four standard errors, with a fixed seed, never expected values.

References:
    [REF-LAN-DEMETS-1983], [REF-POCOCK-1977], [REF-OBRIEN-FLEMING-1979],
    [REF-HOWARD-ETAL-2021].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable
from statistics import NormalDist

from uncertis.measurement.design import (
    alpha_spending_boundaries,
    anova_power,
    cluster_treatment_power,
    group_sequential_boundaries,
    noncentral_f_sf,
    obrien_fleming_spending,
    sequential_crossing_probability,
)
from uncertis.measurement.design.sequential.futility import (
    anova_power_with_dropout,
    cluster_power_with_dropout,
    confidence_sequence_horizon_miscoverage,
    futility_boundaries,
    group_sequential_operating_characteristics,
    normal_mixture_confidence_sequence,
    normal_mixture_radius,
    simulate_confidence_sequence_coverage,
    tune_prior_count,
)
from uncertis.stats.distributions import FisherF, StudentT
from uncertis.stats.inference import noncentral_t_cdf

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


class StoredMixin(unittest.TestCase):
    """Assertion against a stored decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` equals ``text`` to half a unit of its last digit.

        Args:
            actual: Computed value.
            text: Stored value.

        References:
            [REF-LAN-DEMETS-1983]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), msg=f"{actual} vs {text}"
        )


def lookup_spending(
    times: list[float], cumulative: list[float]
) -> Callable[[float], float]:
    """Return a cumulative spending function defined at the look times.

    Args:
        times: Look times.
        cumulative: Cumulative error spent at each look.

    Returns:
        A callable that returns the value at a listed time.

    References:
        [REF-LAN-DEMETS-1983]. No mathematical equation is evaluated.

    """

    def spend(t: float) -> float:
        """Return the cumulative spending at a listed look time.

        References:
            [REF-LAN-DEMETS-1983].

        """
        for a, b in zip(times, cumulative, strict=True):
            if abs(a - t) < 1e-12:
                return b
        raise KeyError(t)

    return spend


class FutilityBoundaryTests(StoredMixin):
    """Beta-spending futility next to alpha-spending efficacy boundaries."""

    nonbinding = futility_boundaries(
        LOOKS, alpha=0.025, power=0.9, sides=1, binding=False, panels=4
    )
    binding = futility_boundaries(
        LOOKS, alpha=0.025, power=0.9, sides=1, binding=True, panels=4
    )

    def test_fx_08_group_seq_no_futility_reproduces_alpha_spending(self) -> None:
        """FX-08-GROUP-SEQ: without a futility look the boundaries are the old ones."""
        design = futility_boundaries(
            LOOKS, alpha=0.05, power=0.9, sides=2, futility_looks=(), panels=4
        )
        existing = alpha_spending_boundaries(LOOKS, alpha=0.05)
        for new, old in zip(
            design.efficacy_boundaries, existing.boundaries, strict=True
        ):
            self.assertAlmostEqual(new, old, delta=1e-9)
        self.assertTrue(all(a is None for a in design.futility_boundaries[:-1]))
        self.assertAlmostEqual(design.type_i_error, 0.05, delta=1e-9)
        self.assertAlmostEqual(design.power, 0.9, delta=1e-8)
        self.assertAlmostEqual(design.null.total_probability, 1.0, delta=1e-9)

    def test_fx_08_group_seq_constant_boundaries_through_implied_spending(
        self,
    ) -> None:
        """FX-08-GROUP-SEQ: Pocock 2.41318 and OBF 4.56174 ... 2.04007 by spending."""
        stored = {
            "pocock": ["2.41318"] * 5,
            "obrien-fleming": ["4.56174", "3.22564", "2.63372", "2.28087", "2.04007"],
        }
        for kind, texts in stored.items():
            shape = group_sequential_boundaries(LOOKS, alpha=0.05, kind=kind, panels=4)
            for value, text in zip(shape.boundaries, texts, strict=True):
                self.assertStored(value, text)
            cumulative = [
                sequential_crossing_probability(
                    shape.boundaries[: k + 1], LOOKS[: k + 1], panels=4
                )
                for k in range(5)
            ]
            design = futility_boundaries(
                LOOKS,
                alpha=cumulative[-1],
                power=0.9,
                sides=2,
                futility_looks=(),
                efficacy_spending=lookup_spending(LOOKS, cumulative),
                panels=4,
            )
            for new, old in zip(
                design.efficacy_boundaries, shape.boundaries, strict=True
            ):
                self.assertAlmostEqual(new, old, delta=1e-8)

    def test_fx_08_group_seq_naive_peeking_inflation(self) -> None:
        """FX-08-GROUP-SEQ: 1.96 at five looks has type I error 0.1417."""
        naive = group_sequential_operating_characteristics([1.96] * 5, LOOKS, sides=2)
        self.assertStored(naive.rejection_probability, "0.1417")
        direct = sequential_crossing_probability([1.96] * 5, LOOKS)
        self.assertAlmostEqual(naive.rejection_probability, direct, delta=1e-10)

    def test_first_look_boundaries_are_normal_quantiles(self) -> None:
        """At the first look both boundaries have a closed form."""
        d = self.nonbinding
        a1 = obrien_fleming_spending(0.2, 0.025)
        self.assertAlmostEqual(
            d.efficacy_boundaries[0] / N01.inv_cdf(1.0 - a1), 1.0, delta=1e-10
        )
        beta1 = obrien_fleming_spending(0.2, 0.1)
        expected = d.drift * math.sqrt(0.2) + N01.inv_cdf(beta1)
        fut = d.futility_boundaries[0]
        assert fut is not None
        self.assertAlmostEqual(fut / expected, 1.0, delta=1e-10)

    def test_nonbinding_spends_alpha_and_beta_as_targeted(self) -> None:
        """Non-binding: alpha exact if futility ignored, beta spent look by look."""
        d = self.nonbinding
        self.assertAlmostEqual(d.type_i_error_ignoring_futility, 0.025, delta=1e-9)
        self.assertLess(d.type_i_error, 0.025)
        self.assertAlmostEqual(d.power, 0.9, delta=1e-8)
        cumulative = 0.0
        for k in range(4):
            cumulative += d.alternative.futility_stop[k]
            self.assertAlmostEqual(cumulative, d.cumulative_beta[k], delta=1e-9)
        self.assertAlmostEqual(sum(d.alternative.futility_stop), 0.1, delta=1e-8)
        self.assertAlmostEqual(d.null.total_probability, 1.0, delta=1e-9)
        self.assertAlmostEqual(d.alternative.total_probability, 1.0, delta=1e-9)
        self.assertEqual(d.futility_boundaries[-1], d.efficacy_boundaries[-1])
        fut = [a for a in d.futility_boundaries if a is not None]
        self.assertEqual(fut, sorted(fut))
        self.assertGreater(d.inflation_factor, 1.0)
        self.assertLess(d.inflation_factor, 1.2)
        self.assertEqual(d.warnings, ())

    def test_expected_information_is_smaller_than_the_maximum(self) -> None:
        """Stopping early saves information under both hypotheses."""
        d = self.nonbinding
        self.assertLess(d.null.expected_information_fraction, 1.0)
        self.assertLess(d.alternative.expected_information_fraction, 1.0)
        self.assertAlmostEqual(
            d.alternative.expected_sample_size(200.0),
            200.0 * d.alternative.expected_information_fraction,
            delta=1e-12,
        )
        with self.assertRaises(ValueError):
            d.alternative.expected_sample_size(0.0)

    def test_binding_smaller_boundary_and_exact_alpha_if_obeyed(self) -> None:
        """Binding: alpha is exact only when futility is obeyed."""
        b, nb = self.binding, self.nonbinding
        self.assertAlmostEqual(b.type_i_error, 0.025, delta=1e-9)
        self.assertGreater(b.type_i_error_ignoring_futility, 0.025)
        self.assertLess(b.efficacy_boundaries[-1], nb.efficacy_boundaries[-1])
        self.assertLess(b.drift, nb.drift)
        self.assertAlmostEqual(b.power, 0.9, delta=1e-8)

    def test_simulation_agrees_with_the_integration(self) -> None:
        """Seeded score-process paths reproduce rejection and expected look."""
        d = self.nonbinding
        for theta, op in ((0.0, d.null), (d.drift, d.alternative)):
            rng = random.Random(8675309 + int(theta * 10))
            reps = 40000
            rejected = 0
            looks_used = 0.0
            for _ in range(reps):
                score = 0.0
                last = 0.0
                for k, t in enumerate(LOOKS):
                    dt = t - last
                    score += rng.gauss(theta * dt, math.sqrt(dt))
                    z = score / math.sqrt(t)
                    last = t
                    fut = d.futility_boundaries[k]
                    if z >= d.efficacy_boundaries[k]:
                        rejected += 1
                        break
                    if fut is not None and z <= fut:
                        break
                looks_used += t
            p = rejected / reps
            mcse = math.sqrt(max(p * (1 - p), 1e-12) / reps)
            self.assertLess(abs(p - op.rejection_probability), 4 * mcse + 1e-12)
            self.assertLess(
                abs(looks_used / reps - op.expected_information_fraction), 0.01
            )

    def test_panels_converge(self) -> None:
        """Doubling the panels moves the boundaries by less than 1e-9."""
        fine = futility_boundaries(
            LOOKS, alpha=0.025, power=0.9, sides=1, drift=3.4, panels=8
        )
        coarse = futility_boundaries(
            LOOKS, alpha=0.025, power=0.9, sides=1, drift=3.4, panels=4
        )
        for a, b in zip(
            fine.efficacy_boundaries + tuple(x for x in fine.futility_boundaries if x),
            coarse.efficacy_boundaries
            + tuple(x for x in coarse.futility_boundaries if x),
            strict=True,
        ):
            self.assertAlmostEqual(a, b, delta=1e-9)

    def test_invalid_inputs(self) -> None:
        """Bad sides, looks, spending and power are refused."""
        with self.assertRaises(ValueError):
            futility_boundaries(LOOKS, sides=3)
        with self.assertRaises(ValueError):
            futility_boundaries([0.5, 0.4, 1.0])
        with self.assertRaises(ValueError):
            futility_boundaries(LOOKS, futility_looks=[4])
        with self.assertRaises(ValueError):
            futility_boundaries(LOOKS, efficacy_spending="unknown")
        with self.assertRaises(ValueError):
            futility_boundaries(LOOKS, power=1.0)
        with self.assertRaises(ValueError):
            futility_boundaries(LOOKS, drift=-1.0, panels=4)
        with self.assertRaises(ValueError):
            group_sequential_operating_characteristics([1.0, 2.0], [0.5])


class ConfidenceSequenceTests(unittest.TestCase):
    """Normal-mixture confidence sequence for a mean."""

    def test_radius_matches_the_formula(self) -> None:
        """The half-width is recomputed from the mixture formula."""
        n, sigma, alpha, m = 10, 2.0, 0.05, 5.0
        expected = (
            sigma
            / n
            * math.sqrt((n + m) * (2.0 * math.log(1.0 / alpha) + math.log(1 + n / m)))
        )
        self.assertAlmostEqual(
            normal_mixture_radius(n, sigma, alpha, m) / expected, 1.0, delta=1e-12
        )

    def test_tuned_prior_count_minimizes_the_radius(self) -> None:
        """The stationarity condition holds and neighbours are wider."""
        alpha, target = 0.05, 100
        m = tune_prior_count(target, alpha)
        x = target / m
        self.assertAlmostEqual(
            math.log1p(x) - x, -2.0 * math.log(1.0 / alpha), delta=1e-9
        )
        best = normal_mixture_radius(target, 1.0, alpha, m)
        for factor in (0.5, 0.9, 1.1, 2.0):
            self.assertGreater(
                normal_mixture_radius(target, 1.0, alpha, m * factor), best
            )

    def test_sequence_object(self) -> None:
        """Running means, radii and the running intersection."""
        data = [0.2, -0.1, 0.4, 0.0, 0.3, 0.1]
        cs = normal_mixture_confidence_sequence(data, 1.0, alpha=0.05, target_n=6)
        raw = normal_mixture_confidence_sequence(
            data, 1.0, alpha=0.05, prior_count=cs.prior_count, intersect=False
        )
        self.assertEqual(cs.counts, (1, 2, 3, 4, 5, 6))
        self.assertAlmostEqual(cs.means[-1], math.fsum(data) / 6, delta=1e-15)
        self.assertAlmostEqual(raw.lower[2], cs.means[2] - cs.radii[2], delta=1e-15)
        for k in range(1, 6):
            self.assertGreaterEqual(cs.lower[k], cs.lower[k - 1])
            self.assertLessEqual(cs.upper[k], cs.upper[k - 1])
            self.assertGreaterEqual(cs.lower[k], raw.lower[k] - 1e-15)
        with self.assertRaises(ValueError):
            normal_mixture_confidence_sequence(data, 1.0)
        with self.assertRaises(ValueError):
            normal_mixture_confidence_sequence(data, 1.0, prior_count=2.0, target_n=10)
        with self.assertRaises(ValueError):
            normal_mixture_confidence_sequence([], 1.0, target_n=10)

    def test_one_look_miscoverage_is_the_normal_tail(self) -> None:
        """At horizon one the crossing probability is a normal tail."""
        alpha, m = 0.05, 2.0
        c1 = math.sqrt((1 + m) * (2 * math.log(1 / alpha) + math.log1p(1 / m)))
        exact = confidence_sequence_horizon_miscoverage(1, alpha=alpha, prior_count=m)
        self.assertAlmostEqual(exact / (2.0 * (1.0 - N01.cdf(c1))), 1.0, delta=1e-12)

    def test_time_uniform_coverage_against_peeking(self) -> None:
        """Exact horizon miscoverage is below alpha; simulation agrees."""
        alpha, horizon = 0.05, 30
        m = tune_prior_count(horizon, alpha)
        exact = confidence_sequence_horizon_miscoverage(
            horizon, alpha=alpha, prior_count=m
        )
        coarse = confidence_sequence_horizon_miscoverage(
            horizon, alpha=alpha, prior_count=m, panels=4
        )
        self.assertAlmostEqual(exact, coarse, delta=1e-9)
        self.assertLess(exact, alpha)
        sim = simulate_confidence_sequence_coverage(
            horizon, alpha=alpha, prior_count=m, replications=20000, seed=20261202
        )
        self.assertLess(abs(sim.miscoverage - exact), 4 * sim.mcse)
        self.assertLessEqual(sim.miscoverage, alpha)
        self.assertLess(sim.final_misses, sim.misses)
        peeking = sequential_crossing_probability(
            [N01.inv_cdf(0.975)] * horizon,
            [k / horizon for k in range(1, horizon + 1)],
            panels=4,
        )
        self.assertGreater(peeking, 0.2)

    def test_simulation_is_seeded_and_validates(self) -> None:
        """The same seed gives the same count; bad inputs are refused."""
        kw = {"alpha": 0.05, "prior_count": 3.0, "replications": 500, "seed": 7}
        a = simulate_confidence_sequence_coverage(10, **kw)
        b = simulate_confidence_sequence_coverage(10, **kw)
        self.assertEqual(a.misses, b.misses)
        with self.assertRaises(ValueError):
            simulate_confidence_sequence_coverage(0, **kw)
        with self.assertRaises(ValueError):
            normal_mixture_radius(0, 1.0, 0.05, 1.0)
        with self.assertRaises(ValueError):
            normal_mixture_radius(5, 1.0, 0.05, -1.0)


def simulated_anova_power(
    means: list[float], keep_n: int, sigma: float, rate: float, reps: int, seed: int
) -> tuple[float, float]:
    """Return the simulated rejection rate of the F test with dropout.

    Args:
        means: Group means.
        keep_n: Planned observations per group.
        sigma: Common standard deviation.
        rate: Dropout probability per observation.
        reps: Replications.
        seed: Seed.

    Returns:
        ``(rate, mcse)``; an unanalysable data set counts as no rejection.

    References:
        [REF-LAN-DEMETS-1983]. No mathematical equation of the registry is
        evaluated.

    """
    rng = random.Random(seed)
    k = len(means)
    critical: dict[int, float] = {}
    rejected = 0
    for _ in range(reps):
        groups = []
        for mu in means:
            kept = [rng.gauss(mu, sigma) for _ in range(keep_n) if rng.random() >= rate]
            groups.append(kept)
        sizes = [len(g) for g in groups]
        total = sum(sizes)
        if min(sizes) < 1 or total - k < 1:
            continue
        grand = sum(sum(g) for g in groups) / total
        between = sum(len(g) * (sum(g) / len(g) - grand) ** 2 for g in groups) / (k - 1)
        within = sum(sum((x - sum(g) / len(g)) ** 2 for x in g) for g in groups) / (
            total - k
        )
        if total - k not in critical:
            critical[total - k] = float(FisherF(k - 1, total - k).quantile(0.95))
        rejected += between / within > critical[total - k]
    p = rejected / reps
    return p, math.sqrt(p * (1 - p) / reps)


class DropoutPowerTests(StoredMixin):
    """Power and information of balanced designs after dropout."""

    def test_fx_08_anova_power_without_dropout(self) -> None:
        """FX-08-ANOVA-POWER: no dropout gives noncentrality 5, power 0.457992."""
        result = anova_power_with_dropout([0.0, 0.5, 1.0], 10, 1.0, 0.0)
        self.assertStored(result.planned_power, "0.457992")
        self.assertStored(result.expected_power, "0.457992")
        self.assertAlmostEqual(result.expected_information_fraction, 1.0, delta=1e-12)
        self.assertAlmostEqual(
            result.planned_power,
            anova_power([0.0, 0.5, 1.0], 10, 1.0).power,
            delta=1e-12,
        )

    def test_tiny_anova_enumeration_by_hand(self) -> None:
        """Two groups of two with dropout 0.5: three analysable outcomes."""
        means = [0.0, 1.0]
        result = anova_power_with_dropout(means, 2, 1.0, 0.5)
        crit1 = float(FisherF(1, 1).quantile(0.95))
        crit2 = float(FisherF(1, 2).quantile(0.95))
        lam12 = 1.0 * (2.0 / 3.0) ** 2 + 2.0 * (1.0 / 3.0) ** 2
        lam22 = 2.0 * 0.5**2 * 2
        expected = 0.125 * 2 * noncentral_f_sf(crit1, 1, 1, lam12) + 0.0625 * (
            noncentral_f_sf(crit2, 1, 2, lam22)
        )
        self.assertAlmostEqual(result.expected_power / expected, 1.0, delta=1e-12)
        self.assertAlmostEqual(result.analysis_failure_probability, 0.6875, delta=1e-12)
        self.assertAlmostEqual(result.expected_retained_fraction, 0.5, delta=1e-12)
        self.assertAlmostEqual(result.enumerated_probability, 1.0, delta=1e-12)
        info = (0.125 * 2 * lam12 + 0.0625 * lam22) / (2.0 * 0.25 * 2)
        self.assertAlmostEqual(
            result.expected_information_fraction / info, 1.0, delta=1e-12
        )

    def test_anova_dropout_lowers_power_and_matches_simulation(self) -> None:
        """Expected power falls with the rate; simulated F tests agree."""
        result = anova_power_with_dropout([0.0, 0.5, 1.0], 10, 1.0, 0.2)
        heavier = anova_power_with_dropout([0.0, 0.5, 1.0], 10, 1.0, 0.4)
        self.assertGreater(result.planned_power, result.expected_power)
        self.assertGreater(result.expected_power, heavier.expected_power)
        self.assertGreater(
            result.expected_information_fraction,
            heavier.expected_information_fraction,
        )
        self.assertAlmostEqual(result.expected_retained_fraction, 0.8, delta=1e-12)
        p, mcse = simulated_anova_power([0.0, 0.5, 1.0], 10, 1.0, 0.2, 20000, 424242)
        self.assertLess(abs(p - result.expected_power), 4 * mcse)

    def test_cluster_without_dropout_is_the_existing_power(self) -> None:
        """Rate zero gives cluster_treatment_power at relative 1e-12."""
        result = cluster_power_with_dropout(10, 3, 0.5, 1.0, 1.0, 0.0)
        existing = cluster_treatment_power(10, 3, 0.5, 1.0, 1.0)
        self.assertAlmostEqual(result.planned_power / existing, 1.0, delta=1e-12)
        self.assertAlmostEqual(result.expected_power / existing, 1.0, delta=1e-12)
        self.assertAlmostEqual(result.expected_information_fraction, 1.0, delta=1e-12)

    def test_cluster_dropout_by_hand_and_simulation(self) -> None:
        """Two clusters per arm at rate 0.5, then a simulation at rate 0.2."""
        tiny = cluster_power_with_dropout(2, 1, 0.0, 1.0, 2.0, 0.5)
        # Analysable outcomes (a1, a2) with a1 + a2 >= 3: (1,2), (2,1), (2,2).
        var = 1.0

        def power(a1: int, a2: int) -> float:
            """Return the pooled-t power for retained clusters.

            References:
                [REF-LAN-DEMETS-1983].

            """
            df = a1 + a2 - 2
            nc = 2.0 / math.sqrt(var * (1 / a1 + 1 / a2))
            c = float(StudentT(df).quantile(0.975))
            return 1.0 - noncentral_t_cdf(c, df, nc) + noncentral_t_cdf(-c, df, nc)

        expected = 0.125 * 2 * power(1, 2) + 0.0625 * power(2, 2)
        self.assertAlmostEqual(tiny.expected_power / expected, 1.0, delta=1e-12)
        self.assertAlmostEqual(tiny.analysis_failure_probability, 0.6875, delta=1e-12)

        result = cluster_power_with_dropout(10, 3, 0.5, 1.0, 1.0, 0.2)
        rng = random.Random(777)
        sd = math.sqrt(0.5**2 + 1.0 / 3.0)
        reps, rejected = 20000, 0
        quantile: dict[int, float] = {}
        for _ in range(reps):
            a1 = sum(rng.random() >= 0.2 for _ in range(10))
            a2 = sum(rng.random() >= 0.2 for _ in range(10))
            if a1 < 1 or a2 < 1 or a1 + a2 - 2 < 1:
                continue
            x = [rng.gauss(0.0, sd) for _ in range(a1)]
            y = [rng.gauss(1.0, sd) for _ in range(a2)]
            mx, my = sum(x) / a1, sum(y) / a2
            ss = sum((v - mx) ** 2 for v in x) + sum((v - my) ** 2 for v in y)
            df = a1 + a2 - 2
            t = (my - mx) / math.sqrt(ss / df * (1 / a1 + 1 / a2))
            if df not in quantile:
                quantile[df] = float(StudentT(df).quantile(0.975))
            rejected += abs(t) > quantile[df]
        p = rejected / reps
        mcse = math.sqrt(p * (1 - p) / reps)
        self.assertLess(abs(p - result.expected_power), 4 * mcse)
        self.assertLess(result.expected_information_fraction, 1.0)

    def test_invalid_dropout_inputs(self) -> None:
        """Rates outside [0, 1) and huge enumerations are refused."""
        with self.assertRaises(ValueError):
            anova_power_with_dropout([0.0, 1.0], 5, 1.0, 1.0)
        with self.assertRaises(ValueError):
            anova_power_with_dropout([0.0, 1.0], 5, 1.0, -0.1)
        with self.assertRaises(ValueError):
            anova_power_with_dropout([0.0] * 6, 10, 1.0, 0.1)
        with self.assertRaises(ValueError):
            cluster_power_with_dropout(1, 3, 0.5, 1.0, 1.0, 0.1)
        with self.assertRaises(ValueError):
            cluster_power_with_dropout(5, 3, 0.5, 0.0, 1.0, 0.1)


if __name__ == "__main__":
    unittest.main()
