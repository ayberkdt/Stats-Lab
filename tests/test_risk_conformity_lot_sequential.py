"""Tests for the sequential stopping rule of a lot of inspected items.

There is no roadmap fixture for this rule, so no expected value is stored.
Every number is checked against another route computed here: the exact
posterior probability that a lot conforms by enumerating every status vector
of a small lot with rational arithmetic, the probabilities and risks of the
rule by enumerating every path of flags, the fixed-sample rule by its closed
form, the operating characteristic integrated against the beta prior by
quadrature, and seeded simulations within four standard errors.

References:
    [EQ-MEAS-CONF-083], [EQ-MEAS-CONF-084], [REF-JCGM-106-2012].

"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction
from itertools import product

from uncertis.engineering.risk import (
    LotInspectionModel,
    LotStoppingPlan,
    lot_conformance_probability,
    lot_stopping_analysis,
    lot_stopping_operating_characteristic,
    lot_stopping_table,
)
from uncertis.numerics import integrate


def prior_weight(n: int, d: int, a: int, b: int) -> Fraction:
    """Return the prior probability of one status vector with ``d`` defects.

    Args:
        n: Lot size.
        d: Number of nonconforming items in the vector.
        a: First beta parameter (an integer).
        b: Second beta parameter (an integer).

    Returns:
        ``B(a + d, b + n - d) / B(a, b)`` as an exact fraction.

    References:
        [EQ-MEAS-CONF-083]. The beta function of integers is a ratio of
        factorials.

    """
    f = math.factorial
    return Fraction(
        f(a + d - 1) * f(b + n - d - 1) * f(a + b - 1),
        f(a + b + n - 1) * f(a - 1) * f(b - 1),
    )


class Enumeration:
    """Exact enumeration of a small lot with integer beta parameters.

    Args:
        lot_size: Number of items.
        c: Largest number of nonconforming items of a conforming lot.
        a: First beta parameter.
        b: Second beta parameter.
        s: Detection probability (a fraction).
        f: False alarm probability (a fraction).

    References:
        [EQ-MEAS-CONF-083], [EQ-MEAS-CONF-084]. No mathematical equation of
        the registry is evaluated beyond the enumeration.

    """

    def __init__(
        self, lot_size: int, c: int, a: int, b: int, s: Fraction, f: Fraction
    ) -> None:
        """Store the parameters and list the status vectors.

        References:
            [EQ-MEAS-CONF-083]. No mathematical equation is evaluated.

        """
        self.n, self.c, self.s, self.f = lot_size, c, s, f
        self.vectors = [
            (v, prior_weight(lot_size, sum(v), a, b))
            for v in product((0, 1), repeat=lot_size)
        ]

    def joint(self, flags: tuple[int, ...]) -> tuple[Fraction, Fraction]:
        """Return ``P(flags)`` and ``P(flags and the lot does not conform)``.

        Args:
            flags: Flags of the first ``len(flags)`` items.

        Returns:
            The two probabilities as exact fractions.

        References:
            [EQ-MEAS-CONF-083]. No mathematical equation of the registry is
            evaluated beyond the enumeration.

        """
        total = bad = Fraction(0)
        for v, w in self.vectors:
            like = Fraction(1)
            for status, flag in zip(v[: len(flags)], flags, strict=True):
                p = self.s if status else self.f
                like *= p if flag else 1 - p
            total += w * like
            if sum(v) > self.c:
                bad += w * like
        return total, bad

    def posterior(self, flags: tuple[int, ...]) -> Fraction:
        """Return ``P(the lot conforms | flags)``.

        Args:
            flags: Flags of the items read.

        Returns:
            The exact posterior probability.

        References:
            [EQ-MEAS-CONF-083]. No mathematical equation of the registry is
            evaluated beyond the enumeration.

        """
        total, bad = self.joint(flags)
        return 1 - bad / total

    def run(
        self,
        plan: LotStoppingPlan,
    ) -> dict[str, Fraction]:
        """Follow every path of flags and return the exact results of a rule.

        Args:
            plan: The stopping plan (its model must match the enumeration).

        Returns:
            ``accept``, ``reject``, ``items``, ``consumer`` and ``producer``.

        References:
            [EQ-MEAS-CONF-084]. No mathematical equation of the registry is
            evaluated beyond the enumeration.

        """
        out = {
            k: Fraction(0)
            for k in ("accept", "reject", "items", "consumer", "producer")
        }

        def walk(path: tuple[int, ...]) -> None:
            """Extend a path or record its stopping.

            References:
                [EQ-MEAS-CONF-084]. No mathematical equation is evaluated.

            """
            total, bad = self.joint(path)
            if total == 0:
                return
            act = plan.action(len(path), float(1 - bad / total))
            if act == "continue":
                walk(path + (0,))
                walk(path + (1,))
                return
            out["items"] += len(path) * total
            if act == "accept":
                out["accept"] += total
                out["consumer"] += bad
            else:
                out["reject"] += total
                out["producer"] += total - bad

        walk(())
        return out


S, F = Fraction(3, 4), Fraction(1, 8)
SMALL = LotInspectionModel(8, 2, 2.0, 5.0, 0.75, 0.125)
ENUM = Enumeration(8, 2, 2, 5, S, F)


class PosteriorTests(unittest.TestCase):
    """The posterior probability that a lot conforms."""

    def test_posterior_equals_exact_enumeration(self) -> None:
        """Every flag count after 0 to 6 items equals the enumerated posterior."""
        for n in range(7):
            for j in range(n + 1):
                flags = (1,) * j + (0,) * (n - j)
                want = float(ENUM.posterior(flags))
                got = lot_conformance_probability(SMALL, n, j)
                self.assertAlmostEqual(got, want, places=13, msg=f"n={n} j={j}")

    def test_prior_probability_is_the_beta_binomial_cdf(self) -> None:
        """With no item read the posterior is ``P(D <= c)`` under the prior."""
        want = sum(math.comb(8, d) * prior_weight(8, d, 2, 5) for d in range(3))
        self.assertAlmostEqual(
            lot_conformance_probability(SMALL, 0, 0), float(want), places=14
        )

    def test_perfect_flags_count_the_nonconforming_items(self) -> None:
        """With detection one and no false alarm the flags are the statuses."""
        model = LotInspectionModel(8, 2, 2.0, 5.0, 1.0, 0.0)
        enum = Enumeration(8, 2, 2, 5, Fraction(1), Fraction(0))
        for n, j in ((3, 0), (3, 1), (5, 2), (5, 3), (6, 1)):
            flags = (1,) * j + (0,) * (n - j)
            self.assertAlmostEqual(
                lot_conformance_probability(model, n, j),
                float(enum.posterior(flags)),
                places=13,
            )
        self.assertEqual(lot_conformance_probability(model, 4, 3), 0.0)

    def test_posterior_falls_with_the_flag_count(self) -> None:
        """More flags among the same number of items lower the probability."""
        row = [lot_conformance_probability(SMALL, 6, j) for j in range(7)]
        self.assertEqual(row, sorted(row, reverse=True))

    def test_invalid_inputs(self) -> None:
        """Bad parameters raise ``ValueError``."""
        for args in (
            (0, 0, 1.0, 1.0, 0.9, 0.1),
            (5, 5, 1.0, 1.0, 0.9, 0.1),
            (5, 1, 0.0, 1.0, 0.9, 0.1),
            (5, 1, 1.0, 1.0, 0.0, 0.0),
            (5, 1, 1.0, 1.0, 0.5, 0.5),
            (5, 1, 1.0, 1.0, 1.0, -0.1),
        ):
            with self.assertRaises(ValueError, msg=str(args)):
                LotInspectionModel(*args)
        with self.assertRaises(ValueError):
            lot_conformance_probability(SMALL, 9, 0)
        with self.assertRaises(ValueError):
            lot_conformance_probability(SMALL, 3, 4)
        perfect = LotInspectionModel(8, 2, 2.0, 5.0, 1.0, 0.0)
        with self.assertRaises(ValueError):
            lot_conformance_probability(perfect, 3, 4)
        for kwargs in (
            {"max_items": 0},
            {"max_items": 9},
            {"max_items": 4, "min_items": 5},
            {"max_items": 4, "final_cutoff": 1.5},
            {"max_items": 4, "accept_above": 0.0},
            {"max_items": 4, "reject_below": 1.0},
            {"max_items": 4, "accept_above": 0.3, "reject_below": 0.4},
        ):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                LotStoppingPlan(SMALL, **kwargs)
        with self.assertRaises(ValueError):
            lot_stopping_operating_characteristic(LotStoppingPlan(SMALL, 4), 1.2)


class StoppingRuleTests(unittest.TestCase):
    """The probabilities, expected sample size and risks of the rule."""

    def test_rule_with_early_bounds_equals_path_enumeration(self) -> None:
        """Acceptance, rejection, items and both risks equal the path sums."""
        plan = LotStoppingPlan(SMALL, 6, 0.9, 0.15, 0.5)
        got = lot_stopping_analysis(plan)
        want = ENUM.run(plan)
        self.assertGreater(got.probability_early, 0.2)
        self.assertLess(got.probability_early, 1.0)
        self.assertAlmostEqual(got.probability_accept, float(want["accept"]), places=13)
        self.assertAlmostEqual(got.probability_reject, float(want["reject"]), places=13)
        self.assertAlmostEqual(got.expected_items, float(want["items"]), places=12)
        self.assertAlmostEqual(got.consumer_risk, float(want["consumer"]), places=13)
        self.assertAlmostEqual(got.producer_risk, float(want["producer"]), places=13)
        self.assertAlmostEqual(
            got.probability_accept + got.probability_reject, 1.0, places=14
        )
        self.assertLess(got.expected_items, 6.0)

    def test_min_items_and_final_cutoff_are_followed(self) -> None:
        """No decision before ``min_items`` and the forced cutoff is used."""
        plan = LotStoppingPlan(SMALL, 5, 0.85, 0.2, 0.6, min_items=3)
        got = lot_stopping_analysis(plan)
        for n in range(3):
            self.assertEqual(got.accept_by_items[n] + got.reject_by_items[n], 0.0)
        self.assertGreater(got.accept_by_items[3] + got.reject_by_items[3], 0.0)
        want = ENUM.run(plan)
        self.assertAlmostEqual(got.probability_accept, float(want["accept"]), places=13)
        self.assertAlmostEqual(got.consumer_risk, float(want["consumer"]), places=13)

    def test_no_early_bound_is_the_fixed_sample_rule(self) -> None:
        """Without bounds the rule reads ``n_max`` items and accepts by cutoff."""
        for cutoff in (0.3, 0.5, 0.8):
            plan = LotStoppingPlan(SMALL, 6, final_cutoff=cutoff)
            got = lot_stopping_analysis(plan)
            accept = consumer = Fraction(0)
            for flags in product((0, 1), repeat=6):
                total, bad = ENUM.joint(flags)
                if float(1 - bad / total) >= cutoff:
                    accept += total
                    consumer += bad
            self.assertAlmostEqual(got.expected_items, 6.0, places=13)
            self.assertEqual(got.probability_early, 0.0)
            self.assertAlmostEqual(got.probability_accept, float(accept), places=13)
            self.assertAlmostEqual(got.consumer_risk, float(consumer), places=13)

    def test_bounds_that_are_never_crossed_equal_the_fixed_rule(self) -> None:
        """Bounds outside every posterior value change nothing."""
        fixed = LotStoppingPlan(SMALL, 6, final_cutoff=0.5)
        table = lot_stopping_table(LotStoppingPlan(SMALL, 6))
        inner = [p for row in table.posterior[:6] for p in row]
        lo, hi = min(inner) / 2.0, (1.0 + max(inner)) / 2.0
        wide = LotStoppingPlan(SMALL, 6, hi, lo, 0.5)
        self.assertTrue(
            all(
                a == "continue"
                for row in lot_stopping_table(wide).action[:6]
                for a in row
            )
        )
        a, b = lot_stopping_analysis(wide), lot_stopping_analysis(fixed)
        self.assertEqual(a.probability_accept, b.probability_accept)
        self.assertEqual(a.expected_items, b.expected_items)
        self.assertEqual(a.consumer_risk, b.consumer_risk)
        for p in (0.0, 0.1, 0.4, 1.0):
            self.assertEqual(
                lot_stopping_operating_characteristic(wide, p),
                lot_stopping_operating_characteristic(fixed, p),
            )

    def test_operating_characteristic_at_fixed_fraction(self) -> None:
        """At a fixed ``p`` the flags are independent with ``f + (s - f) p``."""
        plan = LotStoppingPlan(SMALL, 6, 0.9, 0.15, 0.5)
        table = lot_stopping_table(plan)
        for p in (0.0, 0.2, 0.55, 1.0):
            theta = 0.125 + (0.75 - 0.125) * p
            tot = {"accept": 0.0, "items": 0.0}

            def walk(
                n: int,
                j: int,
                prob: float,
                tot: dict[str, float] = tot,
                theta: float = theta,
            ) -> None:
                """Follow the walk of ``(n, j)`` and add the stopped paths.

                References:
                    [EQ-MEAS-CONF-084]. No mathematical equation of the
                    registry is evaluated.

                """
                act = table.action[n][j]
                if act == "continue":
                    walk(n + 1, j + 1, prob * theta)
                    walk(n + 1, j, prob * (1.0 - theta))
                    return
                tot["items"] += n * prob
                tot["accept"] += prob * (act == "accept")

            walk(0, 0, 1.0)
            accept, items = tot["accept"], tot["items"]
            got = lot_stopping_operating_characteristic(plan, p)
            self.assertAlmostEqual(got[0], accept, places=13, msg=f"p={p}")
            self.assertAlmostEqual(got[2], items, places=12, msg=f"p={p}")
            self.assertAlmostEqual(got[0] + got[1], 1.0, places=14)

    def test_prior_average_of_the_operating_characteristic(self) -> None:
        """Integrating the operating characteristic against the prior matches."""
        model = LotInspectionModel(30, 3, 1.5, 9.0, 0.9, 0.05)
        plan = LotStoppingPlan(model, 18, 0.95, 0.05, 0.5)
        out = lot_stopping_analysis(plan)
        a, b = 1.5, 9.0
        norm = math.gamma(a + b) / (math.gamma(a) * math.gamma(b))

        def density(p: float) -> float:
            """Return the beta prior density.

            References:
                [EQ-MEAS-CONF-084]. No mathematical equation of the registry
                is evaluated.

            """
            return norm * p ** (a - 1.0) * (1.0 - p) ** (b - 1.0)

        # the substitution p = u^2 removes the singular density at zero
        acc = integrate(
            lambda u: (
                lot_stopping_operating_characteristic(plan, u * u)[0]
                * density(u * u)
                * 2.0
                * u
            ),
            0.0,
            1.0,
            rel_tol=1e-10,
        )
        asn = integrate(
            lambda u: (
                lot_stopping_operating_characteristic(plan, u * u)[2]
                * density(u * u)
                * 2.0
                * u
            ),
            0.0,
            1.0,
            rel_tol=1e-10,
        )
        self.assertLess(abs(acc.value - out.probability_accept), 1e-8)
        self.assertLess(abs(asn.value - out.expected_items), 1e-7)

    def test_early_stopping_saves_items_and_costs_little_accuracy(self) -> None:
        """Early bounds cut the expected sample size below the fixed rule's."""
        model = LotInspectionModel(40, 4, 1.0, 9.0, 0.9, 0.05)
        early = lot_stopping_analysis(LotStoppingPlan(model, 25, 0.95, 0.05, 0.5))
        fixed = lot_stopping_analysis(LotStoppingPlan(model, 25, final_cutoff=0.5))
        self.assertLess(early.expected_items, 0.9 * fixed.expected_items)
        self.assertAlmostEqual(early.probability_conform, fixed.probability_conform)
        self.assertLess(early.consumer_risk, 0.2)
        self.assertLess(abs(early.consumer_risk - fixed.consumer_risk), 0.05)

    def test_simulation_of_lots_agrees_with_the_recursion(self) -> None:
        """A seeded simulation of lots agrees within four standard errors."""
        model = LotInspectionModel(30, 3, 1.0, 9.0, 0.9, 0.05)
        plan = LotStoppingPlan(model, 20, 0.95, 0.05, 0.5)
        out = lot_stopping_analysis(plan)
        table = lot_stopping_table(plan)
        rng = random.Random(20261203)
        lots = 20_000
        acc = consumer = producer = 0
        items = 0.0
        for _ in range(lots):
            p = rng.betavariate(1.0, 9.0)
            status = [rng.random() < p for _ in range(30)]
            conform = sum(status) <= 3
            n = j = 0
            while True:
                act = table.action[n][j]
                if act != "continue":
                    break
                flagged = rng.random() < (0.9 if status[n] else 0.05)
                n += 1
                j += flagged
            items += n
            if act == "accept":
                acc += 1
                consumer += not conform
            else:
                producer += conform
        checks = (
            (out.probability_accept, acc / lots),
            (out.consumer_risk, consumer / lots),
            (out.producer_risk, producer / lots),
        )
        for want, p in checks:
            se = math.sqrt(max(want * (1.0 - want), 1e-6) / lots)
            self.assertLess(abs(want - p), 4.0 * se)
        # the sample size is bounded by 20, its standard error by 20 / sqrt(lots)
        self.assertLess(
            abs(out.expected_items - items / lots), 4.0 * 20.0 / math.sqrt(lots) / 2.0
        )

    def test_simulation_at_a_fixed_fraction(self) -> None:
        """A seeded simulation at fixed ``p`` agrees with the characteristic."""
        model = LotInspectionModel(30, 3, 1.0, 9.0, 0.9, 0.05)
        plan = LotStoppingPlan(model, 20, 0.95, 0.05, 0.5)
        table = lot_stopping_table(plan)
        rng = random.Random(11)
        lots, p = 20_000, 0.12
        theta = 0.05 + 0.85 * p
        acc = 0
        items = 0.0
        for _ in range(lots):
            n = j = 0
            while table.action[n][j] == "continue":
                j += rng.random() < theta
                n += 1
            items += n
            acc += table.action[n][j] == "accept"
        got = lot_stopping_operating_characteristic(plan, p)
        se = math.sqrt(got[0] * (1.0 - got[0]) / lots)
        self.assertLess(abs(got[0] - acc / lots), 4.0 * se)
        self.assertLess(abs(got[2] - items / lots), 4.0 * 20.0 / math.sqrt(lots) / 2.0)


if __name__ == "__main__":
    unittest.main()
