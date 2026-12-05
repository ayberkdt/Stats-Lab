"""Computable sample size rules of a preregistration (ADR-0460, row MR-12-09).

Tests of ``uncertis.core.campaign_report.evaluate_sample_size_rule`` and of
the way ``Preregistration`` carries and ``check_preregistration`` re-evaluates
a rule:

- the normal-theory half-width rule of a mean (hand values and a closed form
  written out here);
- the exact Clopper-Pearson rule of a proportion, checked against a search in
  exact integer arithmetic that finds each limit by bisection on a dyadic
  grid (an independent route: the module compares binomial tails and never
  searches for a limit), and against the beta-quantile interval of
  ``stats.inference`` for larger sizes;
- the zero-failure rule, checked against a ``Fraction`` search, an exact tie
  and the two existing implementations of the same count;
- a rule that is changed changes the digest and is refused, and a declared
  size that the rule does not give is refused.

Expected values come from hand derivations, exact integer or ``Fraction``
arithmetic, or the beta-quantile route; never from the module under test.

References:
    Requirement row MR-12-09 of
    ``docs/research/math-infrastructure-progress.md``.

"""

from __future__ import annotations

import math
import unittest
from decimal import Decimal, localcontext
from fractions import Fraction
from math import comb
from typing import Any

from uncertis.core import (
    SAMPLE_SIZE_RULE_KEY,
    CampaignReport,
    CampaignReportError,
    Preregistration,
    PreregistrationError,
    check_preregistration,
    evaluate_sample_size_rule,
)
from uncertis.engineering.reliability import success_run_sample_size
from uncertis.stats.inference import (
    clopper_pearson_interval,
    zero_failure_sample_size,
)

RUN_STARTED = "2026-12-05T09:00:00+00:00"
GRID_BITS = 44


def _rule(kind: str, **fields: Any) -> dict[str, Any]:
    """Return a rule of the given kind with a placeholder declared size.

    Args:
        kind: Rule kind.
        **fields: Inputs of the kind and optionally ``n``.

    Returns:
        The rule as plain data.

    References:
        No mathematical equation is evaluated.

    """
    rule: dict[str, Any] = {"kind": kind, "n": 1}
    rule.update(fields)
    return rule


def _proportion(**fields: Any) -> dict[str, Any]:
    """Return a ``proportion_clopper_pearson`` rule (two sided, worst case).

    Args:
        **fields: Fields that replace the defaults.

    Returns:
        The rule.

    References:
        No mathematical equation is evaluated.

    """
    base: dict[str, Any] = {
        "half_width": 0.1,
        "level": 0.95,
        "sides": 2,
        "planning": "worst",
    }
    base.update(fields)
    return _rule("proportion_clopper_pearson", **base)


def _tail_le(n: int, k: int, numerator: int) -> Fraction:
    """Return ``P(X <= k)`` for ``X ~ Binomial(n, numerator / 2**GRID_BITS)``.

    Args:
        n: Trials.
        k: Count.
        numerator: Integer such that ``p = numerator / 2**GRID_BITS``.

    Returns:
        The exact probability.

    References:
        No mathematical equation is evaluated.

    """
    top = 1 << GRID_BITS
    total = sum(
        comb(n, j) * numerator**j * (top - numerator) ** (n - j) for j in range(k + 1)
    )
    return Fraction(total, top**n)


def _exact_limits(n: int, x: int, tail: Fraction) -> tuple[Fraction, Fraction]:
    """Return rational brackets of the exact one-sided Clopper-Pearson limits.

    The upper limit solves ``P(X <= x; U) = tail`` and the lower limit
    ``P(X >= x; L) = tail``; each is found by bisection on the dyadic grid.
    Each returned value is the grid point just on the *conservative* side of
    the root (upper rounded up, lower rounded down), so a margin computed from
    it is never smaller than the true one, and the error is below
    ``2**-GRID_BITS``.

    Args:
        n: Trials.
        x: Successes.
        tail: The one-sided tail probability.

    Returns:
        ``(lower, upper)``; ``0`` and ``1`` at the ends.

    References:
        [EQ-INF-CI-CP-002]. Bisection written here.

    """
    top = 1 << GRID_BITS
    if x == n:
        upper = Fraction(1)
    else:
        lo, hi = 0, top  # P(X<=x; lo/top) > tail >= P(X<=x; hi/top)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if _tail_le(n, x, mid) > tail:
                lo = mid
            else:
                hi = mid
        upper = Fraction(hi, top)
    if x == 0:
        lower = Fraction(0)
    else:
        lo, hi = 0, top  # P(X>=x; lo/top) <= tail < P(X>=x; hi/top)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if 1 - _tail_le(n, x - 1, mid) <= tail:
                lo = mid
            else:
                hi = mid
        lower = Fraction(lo, top)
    return lower, upper


def _exact_met(
    n: int, x: int, level: Fraction, sides: int, half_width: Fraction
) -> bool:
    """Return whether the exact limits at ``x`` of ``n`` meet the half-width.

    Args:
        n: Trials.
        x: Successes.
        level: Confidence level.
        sides: One or two.
        half_width: The target.

    Returns:
        ``True`` when ``U - x/n`` (and, for two sides, ``x/n - L``) is at most
        ``half_width``.

    References:
        [EQ-INF-CI-CP-002].

    """
    tail = (1 - level) / sides
    lower, upper = _exact_limits(n, x, tail)
    phat = Fraction(x, n)
    if upper - phat > half_width:
        return False
    return sides == 1 or phat - lower <= half_width


def _exact_size(
    level: float, sides: int, half_width: float, planning: object, limit: int
) -> int:
    """Return the smallest ``n`` by the exact search, scanning from 1.

    Args:
        level: Confidence level.
        sides: One or two.
        half_width: The target.
        planning: ``"worst"`` or a proportion.
        limit: Largest ``n`` tried.

    Returns:
        The smallest size that meets the target.

    References:
        [EQ-INF-CI-CP-002].

    """
    for n in range(1, limit + 1):
        if planning == "worst":
            counts = range(n + 1)
        else:
            assert isinstance(planning, (int, float))
            counts = [
                min(n, math.floor(Fraction(n) * Fraction(planning) + Fraction(1, 2)))
            ]
        if all(
            _exact_met(n, x, Fraction(level), sides, Fraction(half_width))
            for x in counts
        ):
            return n
    raise AssertionError("no size found")


class MeanHalfWidthTests(unittest.TestCase):
    """Normal theory: ``n = ceil((z sigma / h)^2)``."""

    def test_hand_values(self) -> None:
        """Known answers: z(0.975) = 1.959964 and z(0.995) = 2.575829."""
        # (1.959964 * 2 / 0.5)^2 = 61.4628..., so 62; at 61 the half-width is
        # 1.959964 * 2 / sqrt(61) = 0.50189 > 0.5.
        self.assertEqual(
            evaluate_sample_size_rule(
                _rule("mean_half_width", sigma=2.0, half_width=0.5, level=0.95)
            ),
            62,
        )
        # (2.575829 / 0.1)^2 = 663.4897..., so 664.
        self.assertEqual(
            evaluate_sample_size_rule(
                _rule("mean_half_width", sigma=1.0, half_width=0.1, level=0.99)
            ),
            664,
        )

    def test_closed_form_with_literal_quantile(self) -> None:
        """The size is the least n with z sigma / sqrt(n) <= h, z written out."""
        z = {0.9: 1.6448536269514722, 0.95: 1.959963984540054}
        for level, quantile in z.items():
            for sigma, h in ((1.0, 0.3), (3.5, 0.2), (0.04, 0.001), (10.0, 7.0)):
                with self.subTest(level=level, sigma=sigma, h=h):
                    n = evaluate_sample_size_rule(
                        _rule("mean_half_width", sigma=sigma, half_width=h, level=level)
                    )
                    self.assertLessEqual(quantile * sigma / math.sqrt(n), h)
                    if n > 1:
                        self.assertGreater(quantile * sigma / math.sqrt(n - 1), h)

    def test_scaling(self) -> None:
        """Halving the half-width quadruples n (up to the rounding)."""
        small = evaluate_sample_size_rule(
            _rule("mean_half_width", sigma=1.0, half_width=0.2, level=0.95)
        )
        large = evaluate_sample_size_rule(
            _rule("mean_half_width", sigma=1.0, half_width=0.1, level=0.95)
        )
        self.assertLessEqual(abs(large - 4 * small), 4)


class ZeroFailureTests(unittest.TestCase):
    """``n >= ln(1 - c) / ln(1 - p)``."""

    def test_hand_values_and_tie(self) -> None:
        """ln(0.05)/ln(0.99) = 298.07 gives 299; an exact tie is accepted."""
        self.assertEqual(
            evaluate_sample_size_rule(
                _rule("zero_failure", confidence=0.95, violation_level=0.01)
            ),
            299,
        )
        # p = 1/4, 1 - c = 27/64 (both exact binary fractions): (3/4)^3 = 27/64
        # holds with equality, so n = 3, not 4.
        self.assertEqual(
            evaluate_sample_size_rule(
                _rule("zero_failure", confidence=1 - 27 / 64, violation_level=0.25)
            ),
            3,
        )

    def test_fraction_search(self) -> None:
        """The least n with (1 - p)^n <= 1 - c, in exact rational arithmetic."""
        for confidence in (0.5, 0.9, 0.95, 0.99, 0.999):
            for p in (0.3, 0.1, 0.05, 0.01, 0.001):
                with self.subTest(confidence=confidence, p=p):
                    survival = 1 - Fraction(p)
                    alpha = 1 - Fraction(confidence)
                    # Start from the logarithmic quotient, then settle the
                    # last integer in exact arithmetic (both neighbours).
                    n = max(1, math.ceil(math.log(float(alpha)) / math.log(1 - p)))
                    while n > 1 and survival ** (n - 1) <= alpha:
                        n -= 1
                    while survival**n > alpha:
                        n += 1
                    got = evaluate_sample_size_rule(
                        _rule("zero_failure", confidence=confidence, violation_level=p)
                    )
                    self.assertEqual(got, n)

    def test_agrees_with_the_existing_implementations(self) -> None:
        """Same count as ``zero_failure_sample_size`` and the success run size."""
        for confidence, p in ((0.95, 0.01), (0.9, 0.05), (0.99, 0.002)):
            got = evaluate_sample_size_rule(
                _rule("zero_failure", confidence=confidence, violation_level=p)
            )
            self.assertEqual(got, zero_failure_sample_size(confidence, p))
            self.assertEqual(got, success_run_sample_size(1 - p, confidence))

    def test_tiny_violation_levels_agree_between_the_two_routes(self) -> None:
        """At 1e-17 and 1e-18 the rule and the public function return one count.

        Past ``2^53`` the count is a float-resolution answer; it is checked
        against a 60-digit decimal evaluation of ``ln(alpha) / ln(1 - p)``.
        """
        for confidence in (0.95, 0.99):
            for p in (1e-17, 1e-18):
                with self.subTest(confidence=confidence, p=p):
                    got = evaluate_sample_size_rule(
                        _rule("zero_failure", confidence=confidence, violation_level=p)
                    )
                    self.assertEqual(got, zero_failure_sample_size(confidence, p))
                    with localcontext() as context:
                        context.prec = 60
                        alpha = Decimal(1) - Decimal(confidence)
                        survival = Decimal(1) - Decimal(p)
                        exact = alpha.ln() / survival.ln()
                    self.assertLess(abs(Decimal(got) - exact) / exact, Decimal("1e-14"))

    def test_equals_the_proportion_rule_without_failures(self) -> None:
        """Zero failures: U(0) <= p is (1 - p)^n <= alpha, the same size."""
        for confidence, p in ((0.95, 0.1), (0.9, 0.05)):
            zero = evaluate_sample_size_rule(
                _rule("zero_failure", confidence=confidence, violation_level=p)
            )
            exact = evaluate_sample_size_rule(
                _proportion(half_width=p, level=confidence, sides=1, planning=0)
            )
            self.assertEqual(zero, exact)


class ProportionRuleTests(unittest.TestCase):
    """Exact Clopper-Pearson rule against independent exact searches."""

    def test_small_cases_against_exact_integer_search(self) -> None:
        """Smallest n by exact bisection of both limits equals the rule's n."""
        cases: tuple[tuple[float, int, float, object], ...] = (
            (0.9, 2, 0.25, "worst"),
            (0.8, 1, 0.2, "worst"),
            (0.9, 2, 0.2, 0.5),
            (0.95, 1, 0.15, 0.1),
            (0.9, 1, 0.1, 0.0),
            (0.9, 2, 0.15, 0.3),
        )
        for level, sides, h, planning in cases:
            with self.subTest(level=level, sides=sides, h=h, planning=planning):
                expected = _exact_size(level, sides, h, planning, 60)
                got = evaluate_sample_size_rule(
                    _proportion(
                        level=level, sides=sides, half_width=h, planning=planning
                    )
                )
                self.assertEqual(got, expected)

    def test_margin_is_not_monotone_in_n(self) -> None:
        """The first n that meets the target need not start a run of sizes.

        One side, 90%, h = 0.1, planned proportion 0.1: the exact search shows
        that n = 34 meets the target and n = 35 does not (the planned count
        rounds from 3.5 to 4 and the upper limit moves away). The rule
        returns the first size, as documented, and the record declares it.
        """

        def met(n: int) -> bool:
            """Exact check at the planned count floor(n/10 + 1/2)."""
            x = min(n, math.floor(Fraction(n, 10) + Fraction(1, 2)))
            return _exact_met(n, x, Fraction(0.9), 1, Fraction(0.1))

        self.assertTrue(met(34))
        self.assertFalse(met(35))
        self.assertFalse(any(met(n) for n in range(1, 34)))
        got = evaluate_sample_size_rule(
            _proportion(level=0.9, sides=1, half_width=0.1, planning=0.1)
        )
        self.assertEqual(got, 34)

    def test_larger_case_against_beta_quantile_interval(self) -> None:
        """Two sided, 95%, h = 0.1: the beta-quantile interval agrees at n and n - 1.

        The exact interval of ``stats.inference`` (beta quantiles by root
        search) has both margins at most h for every count at the rule's n,
        and at n - 1 some count has a margin above h; the middle counts are
        where the margin is largest.
        """
        n = evaluate_sample_size_rule(_proportion())

        def worst(size: int) -> float:
            """Largest margin over all counts, from the beta-quantile interval."""
            result = 0.0
            for x in range(size + 1):
                interval = clopper_pearson_interval(x, size, confidence=0.95)
                phat = x / size
                result = max(result, interval.upper - phat, phat - interval.lower)
            return result

        self.assertLessEqual(worst(n), 0.1 + 1e-9)
        self.assertGreater(worst(n - 1), 0.1 - 1e-9)
        self.assertGreater(worst(n - 1), 0.1)
        # No smaller size meets the target: for each smaller size some count
        # in a window below the middle (the margins are symmetric in x and
        # n - x) has a margin above h.
        for size in range(1, n):
            worst_margin = 0.0
            for x in range(max(0, size // 2 - 12), size // 2 + 1):
                interval = clopper_pearson_interval(x, size, confidence=0.95)
                phat = x / size
                worst_margin = max(
                    worst_margin, interval.upper - phat, phat - interval.lower
                )
            self.assertGreater(worst_margin, 0.1, msg=f"size {size}")

    def test_one_sided_planning_value_against_beta_quantile(self) -> None:
        """Upper margin at the planned count: beta quantile at n and n - 1."""
        rule = _proportion(sides=1, half_width=0.02, planning=0.1, level=0.9)
        n = evaluate_sample_size_rule(rule)

        def margin(size: int) -> float:
            """Upper limit minus x / n at x = floor(size * 0.1 + 1/2)."""
            x = min(size, math.floor(size * 0.1 + 0.5))
            # one-sided 90%: the upper end of the two-sided 80% interval
            return clopper_pearson_interval(x, size, confidence=0.8).upper - x / size

        self.assertLessEqual(margin(n), 0.02 + 1e-9)
        self.assertTrue(
            any(margin(m) > 0.02 for m in range(max(1, n - 12), n)),
            "a size just below n must fail the target",
        )
        self.assertTrue(all(margin(m) > 0.02 for m in range(1, min(n, 40))))
        # No size below n meets the target (the whole range, not a window).
        self.assertTrue(all(margin(m) > 0.02 for m in range(1, n)))

    def test_max_n_is_enforced(self) -> None:
        """A rule that no size up to max_n meets is an error."""
        with self.assertRaises(CampaignReportError):
            evaluate_sample_size_rule(_proportion(max_n=20))

    def test_rule_is_validated(self) -> None:
        """Unknown kind, missing or unknown field, bad range, bad n."""
        good = _proportion()
        bad_rules: list[dict[str, Any]] = [
            {**good, "kind": "power"},
            {k: v for k, v in good.items() if k != "sides"},
            {**good, "extra": 1},
            {**good, "sides": 3},
            {**good, "sides": 2.0},
            {**good, "sides": True},
            {**good, "level": 1.0},
            {**good, "half_width": 0.0},
            {**good, "planning": 1.5},
            {**good, "planning": "best"},
            {**good, "n": 0},
            {**good, "n": True},
            {**good, "max_n": 0},
            _rule("mean_half_width", sigma=-1.0, half_width=0.1, level=0.9),
            _rule("zero_failure", confidence=0.95),
        ]
        for rule in bad_rules:
            with self.subTest(rule=rule):
                with self.assertRaises(CampaignReportError):
                    evaluate_sample_size_rule(rule)


def _record(rule: dict[str, Any], **changes: Any) -> Preregistration:
    """Return a preregistration that carries ``rule``.

    Args:
        rule: The computable rule.
        **changes: Fields to override.

    Returns:
        The record.

    References:
        No mathematical equation is evaluated.

    """
    fields: dict[str, Any] = {
        "prereg_id": "PR-RULE",
        "hypothesis": "the nominal 95% interval covers the truth in 93% of runs",
        "estimator": "empirical coverage over independent replications",
        "sample_size_rule": "Clopper-Pearson half-width at most 0.1 at 95%",
        "stopping_rule": "fixed sample",
        "decision_rule": "pass when the lower bound is at least 0.93",
        "registered_at": "2026-12-05T08:00:00+00:00",
        "parameters": {
            "level": 0.95,
            "seeds": [1, 2],
            SAMPLE_SIZE_RULE_KEY: rule,
        },
    }
    fields.update(changes)
    return Preregistration(**fields)


def _cited(record: Preregistration) -> CampaignReport:
    """Return a small report that cites ``record`` and claims its target.

    Args:
        record: The preregistration.

    Returns:
        The report.

    References:
        No mathematical equation is evaluated.

    """
    report = CampaignReport(
        case_id="T-RULE",
        title="toy",
        command="python toy.py",
        seed_lineage={"root_seed": 1},
    )
    return report.with_preregistration(record, run_started_at=RUN_STARTED)


class RuleInRecordTests(unittest.TestCase):
    """A record carries a rule; the check re-evaluates it."""

    def test_declared_size_equal_to_the_rule_passes(self) -> None:
        """The check returns the recomputed size."""
        for rule in (
            _rule("mean_half_width", sigma=2.0, half_width=0.5, level=0.95),
            _rule("zero_failure", confidence=0.95, violation_level=0.01),
            _proportion(half_width=0.2),
        ):
            with self.subTest(kind=rule["kind"]):
                size = evaluate_sample_size_rule(rule)
                record = _record({**rule, "n": size})
                self.assertEqual(record.computed_sample_size(), size)
                outcome = check_preregistration(_cited(record), record)
                self.assertEqual(outcome.sample_size, size)
                self.assertTrue(outcome.time_order_checked)
                again = Preregistration.from_json(record.canonical_json())
                self.assertEqual(again.digest(), record.digest())

    def test_wrong_declared_size_is_refused(self) -> None:
        """A size above or below the rule's is refused, with both numbers."""
        rule = _rule("zero_failure", confidence=0.95, violation_level=0.01)
        for declared in (298, 300, 1000):
            with self.subTest(declared=declared):
                record = _record({**rule, "n": declared})
                with self.assertRaises(PreregistrationError) as raised:
                    check_preregistration(_cited(record), record)
                self.assertIn("n = 299", str(raised.exception))
                self.assertIn(f"n = {declared}", str(raised.exception))

    def test_changed_rule_changes_the_digest_and_is_refused(self) -> None:
        """Changing one input after the report cited the digest is refused."""
        rule = _rule("mean_half_width", sigma=2.0, half_width=0.5, level=0.95, n=62)
        record = _record(rule)
        report = _cited(record)
        self.assertEqual(check_preregistration(report, record).sample_size, 62)
        for field, value in (("sigma", 2.1), ("half_width", 0.6), ("level", 0.9)):
            with self.subTest(field=field):
                changed = _record({**rule, field: value})
                self.assertNotEqual(changed.digest(), record.digest())
                with self.assertRaises(PreregistrationError) as raised:
                    check_preregistration(report, changed)
                self.assertIn("changed", str(raised.exception))
        # Changing the kind or the declared size is a change of the record too.
        for other in (
            {**rule, "n": 63},
            _rule("zero_failure", confidence=0.95, violation_level=0.01, n=62),
        ):
            changed = _record(other)
            self.assertNotEqual(changed.digest(), record.digest())
            with self.assertRaises(PreregistrationError):
                check_preregistration(report, changed)

    def test_a_record_registered_again_with_a_wrong_size_is_refused(self) -> None:
        """Even when the new digest is cited, an inconsistent size is refused."""
        record = _record(
            _rule("mean_half_width", sigma=2.0, half_width=0.5, level=0.95, n=40)
        )
        with self.assertRaises(PreregistrationError) as raised:
            check_preregistration(_cited(record), record)
        self.assertIn("n = 62", str(raised.exception))

    def test_unevaluable_rule_is_refused_by_the_check(self) -> None:
        """A proportion rule no size up to max_n meets is a refusal."""
        record = _record(_proportion(max_n=20, n=20))
        with self.assertRaises(PreregistrationError):
            check_preregistration(_cited(record), record)

    def test_malformed_rule_is_refused_at_construction(self) -> None:
        """The structure is checked when the record is built."""
        with self.assertRaises(CampaignReportError):
            _record(_rule("mean_half_width", sigma=1.0, half_width=0.5))
        with self.assertRaises(CampaignReportError):
            _record("n = 62")  # type: ignore[arg-type]

    def test_record_without_a_rule_is_unchanged(self) -> None:
        """No rule, no recomputation: the outcome has no size."""
        record = _record(_rule("zero_failure", confidence=0.9, violation_level=0.1))
        plain = Preregistration(
            record.prereg_id,
            record.hypothesis,
            record.estimator,
            record.sample_size_rule,
            record.stopping_rule,
            record.decision_rule,
            record.registered_at,
            {"level": 0.95, "seeds": [1, 2]},
        )
        self.assertIsNone(plain.computed_sample_size())
        self.assertIsNone(check_preregistration(_cited(plain), plain).sample_size)


if __name__ == "__main__":
    unittest.main()
