"""Tests for the one-sided exact binomial bound and two-phase importance sampling.

The expected values come from closed forms recomputed here, exact
``fractions.Fraction`` enumeration of the discrete fixtures, and the binomial
distribution function written out with ``math.comb``. Monte Carlo checks use
a fixed seed and a stated number of standard errors.

References:
    [EQ-INF-CI-CP-002], [EQ-MC-IS-002], [EQ-MC-IS-003]. No mathematical
    equation is evaluated by the test scaffolding.

"""

from __future__ import annotations

import itertools
import math
import random
import statistics
import unittest
from decimal import Decimal, getcontext
from fractions import Fraction

from uncertis.stats.inference import clopper_pearson_bound, clopper_pearson_interval
from uncertis.uq.monte_carlo import (
    DefensiveMixture,
    TwoPhaseImportanceResult,
    check_selection_support,
    defensive_mixture,
    estimate_importance_sampling,
    estimate_two_phase_importance,
    two_phase_contribution,
)


def binomial_cdf(k: int, n: int, p: float) -> float:
    """Return ``P(X <= k)`` for ``X ~ Binomial(n, p)`` by direct summation.

    Args:
        k: Largest count included.
        n: Number of trials.
        p: Success probability.

    Returns:
        The distribution function value.

    References:
        [EQ-INF-CI-CP-002]. The binomial mass function is summed directly.

    """
    return math.fsum(
        math.comb(n, i) * p**i * (1.0 - p) ** (n - i) for i in range(k + 1)
    )


class ClopperPearsonBoundTests(unittest.TestCase):
    """AF-12: the exact one-sided limit and its semantics."""

    def test_af_12_zero_successes_closed_form(self) -> None:
        """Zero events in 1000 trials give ``1 - 0.05^(1/1000)``."""
        bound = clopper_pearson_bound(0, 1000)
        self.assertAlmostEqual(bound, 1.0 - 0.05 ** (1.0 / 1000.0), delta=1e-12)
        self.assertAlmostEqual(bound, -math.expm1(math.log(0.05) / 1000.0), delta=1e-12)
        self.assertAlmostEqual(bound, 0.00299125, places=8)

    def test_af_12_zero_successes_is_not_zero(self) -> None:
        """No observed event does not give a zero bound."""
        self.assertGreater(clopper_pearson_bound(0, 10**6), 0.0)
        self.assertAlmostEqual(
            clopper_pearson_bound(0, 10**6),
            -math.expm1(math.log(0.05) / 10**6),
            delta=1e-12,
        )

    def test_af_12_zero_trials_refused(self) -> None:
        """A bound from no trials is refused for both sides."""
        for side in ("upper", "lower"):
            with self.assertRaises(ValueError):
                clopper_pearson_bound(0, 0, side=side)

    def test_af_12_all_successes_lower_closed_form(self) -> None:
        """All successes give the lower limit ``alpha^(1/n)``."""
        for trials, confidence in ((5, 0.95), (40, 0.9), (1000, 0.99)):
            alpha = 1.0 - confidence
            self.assertAlmostEqual(
                clopper_pearson_bound(
                    trials, trials, confidence=confidence, side="lower"
                ),
                alpha ** (1.0 / trials),
                delta=1e-12,
            )

    def test_af_12_closed_forms_at_very_large_n(self) -> None:
        """The edge closed forms keep relative accuracy at n = 1e9 and 1e12."""
        getcontext().prec = 60
        alpha = Decimal(1) - Decimal("0.95")
        for trials in (10**9, 10**12):
            root = (alpha.ln() / trials).exp()
            upper = float(1 - root)
            lower = float(root)
            got_upper = clopper_pearson_bound(0, trials)
            got_lower = clopper_pearson_bound(trials, trials, side="lower")
            self.assertLess(abs(got_upper - upper) / upper, 1e-12)
            self.assertLess(abs(got_lower - lower) / lower, 1e-12)

    def test_af_12_relation_needs_confidence_above_one_half(self) -> None:
        """Below one half the bound exists and the interval of 2c - 1 does not."""
        self.assertGreater(clopper_pearson_bound(3, 20, confidence=0.3), 0.0)
        with self.assertRaises(ValueError):
            clopper_pearson_interval(3, 20, confidence=2.0 * 0.3 - 1.0)

    def test_af_12_trivial_ends(self) -> None:
        """The upper limit at ``x = n`` and the lower limit at ``x = 0`` are trivial."""
        self.assertEqual(clopper_pearson_bound(7, 7), 1.0)
        self.assertEqual(clopper_pearson_bound(0, 7, side="lower"), 0.0)

    def test_af_12_defining_equation(self) -> None:
        """The limits solve the binomial tail equations written out directly."""
        for successes, trials, confidence in (
            (3, 20, 0.9),
            (1, 12, 0.95),
            (10, 40, 0.99),
            (19, 20, 0.95),
        ):
            level = 1.0 - confidence
            upper = clopper_pearson_bound(successes, trials, confidence=confidence)
            self.assertAlmostEqual(
                binomial_cdf(successes, trials, upper), level, delta=1e-12
            )
            lower = clopper_pearson_bound(
                successes, trials, confidence=confidence, side="lower"
            )
            upper_tail = 1.0 - binomial_cdf(successes - 1, trials, lower)
            self.assertAlmostEqual(upper_tail, level, delta=1e-12)

    def test_af_12_one_sided_equals_two_sided_endpoint(self) -> None:
        """A one-sided limit at ``c`` is the endpoint of the interval at ``2c - 1``."""
        for successes, trials in ((0, 50), (2, 50), (25, 50), (49, 50)):
            for confidence in (0.9, 0.95, 0.975):
                two_sided = clopper_pearson_interval(
                    successes, trials, confidence=2.0 * confidence - 1.0
                )
                self.assertAlmostEqual(
                    clopper_pearson_bound(successes, trials, confidence=confidence),
                    two_sided.upper,
                    delta=1e-12,
                )
                self.assertAlmostEqual(
                    clopper_pearson_bound(
                        successes, trials, confidence=confidence, side="lower"
                    ),
                    two_sided.lower,
                    delta=1e-12,
                )

    def test_af_12_one_sided_is_not_the_two_sided_at_same_level(self) -> None:
        """The 95 percent one-sided limit is below the 95 percent two-sided one."""
        self.assertLess(
            clopper_pearson_bound(0, 1000),
            clopper_pearson_interval(0, 1000, confidence=0.95).upper,
        )

    def test_af_12_coverage_at_least_nominal(self) -> None:
        """The exact coverage of the upper limit is at least the confidence."""
        trials = 25
        confidence = 0.95
        limits = [
            clopper_pearson_bound(k, trials, confidence=confidence)
            for k in range(trials + 1)
        ]
        self.assertEqual(limits, sorted(limits))
        for step in range(1, 400):
            p = step / 400.0
            coverage = math.fsum(
                math.comb(trials, k) * p**k * (1.0 - p) ** (trials - k)
                for k, limit in enumerate(limits)
                if limit >= p
            )
            self.assertGreaterEqual(coverage, confidence - 1e-9)

    def test_af_12_invalid_arguments(self) -> None:
        """Domains and types are refused."""
        with self.assertRaises(ValueError):
            clopper_pearson_bound(6, 5)
        with self.assertRaises(ValueError):
            clopper_pearson_bound(0, 5, confidence=1.0)
        with self.assertRaises(ValueError):
            clopper_pearson_bound(0, 5, confidence=0.0)
        with self.assertRaises(ValueError):
            clopper_pearson_bound(0, 5, side="both")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            clopper_pearson_bound(1.5, 5)  # type: ignore[arg-type]

    def test_af_12_interval_unchanged(self) -> None:
        """The two-sided interval keeps its closed form at zero successes."""
        interval = clopper_pearson_interval(0, 100, confidence=0.95)
        self.assertEqual(interval.lower, 0.0)
        self.assertAlmostEqual(
            interval.upper, 1.0 - 0.025 ** (1.0 / 100.0), delta=1e-12
        )


# Fixture AF-13 as exact data. z in {0, 1}; target p, proposal q, cheap L = 0,
# expensive H = z, selection probability s(z).
P = (Fraction(9, 10), Fraction(1, 10))
Q = (Fraction(1, 2), Fraction(1, 2))
S = (Fraction(1, 4), Fraction(1, 2))
H = (Fraction(0), Fraction(1))
L0 = (Fraction(0), Fraction(0))


def enumerate_outcomes(
    low: tuple[Fraction, Fraction],
) -> list[tuple[Fraction, Fraction]]:
    """Enumerate ``(probability, term)`` over ``(z, B)`` with exact fractions.

    Args:
        low: Cheap-model values at ``z = 0`` and ``z = 1``.

    Returns:
        The four outcomes of the pair ``(z, B)`` with their probabilities and
        the term ``w (L + B (H - L) / s)``, evaluated from the definition.

    References:
        [EQ-MC-IS-002]. The definition of the term is evaluated per outcome.

    """
    outcomes = []
    for z, b in itertools.product((0, 1), (0, 1)):
        weight = P[z] / Q[z]
        probability = Q[z] * (S[z] if b else 1 - S[z])
        term = weight * (low[z] + b * (H[z] - low[z]) / S[z])
        outcomes.append((probability, term))
    return outcomes


def library_outcomes(
    low: tuple[Fraction, Fraction],
) -> list[tuple[Fraction, Fraction]]:
    """Enumerate ``(probability, term)`` with the term taken from the library.

    The probabilities are exact fractions; the term of every outcome
    ``(z, B)`` is the value of ``two_phase_contribution`` converted to an
    exact fraction (it is a float, so comparisons use a tolerance).

    Args:
        low: Cheap-model values at ``z = 0`` and ``z = 1``.

    Returns:
        The four outcomes with library terms.

    References:
        [EQ-MC-IS-002]. The function under test is called per outcome.

    """
    outcomes = []
    for z, b in itertools.product((0, 1), (0, 1)):
        probability = Q[z] * (S[z] if b else 1 - S[z])
        term = two_phase_contribution(
            float(P[z] / Q[z]), float(low[z]), float(H[z]), bool(b), float(S[z])
        )
        outcomes.append((probability, Fraction(term)))
    return outcomes


def moments(outcomes: list[tuple[Fraction, Fraction]]) -> tuple[Fraction, Fraction]:
    """Return the exact mean and variance of a finite law.

    Args:
        outcomes: Pairs of probability and value summing to one.

    Returns:
        ``(mean, variance)`` as fractions.

    References:
        No mathematical equation of the library is evaluated; the moments are
        the definitions of mean and variance.

    """
    assert sum(p for p, _ in outcomes) == 1
    mean = Fraction(sum(p * t for p, t in outcomes))
    second = Fraction(sum(p * t * t for p, t in outcomes))
    return mean, second - mean * mean


def target_sampler(generator: random.Random) -> float:
    """Draw ``z`` from the AF-13 target ``p = (0.9, 0.1)``.

    Args:
        generator: Random generator.

    Returns:
        ``0.0`` or ``1.0``.

    References:
        [EQ-MC-IS-001]. No mathematical equation is evaluated.

    """
    return 1.0 if generator.random() < 0.1 else 0.0


def auxiliary_sampler(generator: random.Random) -> float:
    """Draw ``z`` from the AF-13 auxiliary law ``r = (0.1, 0.9)``.

    Args:
        generator: Random generator.

    Returns:
        ``0.0`` or ``1.0``.

    References:
        [EQ-MC-IS-003]. No mathematical equation is evaluated.

    """
    return 1.0 if generator.random() < 0.9 else 0.0


def p_density(z: float) -> float:
    """Return the AF-13 target mass at ``z``.

    Args:
        z: Zero or one.

    Returns:
        ``0.9`` at zero and ``0.1`` at one.

    References:
        [EQ-MC-IS-001]. No mathematical equation is evaluated.

    """
    return 0.1 if z == 1.0 else 0.9


def r_density(z: float) -> float:
    """Return the AF-13 auxiliary mass at ``z``.

    Args:
        z: Zero or one.

    Returns:
        ``0.9`` at one and ``0.1`` at zero.

    References:
        [EQ-MC-IS-003]. No mathematical equation is evaluated.

    """
    return 0.9 if z == 1.0 else 0.1


def q_density(z: float) -> float:
    """Return the AF-13 proposal mass ``1/2`` at either point.

    Args:
        z: Zero or one.

    Returns:
        One half.

    References:
        [EQ-MC-IS-001]. No mathematical equation is evaluated.

    """
    return 0.5


def q_sampler(generator: random.Random) -> float:
    """Draw ``z`` from the AF-13 proposal, a fair coin.

    Args:
        generator: Random generator.

    Returns:
        ``0.0`` or ``1.0``.

    References:
        [EQ-MC-IS-001]. No mathematical equation is evaluated.

    """
    return 1.0 if generator.random() < 0.5 else 0.0


def low_zero(z: float) -> float:
    """Return the cheap model of AF-13, identically zero.

    Args:
        z: Draw.

    Returns:
        Zero.

    References:
        [EQ-MC-IS-002]. No mathematical equation is evaluated.

    """
    return 0.0


def high_identity(z: float) -> float:
    """Return the expensive model of AF-13, ``H(z) = z``.

    Args:
        z: Draw.

    Returns:
        The draw.

    References:
        [EQ-MC-IS-002]. No mathematical equation is evaluated.

    """
    return z


def selection(z: float) -> float:
    """Return the AF-13 selection probability, ``1/4`` at zero and ``1/2`` at one.

    Args:
        z: Draw.

    Returns:
        The selection probability.

    References:
        [EQ-MC-IS-002]. No mathematical equation is evaluated.

    """
    return 0.5 if z == 1.0 else 0.25


class TwoPhaseExactTests(unittest.TestCase):
    """AF-13: exact enumeration of the four outcomes."""

    def test_af_13_exact_moments(self) -> None:
        """The corrected term has mean 1/10 and variance 3/100."""
        outcomes = enumerate_outcomes(L0)
        mean, variance = moments(outcomes)
        self.assertEqual(mean, Fraction(1, 10))
        self.assertEqual(variance, Fraction(3, 100))
        nonzero = [(p, t) for p, t in outcomes if t != 0]
        self.assertEqual(nonzero, [(Fraction(1, 4), Fraction(2, 5))])

    def test_af_13_library_terms_give_the_exact_moments(self) -> None:
        """The library term on every outcome reproduces mean and variance."""
        for low, variance in (
            (L0, Fraction(3, 100)),
            ((Fraction(1, 3), Fraction(1, 4)), None),
        ):
            mean, var = moments(library_outcomes(low))
            exact_mean, exact_var = moments(enumerate_outcomes(low))
            self.assertAlmostEqual(float(mean), 0.1, delta=1e-15)
            self.assertAlmostEqual(float(var), float(exact_var), delta=1e-15)
            if variance is not None:
                self.assertAlmostEqual(float(var), float(variance), delta=1e-15)
            self.assertAlmostEqual(float(exact_mean), 0.1, delta=1e-15)

    def test_af_13_biased_variant_would_fail_the_library_check(self) -> None:
        """Negative control: the term w (L if not B else H/s) has another mean."""
        low = (Fraction(1, 3), Fraction(1, 4))
        biased = sum(
            Q[z]
            * (S[z] if b else 1 - S[z])
            * (P[z] / Q[z])
            * (H[z] / S[z] if b else low[z])
            for z, b in itertools.product((0, 1), (0, 1))
        )
        self.assertNotEqual(biased, Fraction(1, 10))
        library_mean, _ = moments(library_outcomes(low))
        self.assertAlmostEqual(float(library_mean), 0.1, delta=1e-15)
        self.assertGreater(abs(float(biased) - float(library_mean)), 0.05)

    def test_af_13_uncorrected_term_is_biased(self) -> None:
        """Negative control: without the factor 1/s the mean is 1/20."""
        biased = sum(
            Q[z] * (S[z] if b else 1 - S[z]) * (P[z] / Q[z]) * b * H[z]
            for z, b in itertools.product((0, 1), (0, 1))
        )
        self.assertEqual(biased, Fraction(1, 20))
        self.assertNotEqual(biased, Fraction(1, 10))

    def test_af_13_full_high_fidelity_variance(self) -> None:
        """Running H on every draw has variance 1/100 and the mean 1/10."""
        outcomes = [(Q[z], (P[z] / Q[z]) * H[z]) for z in (0, 1)]
        mean, variance = moments(outcomes)
        self.assertEqual(mean, Fraction(1, 10))
        self.assertEqual(variance, Fraction(1, 100))

    def test_af_13_contribution_matches_enumeration(self) -> None:
        """The library term equals the enumerated term for every outcome."""
        expected = {
            (z, b): (P[z] / Q[z]) * (b * H[z] / S[z]) for z in (0, 1) for b in (0, 1)
        }
        for (z, b), value in expected.items():
            term = two_phase_contribution(
                float(P[z] / Q[z]), 0.0, float(H[z]), bool(b), float(S[z])
            )
            self.assertAlmostEqual(term, float(value), delta=1e-15)

    def test_af_13_nonzero_cheap_model_stays_unbiased(self) -> None:
        """A nonzero L with H - L nonzero at both points keeps the mean 1/10."""
        low = (Fraction(1, 3), Fraction(1, 4))
        outcomes = enumerate_outcomes(low)
        mean, variance = moments(outcomes)
        self.assertEqual(mean, Fraction(1, 10))
        # Variance of w H plus the selection term E[w^2 (H-L)^2 (1-s)/s].
        base = Fraction(1, 100)
        extra = sum(
            Q[z] * (P[z] / Q[z]) ** 2 * (H[z] - low[z]) ** 2 * (1 - S[z]) / S[z]
            for z in (0, 1)
        )
        self.assertEqual(variance, base + extra)

    def test_af_13_contribution_edge_values(self) -> None:
        """Not selected gives ``w L``; selection at ``s = 1`` gives ``w H``."""
        self.assertEqual(two_phase_contribution(2.0, 0.5, 99.0, False, 0.25), 1.0)
        self.assertEqual(two_phase_contribution(2.0, 0.5, 3.0, True, 1.0), 6.0)

    def test_af_13_contribution_refusals(self) -> None:
        """Zero or out-of-range probabilities, negative weights and bad flags."""
        for bad in (0.0, -0.1, 1.5, math.nan, math.inf):
            with self.assertRaises(ValueError):
                two_phase_contribution(1.0, 0.0, 1.0, True, bad)
        with self.assertRaises(ValueError):
            two_phase_contribution(-1.0, 0.0, 1.0, True, 0.5)
        with self.assertRaises(TypeError):
            two_phase_contribution(1.0, 0.0, 1.0, 1, 0.5)  # type: ignore[arg-type]


class TwoPhaseEstimatorTests(unittest.TestCase):
    """AF-13: seeded replicates of the estimator."""

    REPLICATES = 200
    DRAWS = 400

    def run_replicates(self) -> list[TwoPhaseImportanceResult]:
        """Run the fixed-seed replicate study of the AF-13 estimator.

        Returns:
            One result per replicate, each from its own seed.

        References:
            [EQ-MC-IS-002]. The estimator under test is called.

        """
        return [
            estimate_two_phase_importance(
                low_zero,
                high_identity,
                p_density,
                q_density,
                q_sampler,
                selection,
                sample_size=self.DRAWS,
                seed=20261204 + index,
            )
            for index in range(self.REPLICATES)
        ]

    def test_af_13_replicate_mean_and_variance(self) -> None:
        """Replicate means cover 0.1 and the term variance is near 0.03."""
        results = self.run_replicates()
        estimates = [r.estimate.estimate for r in results]
        mean = math.fsum(estimates) / len(estimates)
        mcse = statistics.stdev(estimates) / math.sqrt(len(estimates))
        self.assertLess(abs(mean - 0.1), 4.0 * mcse)
        # Pooled unbiased term variance against 3/100; its standard error is
        # computed from the exact fourth central moment of the term.
        pooled = math.fsum(r.estimate.sample_variance for r in results) / len(results)
        outcomes = enumerate_outcomes(L0)
        centre = Fraction(1, 10)
        mu4 = float(sum(p * (t - centre) ** 4 for p, t in outcomes))
        total = self.REPLICATES * self.DRAWS
        variance_se = math.sqrt((mu4 - 0.03**2) / total)
        self.assertLess(abs(pooled - 0.03), 4.0 * variance_se)

    def test_af_13_reported_standard_error_is_calibrated(self) -> None:
        """The reported SE squared matches the spread of replicate means."""
        results = self.run_replicates()
        estimates = [r.estimate.estimate for r in results]
        spread = statistics.variance(estimates)
        reported = math.fsum(r.estimate.standard_error**2 for r in results) / len(
            results
        )
        # The sample variance of M near-normal means has relative sd
        # sqrt(2/(M-1)); the reported value is far more precise.
        ratio = spread / reported
        half_width = 4.0 * math.sqrt(2.0 / (self.REPLICATES - 1))
        self.assertLess(abs(ratio - 1.0), half_width)
        self.assertAlmostEqual(
            reported, 0.03 / self.DRAWS, delta=0.1 * 0.03 / self.DRAWS
        )

    def test_af_13_cost_accounting(self) -> None:
        """Every draw costs one cheap call; selected draws cost one expensive call."""
        results = self.run_replicates()
        for result in results:
            self.assertEqual(result.cheap_evaluations, self.DRAWS)
            self.assertEqual(result.expensive_evaluations, result.selected_count)
            self.assertEqual(result.estimate.sample_size, self.DRAWS)
            self.assertEqual(
                result.estimate.evaluations,
                result.cheap_evaluations + result.expensive_evaluations,
            )
            self.assertAlmostEqual(result.max_weight, 1.8, delta=1e-12)
            self.assertEqual(result.min_selection_probability, 0.25)
        # P(selected) = sum_z q(z) s(z) = 3/8 per draw.
        total = self.REPLICATES * self.DRAWS
        selected = sum(r.selected_count for r in results)
        sd = math.sqrt(total * 0.375 * 0.625)
        self.assertLess(abs(selected - 0.375 * total), 4.0 * sd)

    def test_af_13_same_seed_same_result(self) -> None:
        """The seed fixes the whole result; a different seed changes it."""
        args = (
            low_zero,
            high_identity,
            p_density,
            q_density,
            q_sampler,
            selection,
        )
        first = estimate_two_phase_importance(*args, sample_size=50, seed=3)
        again = estimate_two_phase_importance(*args, sample_size=50, seed=3)
        other = estimate_two_phase_importance(*args, sample_size=50, seed=4)
        self.assertEqual(first, again)
        self.assertNotEqual(first.estimate.estimate, other.estimate.estimate)

    def test_af_13_full_selection_matches_plain_importance_sampling(self) -> None:
        """With s = 1 every term is the weighted expensive value w H."""
        two_phase = estimate_two_phase_importance(
            low_zero,
            high_identity,
            p_density,
            q_density,
            q_sampler,
            lambda z: 1.0,
            sample_size=300,
            seed=11,
        )
        self.assertEqual(two_phase.selected_count, 300)
        # Same term w * H on the draws of the same stream shifted by the
        # uniform each draw consumes; the exact value is w H per draw.
        values = {0.0: 0.0, 1.0: 0.2}
        generator = random.Random(11)
        reference = []
        for _ in range(300):
            z = q_sampler(generator)
            generator.random()
            reference.append(values[z])
        self.assertAlmostEqual(
            two_phase.estimate.estimate, math.fsum(reference) / 300, delta=1e-15
        )
        ordinary = estimate_importance_sampling(
            high_identity,
            p_density,
            q_density,
            q_sampler,
            sample_size=300,
            seed=11,
        )
        self.assertEqual(ordinary.estimate.sample_size, 300)

    def test_af_13_zero_selection_refused(self) -> None:
        """Negative control: s = 0 where H differs from L is refused."""

        def zero_at_one(z: float) -> float:
            """Return zero where ``H - L`` is one and 1/4 elsewhere.

            References:
                [EQ-MC-IS-002]. No mathematical equation is evaluated.

            """
            return 0.0 if z == 1.0 else 0.25

        with self.assertRaises(ValueError):
            estimate_two_phase_importance(
                low_zero,
                high_identity,
                p_density,
                q_density,
                q_sampler,
                zero_at_one,
                sample_size=100,
                seed=1,
            )
        with self.assertRaises(ValueError):
            check_selection_support((1.0,), low_zero, high_identity, zero_at_one)
        # Declaring the point does not help: H - L = 1 there.
        with self.assertRaises(ValueError):
            estimate_two_phase_importance(
                low_zero,
                high_identity,
                p_density,
                q_density,
                q_sampler,
                zero_at_one,
                sample_size=100,
                seed=1,
                zero_selection_points=(1.0,),
            )

    def test_af_13_declared_zero_selection_where_models_agree(self) -> None:
        """A zero selection probability is allowed where H equals L exactly."""

        def zero_at_zero(z: float) -> float:
            """Return zero at ``z = 0`` (where ``H = L``) and 1/2 at one.

            References:
                [EQ-MC-IS-002]. No mathematical equation is evaluated.

            """
            return 0.5 if z == 1.0 else 0.0

        self.assertEqual(
            check_selection_support((0.0, 1.0), low_zero, high_identity, zero_at_zero),
            1,
        )
        with self.assertRaises(ValueError):
            estimate_two_phase_importance(
                low_zero,
                high_identity,
                p_density,
                q_density,
                q_sampler,
                zero_at_zero,
                sample_size=100,
                seed=1,
            )
        result = estimate_two_phase_importance(
            low_zero,
            high_identity,
            p_density,
            q_density,
            q_sampler,
            zero_at_zero,
            sample_size=4000,
            seed=5,
            zero_selection_points=(0.0,),
        )
        self.assertLess(
            abs(result.estimate.estimate - 0.1), 4.0 * result.estimate.standard_error
        )
        # One support-check call to each model is charged.
        self.assertEqual(result.cheap_evaluations, 4001)
        self.assertEqual(result.expensive_evaluations, result.selected_count + 1)

    def test_af_13_selection_probability_outside_unit_interval(self) -> None:
        """A selection probability above one, below zero or NaN is refused."""
        for bad in (1.5, -0.1, math.nan):

            def constant(z: float, value: float = bad) -> float:
                """Return the bad selection probability at every draw.

                References:
                    [EQ-MC-IS-002]. No mathematical equation is evaluated.

                """
                return value

            with self.assertRaises(ValueError):
                estimate_two_phase_importance(
                    low_zero,
                    high_identity,
                    p_density,
                    q_density,
                    q_sampler,
                    constant,
                    sample_size=10,
                    seed=1,
                )

    def test_af_13_other_refusals(self) -> None:
        """Zero proposal density, small samples and non-callables are refused."""
        common = (
            low_zero,
            high_identity,
            p_density,
            q_density,
            q_sampler,
            selection,
        )
        with self.assertRaises(ValueError):
            estimate_two_phase_importance(*common, sample_size=1, seed=1)
        with self.assertRaises(ValueError):
            estimate_two_phase_importance(
                low_zero,
                high_identity,
                p_density,
                lambda z: 0.0,
                q_sampler,
                selection,
                sample_size=10,
                seed=1,
            )
        with self.assertRaises(TypeError):
            estimate_two_phase_importance(
                low_zero,
                high_identity,
                p_density,
                q_density,
                q_sampler,
                0.5,  # type: ignore[arg-type]
                sample_size=10,
            )
        with self.assertRaises(TypeError):
            estimate_two_phase_importance(*common, sample_size=10.0)  # type: ignore[arg-type]


def low_nonzero(z: float) -> float:
    """Return the nonzero cheap model ``L = (1/3, 1/4)`` of the fixture.

    Args:
        z: Zero or one.

    Returns:
        ``1/3`` at zero and ``1/4`` at one.

    References:
        [EQ-MC-IS-002]. No mathematical equation is evaluated.

    """
    return 0.25 if z == 1.0 else 1.0 / 3.0


class TwoPhaseNonzeroCheapModelTests(unittest.TestCase):
    """The estimator with ``L != 0`` and ``s < 1`` against exact values."""

    def test_af_13_nonzero_low_replicates(self) -> None:
        """Seeded replicates: mean within 4 MCSE of 1/10 and variance exact."""
        replicates, draws = 200, 400
        results = [
            estimate_two_phase_importance(
                low_nonzero,
                high_identity,
                p_density,
                q_density,
                q_sampler,
                selection,
                sample_size=draws,
                seed=77000 + index,
            )
            for index in range(replicates)
        ]
        estimates = [r.estimate.estimate for r in results]
        mcse = statistics.stdev(estimates) / math.sqrt(replicates)
        self.assertLess(abs(statistics.fmean(estimates) - 0.1), 4.0 * mcse)
        exact_mean, exact_var = moments(
            enumerate_outcomes((Fraction(1, 3), Fraction(1, 4)))
        )
        self.assertEqual(exact_mean, Fraction(1, 10))
        pooled = statistics.fmean(r.estimate.sample_variance for r in results)
        outcomes = enumerate_outcomes((Fraction(1, 3), Fraction(1, 4)))
        mu4 = float(sum(p * (t - exact_mean) ** 4 for p, t in outcomes))
        se = math.sqrt((mu4 - float(exact_var) ** 2) / (replicates * draws))
        self.assertLess(abs(pooled - float(exact_var)), 4.0 * se)

    def test_af_13_high_fidelity_called_only_when_selected(self) -> None:
        """A counting wrapper sees one H call per selected draw, none else."""
        calls: list[float] = []

        def counting_high(z: float) -> float:
            """Record the call and return ``H(z) = z``.

            References:
                [EQ-MC-IS-002]. No mathematical equation is evaluated.

            """
            calls.append(z)
            return z

        result = estimate_two_phase_importance(
            low_nonzero,
            counting_high,
            p_density,
            q_density,
            q_sampler,
            selection,
            sample_size=500,
            seed=9,
        )
        self.assertEqual(len(calls), result.selected_count)
        self.assertLess(result.selected_count, 500)
        self.assertEqual(result.expensive_evaluations, len(calls))

    def test_af_13_cost_is_weighted(self) -> None:
        """The cost method weights the two counts; evaluations stays unweighted."""
        result = estimate_two_phase_importance(
            low_zero,
            high_identity,
            p_density,
            q_density,
            q_sampler,
            selection,
            sample_size=100,
            seed=2,
        )
        self.assertEqual(
            result.estimate.evaluations,
            result.cheap_evaluations + result.expensive_evaluations,
        )
        self.assertEqual(
            result.cost(1.0, 100.0), 100.0 + 100.0 * result.expensive_evaluations
        )
        with self.assertRaises(ValueError):
            result.cost(-1.0, 1.0)

    def test_af_13_no_rare_draw_gives_a_degenerate_zero_error(self) -> None:
        """When no term varies the standard error is 0: degenerate, not certain."""
        result = estimate_two_phase_importance(
            low_zero,
            high_identity,
            lambda z: 1.0,
            lambda z: 1.0,
            lambda g: 0.0,
            lambda z: 0.5,
            sample_size=50,
            seed=1,
        )
        self.assertEqual(result.estimate.estimate, 0.0)
        self.assertEqual(result.estimate.standard_error, 0.0)
        self.assertEqual(result.estimate.confidence_interval.lower, 0.0)
        self.assertEqual(result.estimate.confidence_interval.upper, 0.0)


class DefensiveMixtureTests(unittest.TestCase):
    """AF-13: the defensive mixture and its weight bound."""

    def build(self, alpha: float) -> DefensiveMixture:
        """Build the AF-13 mixture of ``p`` and ``r`` for a mixing weight.

        Args:
            alpha: Mixing weight of the target.

        Returns:
            The mixture.

        References:
            [EQ-MC-IS-003]. The helper under test is called.

        """
        return defensive_mixture(
            alpha, p_density, target_sampler, r_density, auxiliary_sampler
        )

    def test_af_13_half_mixture_is_the_proposal(self) -> None:
        """A mixing weight 1/2 with r = (0.1, 0.9) gives q = (0.5, 0.5), w <= 2."""
        mixture = self.build(0.5)
        self.assertAlmostEqual(mixture.density(0.0), 0.5, delta=1e-15)
        self.assertAlmostEqual(mixture.density(1.0), 0.5, delta=1e-15)
        self.assertEqual(mixture.weight_bound, 2.0)
        for z in (0.0, 1.0):
            self.assertLessEqual(p_density(z) / mixture.density(z), 2.0)
        self.assertAlmostEqual(p_density(0.0) / mixture.density(0.0), 1.8, delta=1e-12)

    def test_af_13_weight_bound_holds_for_random_discrete_laws(self) -> None:
        """Weights stay at most 1/alpha for random exact discrete p, r and alpha."""
        generator = random.Random(7)
        for _ in range(200):
            size = generator.randint(2, 6)
            raw_p = [generator.randint(0, 9) for _ in range(size)]
            raw_r = [generator.randint(1, 9) for _ in range(size)]
            if sum(raw_p) == 0:
                continue
            p = [Fraction(v, sum(raw_p)) for v in raw_p]
            r = [Fraction(v, sum(raw_r)) for v in raw_r]
            alpha = Fraction(generator.randint(1, 20), 20)
            for pi, ri in zip(p, r, strict=True):
                q = alpha * pi + (1 - alpha) * ri
                if pi > 0:
                    self.assertLessEqual(pi / q, 1 / alpha)
        # The library bound for alpha = 1/20.
        self.assertEqual(self.build(0.05).weight_bound, 1.0 / 0.05)

    def test_af_13_mixture_sampling_frequencies(self) -> None:
        """Seeded mixture draws give frequency 1/2 at z = 1 within 4 sd."""
        mixture = self.build(0.5)
        generator = random.Random(99)
        draws = 20000
        ones = sum(mixture.sample(generator) == 1.0 for _ in range(draws))
        self.assertLess(abs(ones - 0.5 * draws), 4.0 * math.sqrt(draws * 0.25))
        skewed = self.build(0.25)
        # P(z = 1) = 0.25 * 0.1 + 0.75 * 0.9 = 0.7.
        generator = random.Random(100)
        ones = sum(skewed.sample(generator) == 1.0 for _ in range(draws))
        self.assertLess(abs(ones - 0.7 * draws), 4.0 * math.sqrt(draws * 0.21))

    def test_af_13_mixture_inside_the_two_phase_estimator(self) -> None:
        """The mixture proposal keeps the estimator unbiased with w <= 2."""
        mixture = self.build(0.5)
        results = [
            estimate_two_phase_importance(
                low_zero,
                high_identity,
                p_density,
                mixture.density,
                mixture.sample,
                selection,
                sample_size=400,
                seed=500 + index,
            )
            for index in range(100)
        ]
        for result in results:
            self.assertLessEqual(result.max_weight, mixture.weight_bound + 1e-12)
        estimates = [r.estimate.estimate for r in results]
        mcse = statistics.stdev(estimates) / math.sqrt(len(estimates))
        self.assertLess(abs(statistics.fmean(estimates) - 0.1), 4.0 * mcse)

    def test_af_13_alpha_one_is_the_target(self) -> None:
        """A mixing weight of 1 gives q = p, all weights one."""
        mixture = self.build(1.0)
        for z in (0.0, 1.0):
            self.assertEqual(mixture.density(z), p_density(z))
        self.assertEqual(mixture.weight_bound, 1.0)

    def test_af_13_mixture_refusals(self) -> None:
        """Bad mixing weights, non-callables and negative densities are refused."""
        for alpha in (0.0, -0.5, 1.5, math.nan):
            with self.assertRaises(ValueError):
                self.build(alpha)
        with self.assertRaises(TypeError):
            defensive_mixture(0.5, 1.0, target_sampler, r_density, auxiliary_sampler)  # type: ignore[arg-type]
        bad = defensive_mixture(
            0.5, lambda z: -1.0, target_sampler, r_density, auxiliary_sampler
        )
        with self.assertRaises(ValueError):
            bad.density(0.0)


if __name__ == "__main__":
    unittest.main()
