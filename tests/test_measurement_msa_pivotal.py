"""Tests for the generalized pivotal intervals of the crossed gauge study.

The oracle is the stored balanced gauge study FX-06-GRR-BALANCED for the point
estimates and the mean squares, and independent routes for everything else:

* a one-term interval against the exact chi-square interval, whose quantiles
  come from the chi-square distribution of the library;
* the distribution function of the pivot of a difference of two mean squares
  by Simpson quadrature of the chi-square density, evaluated at the interval
  ends, which must equal the tail probability up to the sampling error of the
  draws;
* the probability that a component pivot is negative as an F tail;
* whole gauge studies simulated from random effects at three designs and
  two variance settings, whose coverage is only an independent check within
  a few Monte Carlo standard errors, never an expected value;
* the modified large-sample interval as a measured comparison, not an
  equality.

References:
    [EQ-MEAS-MSA-080], [EQ-MEAS-MSA-081], [EQ-MEAS-MSA-082].

"""

from __future__ import annotations

import math
import random
import unittest

from probstat.distributions import ChiSquare, FisherF
from probstat.measurement import (
    PivotalInterval,
    crossed_gauge_study,
    crossed_mls_intervals,
    crossed_pivotal_intervals,
    mls_interval,
    pivotal_combination_interval,
)

# FX-06-GRR-BALANCED: parts x operators x replicates = 5 x 3 x 2
FX_06_GRR_BALANCED = [
    [[10.1, 10.3], [10.4, 10.2], [10.0, 10.1]],
    [[12.2, 12.0], [12.5, 12.6], [12.1, 12.2]],
    [[9.4, 9.6], [9.9, 9.8], [9.5, 9.3]],
    [[11.0, 11.2], [11.4, 11.3], [10.9, 11.1]],
    [[13.1, 12.9], [13.4, 13.3], [13.0, 13.2]],
]


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


def simulate_study(
    rng: random.Random,
    design: tuple[int, int, int],
    variances: tuple[float, float, float, float],
) -> list[list[list[float]]]:
    """Simulate a whole balanced crossed gauge study from random effects.

    Args:
        rng: Seeded generator.
        design: Parts, operators and replicates.
        variances: ``sigma_P^2``, ``sigma_O^2``, ``sigma_PO^2``,
            ``sigma_e^2``.

    Returns:
        ``y[i][j][k]`` of ``10 + P_i + O_j + PO_ij + e_ijk``.

    References:
        [EQ-MEAS-MSA-082]. No mathematical equation is evaluated.

    """
    p, o, r = design
    sp, so, spo, se = (math.sqrt(v) for v in variances)
    part = [rng.gauss(0.0, sp) for _ in range(p)]
    oper = [rng.gauss(0.0, so) for _ in range(o)]
    cell = [[rng.gauss(0.0, spo) for _ in range(o)] for _ in range(p)]
    return [
        [[10.0 + part[i] + oper[j] + cell[i][j] + rng.gauss(0.0, se) for _ in range(r)]
         for j in range(o)]
        for i in range(p)
    ]  # fmt: skip


def difference_cdf(
    x: float, a1: float, nu1: float, a2: float, nu2: float, n: int = 2000
) -> float:
    """Return ``P(a1 / W1 - a2 / W2 <= x)`` by quadrature over ``W2``.

    ``W1`` and ``W2`` are independent chi-square variables. Given ``W2 = w``
    the event is ``W1 >= a1 / (x + a2 / w)`` when ``x + a2 / w > 0`` and
    impossible otherwise, so the probability is the integral over ``w`` of
    the chi-square density times ``1 - F1(a1 / (x + a2 / w))``, by Simpson's
    rule on the range where the bracket is positive.

    Args:
        x: Argument of the distribution function.
        a1: Positive scale of the first term.
        nu1: Degrees of freedom of ``W1``.
        a2: Positive scale of the subtracted term.
        nu2: Degrees of freedom of ``W2``.
        n: Even number of Simpson intervals.

    Returns:
        The probability.

    References:
        [EQ-MEAS-MSA-080]. The chi-square law of the mean squares is
        classical and was not read.

    """
    d1, d2 = ChiSquare(nu1), ChiSquare(nu2)
    lo = float(d2.quantile(1e-12))
    hi = float(d2.quantile(1.0 - 1e-12))
    if x < 0.0:
        hi = min(hi, a2 / (-x))
    if hi <= lo:
        return 0.0
    h = (hi - lo) / n
    total = 0.0
    for i in range(n + 1):
        w = lo + i * h
        s = x + a2 / w
        f = float(d2.pdf(w)) * (1.0 - float(d1.cdf(a1 / s))) if s > 0.0 else 0.0
        weight = 1.0 if i in (0, n) else (4.0 if i % 2 else 2.0)
        total += weight * f
    return total * h / 3.0


def coverage_run(
    design: tuple[int, int, int],
    variances: tuple[float, float, float, float],
    *,
    studies: int,
    draws: int,
    seed: int,
) -> dict[str, float]:
    """Return the simulated coverage of every crossed pivotal interval.

    Args:
        design: Parts, operators and replicates.
        variances: ``sigma_P^2``, ``sigma_O^2``, ``sigma_PO^2``,
            ``sigma_e^2``.
        studies: Number of simulated gauge studies.
        draws: Pivot draws per study.
        seed: Seed of the whole run.

    Returns:
        The fraction of studies whose interval covered the true value, by
        quantity.

    References:
        [EQ-MEAS-MSA-082].

    """
    vp, vo, vpo, ve = variances
    grr = ve + vo + vpo
    truth = {
        "repeatability": ve,
        "interaction": vpo,
        "operator": vo,
        "part": vp,
        "grr_variance": grr,
        "grr_over_total": grr / (grr + vp),
        "part_over_grr": vp / grr,
        "part_over_total": vp / (grr + vp),
    }
    rng = random.Random(seed)
    hits = dict.fromkeys(truth, 0)
    for _ in range(studies):
        y = simulate_study(rng, design, variances)
        res = crossed_pivotal_intervals(y, draws=draws, seed=rng.randrange(2**32))
        for key, value in truth.items():
            iv = res.intervals[key]
            hits[key] += iv.lower <= value <= iv.upper
    return {key: count / studies for key, count in hits.items()}


class TestOneTermIsExact(unittest.TestCase):
    """The pivot of one mean square is the exact chi-square pivot."""

    def test_one_term_equals_exact_chi_square_interval(self) -> None:
        """One positive coefficient: the ends are the exact chi-square ends.

        The ends of ``c nu ms / W`` are ``c nu ms / q`` at the chi-square
        quantiles. Four Monte Carlo standard errors from 200000 draws would
        miss a pivot using the wrong tail, the wrong degrees of freedom or
        ``nu`` in place of ``nu - 1``.
        """
        ms, nu, c = 2.5, 18.0, 0.5
        iv = pivotal_combination_interval(
            [ms], [nu], [c], draws=200000, seed=11, name="one term"
        )
        dist = ChiSquare(nu)
        exact_lo = c * nu * ms / float(dist.quantile(0.975))
        exact_up = c * nu * ms / float(dist.quantile(0.025))
        self.assertGreater(iv.lower_mcse, 0.0)
        self.assertGreater(iv.upper_mcse, 0.0)
        self.assertLessEqual(abs(iv.lower - exact_lo), 4.0 * iv.lower_mcse)
        self.assertLessEqual(abs(iv.upper - exact_up), 4.0 * iv.upper_mcse)
        self.assertLess(iv.lower_mcse / iv.lower, 0.01)
        self.assertEqual(iv.estimate, c * ms)
        self.assertEqual(iv.method, "generalized pivotal quantity")

    def test_repeatability_of_the_crossed_study_is_exact(self) -> None:
        """FX-06-GRR-BALANCED: repeatability 0.014 on 15 degrees of freedom."""
        res = crossed_pivotal_intervals(FX_06_GRR_BALANCED, draws=60000, seed=3)
        iv = res.intervals["repeatability"]
        dist = ChiSquare(15)
        exact_lo = 15 * 0.014 / float(dist.quantile(0.975))
        exact_up = 15 * 0.014 / float(dist.quantile(0.025))
        self.assertLessEqual(abs(iv.lower - exact_lo), 4.0 * iv.lower_mcse)
        self.assertLessEqual(abs(iv.upper - exact_up), 4.0 * iv.upper_mcse)


class TestDifferencePivot(unittest.TestCase):
    """A difference of mean squares has the pivot law given by quadrature."""

    def test_difference_pivot_distribution_by_quadrature(self) -> None:
        """The pivot of a difference of two mean squares at its two ends.

        The ends of ``a1 / W1 - a2 / W2`` must have distribution function
        0.025 and 0.975. The quadrature is independent of the draws, and the
        draws give a percentile whose distribution function differs from the
        level by at most four standard deviations ``sqrt(q (1 - q) / D)``
        (here 0.0020 and 0.0020 of 100000 draws). A pivot built with the
        wrong sign, or a term taken from the wrong mean square, moves the
        distribution function at the ends by far more.
        """
        ms = (3.0, 1.2)
        nu = (9.0, 18.0)
        coef = (0.5, -0.5)
        draws = 100000
        iv = pivotal_combination_interval(ms, nu, coef, draws=draws, seed=5)
        a1 = coef[0] * nu[0] * ms[0]
        a2 = -coef[1] * nu[1] * ms[1]
        for end, level in ((iv.lower, 0.025), (iv.upper, 0.975)):
            cdf = difference_cdf(end, a1, nu[0], a2, nu[1])
            slack = 4.0 * math.sqrt(level * (1.0 - level) / draws)
            self.assertLessEqual(abs(cdf - level), slack, msg=f"{end}: {cdf}")
        # the quadrature itself: total mass at a large argument is one
        self.assertAlmostEqual(difference_cdf(1e6, a1, nu[0], a2, nu[1]), 1.0, 6)

    def test_negative_pivot_fraction_is_an_f_tail(self) -> None:
        """FX-06-GRR-BALANCED: the interaction pivot is negative with an F tail.

        ``R_PO < R_E`` holds exactly when ``(W_PO / 8) / (W_E / 15)`` exceeds
        ``MS_PO / MS_E = 0.8869``, an F(8, 15) tail of 0.5496. The reported
        fraction must equal it within four binomial standard deviations of
        the 100000 draws (0.0063); a fraction of the wrong pivot would not.
        """
        study = crossed_gauge_study(FX_06_GRR_BALANCED)
        ms = study.mean_squares
        tail = float(FisherF(8, 15).sf(ms["PO"] / ms["E"]))
        draws = 100000
        res = crossed_pivotal_intervals(FX_06_GRR_BALANCED, draws=draws, seed=17)
        frac = res.intervals["interaction"].negative_fraction
        self.assertLessEqual(
            abs(frac - tail), 4.0 * math.sqrt(tail * (1.0 - tail) / draws)
        )
        self.assertGreater(frac, 0.025)
        note = " ".join(res.intervals["interaction"].notes)
        self.assertIn("negative", note)
        self.assertEqual(res.intervals["interaction"].lower, 0.0)


class TestStoredStudy(unittest.TestCase):
    """The stored study FX-06-GRR-BALANCED through the pivotal intervals."""

    def test_fx_06_grr_balanced_estimates_and_shape(self) -> None:
        """FX-06-GRR-BALANCED: stored estimates carried, ends well formed.

        The point estimates are the stored components (half a unit of the
        last stored digit), the truncated gauge variance 0.04729166667 and
        the contribution of the gauge 2.162234245 per cent. Every interval has
        ``0 <= lower <= upper``, the ratios lie in ``[0, 1]`` or are
        non-negative, and the interaction end is cut at zero.
        """
        res = crossed_pivotal_intervals(FX_06_GRR_BALANCED, draws=20000, seed=1)
        iv = res.intervals
        stored = {
            "repeatability": "0.014",
            "interaction": "-0.0007916666667",
            "operator": "0.03329166667",
            "part": "2.139875",
            "grr_variance": "0.04729166667",
        }
        for key, text in stored.items():
            self.assertLessEqual(
                abs(iv[key].estimate - float(text)), half_unit(text), msg=key
            )
        contribution = 100.0 * iv["grr_over_total"].estimate
        self.assertLessEqual(abs(contribution - 2.162234245), half_unit("2.162234245"))
        for key, one in iv.items():
            self.assertEqual(one.level, 0.95)
            self.assertEqual(one.draws, 20000)
            self.assertTrue(0.0 <= one.lower <= one.upper, msg=key)
            self.assertGreaterEqual(one.lower_mcse, 0.0)
        for key in ("grr_over_total", "part_over_total"):
            self.assertLessEqual(iv[key].upper, 1.0)
        self.assertEqual(iv["interaction"].lower, 0.0)
        self.assertEqual(iv["interaction"].lower_mcse, 0.0)
        self.assertIn("raw negative estimates: interaction", " ".join(res.notes))

    def test_ratios_are_functions_of_the_same_draws(self) -> None:
        """Ratios built from one set of draws agree through their identities.

        ``GRR / total = 1 / (1 + part / GRR)`` and
        ``part / total = 1 - GRR / total`` hold draw by draw, so the ends of
        the intervals correspond up to the interpolation between neighbouring
        order statistics (at most 1.1e-8 in the measured run, window 1e-6;
        independent draws per ratio would differ by about the Monte Carlo
        error of the ends, 1e-2 at the upper end of the first ratio).
        """
        res = crossed_pivotal_intervals(FX_06_GRR_BALANCED, draws=20000, seed=9)
        iv = res.intervals
        self.assertAlmostEqual(
            iv["grr_over_total"].lower,
            1.0 / (1.0 + iv["part_over_grr"].upper),
            delta=1e-6,
        )
        self.assertAlmostEqual(
            iv["grr_over_total"].upper,
            1.0 / (1.0 + iv["part_over_grr"].lower),
            delta=1e-6,
        )
        self.assertAlmostEqual(
            iv["part_over_total"].lower, 1.0 - iv["grr_over_total"].upper, delta=1e-6
        )
        self.assertAlmostEqual(
            iv["part_over_total"].upper, 1.0 - iv["grr_over_total"].lower, delta=1e-6
        )


class TestAgainstModifiedLargeSample(unittest.TestCase):
    """A non-negative combination against the modified large-sample interval."""

    def test_combination_ends_against_mls_measured_table(self) -> None:
        """Gauge and total variance of three studies against the MLS ends.

        The two constructions are different, so the ends are compared, not
        required to be equal: each GPQ end lies within 15 per cent of the
        MLS end (the measured relative differences are at most 0.07; a wrong
        pivot, for example an exchange of two mean squares, moves ends by
        far more), and both intervals contain the estimate.
        """
        rng = random.Random(2026)
        studies = [
            FX_06_GRR_BALANCED,
            simulate_study(rng, (10, 3, 2), (4.0, 1.0, 0.5, 1.0)),
            simulate_study(rng, (5, 4, 3), (4.0, 0.2, 0.5, 1.0)),
        ]
        for index, y in enumerate(studies):
            study = crossed_gauge_study(y)
            p, o, r = study.parts, study.operators, study.replicates
            ms, df = study.mean_squares, study.degrees_of_freedom
            mls = crossed_mls_intervals(y)
            cases = (
                (
                    mls.grr_variance,
                    ["E", "PO", "O"],
                    [(r - 1) / r, (p - 1) / (p * r), 1.0 / (p * r)],
                ),
                (
                    mls.total_variance,
                    ["E", "PO", "O", "P"],
                    [
                        (r - 1) / r,
                        (o * p - o - p) / (o * p * r),
                        1.0 / (p * r),
                        1.0 / (o * r),
                    ],
                ),
            )
            for ref, terms, coef in cases:
                gpq = pivotal_combination_interval(
                    [ms[t] for t in terms],
                    [df[t] for t in terms],
                    coef,
                    draws=40000,
                    seed=100 + index,
                )
                msg = f"study {index} {ref.name}"
                self.assertAlmostEqual(gpq.estimate, ref.estimate, 12, msg=msg)
                self.assertLessEqual(gpq.lower, gpq.estimate, msg=msg)
                self.assertGreaterEqual(gpq.upper, gpq.estimate, msg=msg)
                self.assertLessEqual(abs(gpq.lower - ref.lower), 0.15 * ref.lower, msg)
                self.assertLessEqual(abs(gpq.upper - ref.upper), 0.15 * ref.upper, msg)

    def test_single_term_mls_equals_exact_and_gpq_matches(self) -> None:
        """With one term the MLS interval is exact and the GPQ end agrees.

        The existing interval of one mean square is the exact chi-square
        interval, and the pivotal interval agrees within four Monte Carlo
        standard errors, which closes the comparison at the one case where
        both are exact.
        """
        ref = mls_interval([0.35], [2.0], [1.0])
        gpq = pivotal_combination_interval([0.35], [2.0], [1.0], draws=200000, seed=21)
        self.assertLessEqual(abs(gpq.lower - ref.lower), 4.0 * gpq.lower_mcse)
        # the upper end of a 2 degree-of-freedom interval has a heavy tail
        self.assertLessEqual(abs(gpq.upper - ref.upper), 4.0 * gpq.upper_mcse)


class TestCoverage(unittest.TestCase):
    """Seeded coverage of whole simulated gauge studies."""

    def test_coverage_of_every_interval_at_three_designs(self) -> None:
        """Coverage at three designs and two variance settings with its error.

        Each cell simulates 50 whole gauge studies (random effects, then the
        ANOVA, then the pivotal intervals of 1000 draws). The exact
        repeatability interval must cover within 4 binomial standard errors
        of 0.95 (0.123 at this size) and every other interval must cover at
        least 0.80, which a wrong pivot (for example one that ignores a
        component) fails by a wide margin; the lowest coverage in this run
        is 0.90. At 50 studies a binomial standard error is 0.031, so the
        test cannot see a shortfall of a few per cent or an interval that is
        too wide; the coverage measured with 1500 studies per cell is stated
        in the notes and the registry, not asserted here.
        """
        studies = 50
        designs = ((10, 3, 2), (5, 4, 3), (20, 3, 3))
        settings = ((4.0, 1.0, 0.5, 1.0), (4.0, 0.02, 0.5, 1.0))
        slack = 4.0 * math.sqrt(0.95 * 0.05 / studies)
        for d, design in enumerate(designs):
            for s, variances in enumerate(settings):
                cover = coverage_run(
                    design, variances, studies=studies, draws=1000, seed=40 + 2 * d + s
                )
                msg = f"{design} {variances}"
                self.assertLessEqual(abs(cover["repeatability"] - 0.95), slack, msg)
                for key, value in cover.items():
                    self.assertGreaterEqual(value, 0.80, msg=f"{msg} {key}")


class TestReproducibility(unittest.TestCase):
    """One seed gives one result."""

    def test_seed_reproducibility_by_fields(self) -> None:
        """The same seed gives the same intervals, another seed does not.

        Compared by ``repr`` and field by field (the dataclass equality of a
        nan field would fail on Python 3.13; no field is nan here).
        """
        a = crossed_pivotal_intervals(FX_06_GRR_BALANCED, draws=2000, seed=7)
        b = crossed_pivotal_intervals(FX_06_GRR_BALANCED, draws=2000, seed=7)
        c = crossed_pivotal_intervals(FX_06_GRR_BALANCED, draws=2000, seed=8)
        self.assertEqual(repr(a.intervals), repr(b.intervals))
        for key, one in a.intervals.items():
            other = b.intervals[key]
            self.assertIsInstance(one, PivotalInterval)
            self.assertEqual(one.lower, other.lower)
            self.assertEqual(one.upper, other.upper)
            self.assertEqual(one.lower_mcse, other.lower_mcse)
            self.assertEqual(one.negative_fraction, other.negative_fraction)
        self.assertNotEqual(repr(a.intervals), repr(c.intervals))

    def test_invalid_inputs_are_refused(self) -> None:
        """Bad options raise ``ValueError``; the caller sees why."""
        with self.assertRaises(ValueError):
            pivotal_combination_interval([1.0], [2.0, 3.0], [1.0])
        with self.assertRaises(ValueError):
            pivotal_combination_interval([1.0], [2.0], [0.0])
        with self.assertRaises(ValueError):
            pivotal_combination_interval([-1.0], [2.0], [1.0])
        with self.assertRaises(ValueError):
            pivotal_combination_interval([1.0], [0.0], [1.0])
        with self.assertRaises(ValueError):
            pivotal_combination_interval([1.0], [2.0], [1.0], draws=10)
        with self.assertRaises(ValueError):
            pivotal_combination_interval([1.0], [2.0], [1.0], level=1.0)
        with self.assertRaises(ValueError):
            crossed_pivotal_intervals(FX_06_GRR_BALANCED, draws=500)
        flat = [[[1.0, 1.0] for _ in range(3)] for _ in range(4)]
        with self.assertRaises(ValueError):
            crossed_pivotal_intervals(flat)


if __name__ == "__main__":
    unittest.main()
