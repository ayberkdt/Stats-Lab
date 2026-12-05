"""Tests for Algorithm A, proficiency scores and agreement coefficients (ADR-0151).

Stored values come from fixtures of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) and carry the
fixture ID in the test name; the other quantities have no fixture and are
compared with closed forms recomputed here, hand-checked small cases and
invariances. Monte Carlo runs use a fixed seed, are compared within a few
Monte Carlo standard errors and are never expected values.

References:
    [REF-ISO-13528-2022], [REF-LIN-1989], [REF-LIN-2000], [REF-GWET-2008],
    [REF-MCDONALD-1999], [REF-BLAND-ALTMAN-2007].

"""

from __future__ import annotations

import math
import random
import statistics
import unittest

from uncertis.measurement import (
    bland_altman,
    classify_score,
    concordance_correlation,
    concordance_interval,
    gwet_ac1,
    mcdonald_omega,
    pearson_correlation,
    proficiency_scores,
    repeated_bland_altman,
    robust_algorithm_a,
    z_prime_score,
    z_score,
    zeta_score,
)


def half_unit(text: str) -> float:
    """Return half a unit of the last digit of a stored decimal.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


class StoredValueMixin(unittest.TestCase):
    """Assertion against a stored or printed decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` equals the decimal ``text`` to its last digit.

        Args:
            actual: Computed value.
            text: Stored or printed value.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), msg=f"{actual} vs {text}"
        )


def reference_algorithm_a(values: list[float]) -> tuple[float, float]:
    """Run Algorithm A for a fixed number of steps in a different style.

    Args:
        values: Results.

    Returns:
        Mean and standard deviation after 3000 winsorization steps.

    References:
        [EQ-MEAS-PT-001].

    """
    s = sorted(values)
    p = len(s)
    mid = p // 2
    x = s[mid] if p % 2 else 0.5 * (s[mid - 1] + s[mid])
    dev = sorted(abs(v - x) for v in values)
    s_star = 1.483 * (dev[mid] if p % 2 else 0.5 * (dev[mid - 1] + dev[mid]))
    for _ in range(3000):
        lo, hi = x - 1.5 * s_star, x + 1.5 * s_star
        w = [lo if v < lo else hi if v > hi else v for v in values]
        x = sum(w) / p
        s_star = 1.134 * math.sqrt(sum((v - x) ** 2 for v in w) / (p - 1))
    return x, s_star


class AlgorithmATests(unittest.TestCase):
    """Robust mean and standard deviation of ISO 13528 Algorithm A."""

    def test_hand_case_symmetric_no_winsorizing(self) -> None:
        """Data 1..5: median 3, MAD 1, no result clipped, sd 1.134 sqrt(2.5)."""
        r = robust_algorithm_a([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertAlmostEqual(r.mean, 3.0, delta=1e-12)
        self.assertAlmostEqual(r.sd, 1.134 * math.sqrt(2.5), delta=1e-12)
        self.assertEqual(r.winsorized, 0)
        self.assertEqual(r.iterations, 2)
        self.assertTrue(r.converged)
        self.assertAlmostEqual(r.u_assigned, 1.25 * r.sd / math.sqrt(5), delta=1e-12)

    def test_independent_iteration_agrees(self) -> None:
        """A fixed 3000-step loop written separately gives the same limit."""
        data = [10.1, 10.2, 9.9, 10.0, 10.3, 9.8, 15.0, 10.15, 9.7]
        r = robust_algorithm_a(data, tolerance=1e-13)
        m, s = reference_algorithm_a(data)
        self.assertAlmostEqual(r.mean, m, delta=1e-9 * abs(m))
        self.assertAlmostEqual(r.sd, s, delta=1e-9 * s)

    def test_limit_satisfies_the_defining_equations(self) -> None:
        """The result is a fixed point of the winsorization step."""
        data = [10.1, 10.2, 9.9, 10.0, 10.3, 9.8, 15.0]
        r = robust_algorithm_a(data, tolerance=1e-13)
        lo, hi = r.mean - 1.5 * r.sd, r.mean + 1.5 * r.sd
        w = [min(max(v, lo), hi) for v in data]
        m = sum(w) / len(w)
        s = 1.134 * math.sqrt(sum((v - m) ** 2 for v in w) / (len(w) - 1))
        self.assertAlmostEqual(m, r.mean, delta=1e-10)
        self.assertAlmostEqual(s, r.sd, delta=1e-10)
        self.assertEqual(r.winsorized, 1)

    def test_outlier_moves_robust_mean_far_less_than_mean(self) -> None:
        """A gross outlier shifts the ordinary mean much more."""
        clean = [10.1, 10.2, 9.9, 10.0, 10.3, 9.8, 10.15]
        dirty = [*clean, 15.0]
        shift_robust = abs(
            robust_algorithm_a(dirty).mean - robust_algorithm_a(clean).mean
        )
        shift_mean = abs(statistics.fmean(dirty) - statistics.fmean(clean))
        self.assertLess(shift_robust, 0.4 * shift_mean)

    def test_clean_normal_data_gives_mean_and_sd(self) -> None:
        """On normal data the robust values are near the parameters."""
        rng = random.Random(20261202)
        n = 3000
        data = [rng.gauss(10.0, 2.0) for _ in range(n)]
        r = robust_algorithm_a(data)
        self.assertLess(abs(r.mean - 10.0), 4.0 * 2.0 / math.sqrt(n))
        self.assertLess(abs(r.sd / 2.0 - 1.0), 0.04)

    def test_infinite_cutoff_is_mean_and_scaled_sd(self) -> None:
        """Without winsorizing the result is the mean and 1.134 times the sd."""
        data = [3.0, 4.0, 8.0, 1.0, 6.0]
        r = robust_algorithm_a(data, cutoff=1e9)
        self.assertAlmostEqual(r.mean, statistics.fmean(data), delta=1e-12)
        self.assertAlmostEqual(r.sd, 1.134 * statistics.stdev(data), delta=1e-12)
        self.assertEqual(r.cutoff, 1e9)

    def test_affine_and_permutation_invariance(self) -> None:
        """Scaling and shifting act on the results; order does not matter."""
        data = [10.1, 10.2, 9.9, 10.0, 10.3, 9.8, 15.0, 10.15]
        base = robust_algorithm_a(data)
        moved = robust_algorithm_a([-3.0 * v + 7.0 for v in data])
        self.assertAlmostEqual(moved.mean, -3.0 * base.mean + 7.0, delta=1e-8)
        self.assertAlmostEqual(moved.sd, 3.0 * base.sd, delta=1e-8)
        shuffled = list(reversed(data))
        self.assertAlmostEqual(
            robust_algorithm_a(shuffled).mean, base.mean, delta=1e-12
        )

    def test_refuses_degenerate_input(self) -> None:
        """Fewer than three results or a zero MAD is refused."""
        with self.assertRaises(ValueError):
            robust_algorithm_a([1.0, 2.0])
        with self.assertRaises(ValueError):
            robust_algorithm_a([1.0, 1.0, 1.0, 1.0, 9.0])
        with self.assertRaises(ValueError):
            robust_algorithm_a([1.0, 2.0, 3.0], cutoff=0.0)


class PerformanceScoreTests(StoredValueMixin):
    """The scores z, z' and zeta and their bands."""

    def test_fx_06_pt_consensus_z_and_zeta(self) -> None:
        """FX-06-PT-CONSENSUS: z = 1.4, zeta = 2.599734734."""
        z = z_score(10.48, 10.20, 0.20)
        zeta = zeta_score(10.48, 0.10, 10.20, 0.04)
        self.assertStored(z.value, "1.4")
        self.assertStored(zeta.value, "2.599734734")
        self.assertEqual(z.decision, "satisfactory")
        self.assertEqual(zeta.decision, "questionable")

    def test_fx_06_pt_consensus_agrees_with_existing_scores(self) -> None:
        """The module's zeta equals the one of ``proficiency_scores``."""
        old = proficiency_scores(10.48, 0.10, 10.20, 0.04, 0.20)
        self.assertAlmostEqual(
            zeta_score(10.48, 0.10, 10.20, 0.04).value, old.zeta, delta=1e-12
        )
        self.assertAlmostEqual(z_score(10.48, 10.20, 0.20).value, old.z, delta=1e-12)

    def test_z_prime_closed_form_and_limit(self) -> None:
        """The z-prime score is D / sqrt(sigma^2 + u^2), equal to z at u = 0."""
        zp = z_prime_score(10.48, 10.20, 0.20, 0.04)
        self.assertAlmostEqual(
            zp.value, 0.28 / math.sqrt(0.04 + 0.0016), delta=1e-12 * 7
        )
        self.assertLess(abs(zp.value), z_score(10.48, 10.20, 0.20).value)
        self.assertAlmostEqual(
            z_prime_score(10.48, 10.20, 0.20, 0.0).value,
            z_score(10.48, 10.20, 0.20).value,
            delta=1e-12,
        )

    def test_decision_bands_and_symmetry(self) -> None:
        """|s| <= 2 satisfactory, 2 < |s| < 3 questionable, |s| >= 3 not."""
        self.assertEqual(classify_score(2.0), "satisfactory")
        self.assertEqual(classify_score(-2.0), "satisfactory")
        self.assertEqual(classify_score(2.0001), "questionable")
        self.assertEqual(classify_score(-2.9999), "questionable")
        self.assertEqual(classify_score(3.0), "unsatisfactory")
        self.assertEqual(classify_score(-3.5), "unsatisfactory")
        self.assertEqual(classify_score(1.4, warning=1.0, action=1.5), "questionable")
        with self.assertRaises(ValueError):
            classify_score(1.0, warning=3.0, action=2.0)

    def test_refusals(self) -> None:
        """A zero spread or a negative uncertainty is refused."""
        with self.assertRaises(ValueError):
            z_score(1.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            z_prime_score(1.0, 0.0, 1.0, -0.1)
        with self.assertRaises(ValueError):
            zeta_score(1.0, 0.0, 0.0, 0.0)


class ConcordanceIntervalTests(StoredValueMixin):
    """Lin's concordance correlation with a Fisher-z interval."""

    X = [10.0, 12.0, 9.5, 11.0, 13.0, 10.5]

    def test_fx_06_ccc_bias_value_and_closed_form(self) -> None:
        """FX-06-CCC-BIAS: Pearson 1, concordance 0.7391304348."""
        y = [v + 1.0 for v in self.X]
        res = concordance_interval(self.X, y)
        self.assertStored(res.ccc, "0.7391304348")
        self.assertAlmostEqual(res.pearson, 1.0, delta=1e-12)
        mean = sum(self.X) / 6
        s2 = sum((v - mean) ** 2 for v in self.X) / 6
        self.assertAlmostEqual(res.ccc, 2 * s2 / (2 * s2 + 1.0), delta=1e-12)
        self.assertAlmostEqual(res.bias_correction, res.ccc, delta=1e-12)
        self.assertLess(res.interval[0], res.ccc)
        self.assertGreater(res.interval[1], res.ccc)

    def test_matches_point_estimator_and_bounds(self) -> None:
        """Same value as ``concordance_correlation``; CCC <= |Pearson r|."""
        rng = random.Random(11)
        for _ in range(20):
            a = [rng.gauss(0, 1) for _ in range(15)]
            b = [0.3 + 1.1 * v + rng.gauss(0, 0.5) for v in a]
            res = concordance_interval(a, b)
            self.assertAlmostEqual(res.ccc, concordance_correlation(a, b), delta=1e-12)
            self.assertLessEqual(res.ccc, abs(pearson_correlation(a, b)) + 1e-12)
            self.assertTrue(-1.0 < res.interval[0] < res.ccc < res.interval[1] < 1.0)

    def test_variance_equals_delta_method(self) -> None:
        """(n - 2) se^2 equals the delta-method variance under normality.

        The gradient of the estimator and the covariance of the first and
        second moments of a bivariate normal are written out independently
        of the formula in the module.
        """
        rng = random.Random(3)
        n = 25
        a = [rng.gauss(0, 1) for _ in range(n)]
        b = [0.4 + 1.2 * v + rng.gauss(0, 0.6) for v in a]
        mx, my = sum(a) / n, sum(b) / n
        sxx = sum((v - mx) ** 2 for v in a) / n
        syy = sum((v - my) ** 2 for v in b) / n
        sxy = sum((u - mx) * (v - my) for u, v in zip(a, b, strict=True)) / n
        d = sxx + syy + (mx - my) ** 2
        rc = 2 * sxy / d
        grad = [
            -2 * rc * (mx - my) / d,
            2 * rc * (mx - my) / d,
            -rc / d,
            -rc / d,
            2 / d,
        ]
        cov = [
            [sxx, sxy, 0, 0, 0],
            [sxy, syy, 0, 0, 0],
            [0, 0, 2 * sxx**2, 2 * sxy**2, 2 * sxx * sxy],
            [0, 0, 2 * sxy**2, 2 * syy**2, 2 * syy * sxy],
            [0, 0, 2 * sxx * sxy, 2 * syy * sxy, sxx * syy + sxy**2],
        ]
        var = sum(grad[i] * cov[i][j] * grad[j] for i in range(5) for j in range(5))
        res = concordance_interval(a, b)
        self.assertAlmostEqual(res.se**2 * (n - 2), var, delta=1e-9 * var)

    def test_perfect_agreement_is_a_point(self) -> None:
        """Identical readings give concordance 1 and a zero-width interval."""
        res = concordance_interval(self.X, self.X)
        self.assertEqual(res.ccc, 1.0)
        self.assertEqual(res.interval, (1.0, 1.0))
        self.assertEqual(res.se, 0.0)

    def test_symmetry_permutation_and_level(self) -> None:
        """Swapping methods or pairs leaves it unchanged; wider at 99 %."""
        rng = random.Random(5)
        a = [rng.gauss(0, 1) for _ in range(20)]
        b = [0.2 + v + rng.gauss(0, 0.4) for v in a]
        base = concordance_interval(a, b)
        swap = concordance_interval(b, a)
        self.assertAlmostEqual(base.interval[0], swap.interval[0], delta=1e-12)
        order = list(range(20))
        rng.shuffle(order)
        perm = concordance_interval([a[i] for i in order], [b[i] for i in order])
        self.assertAlmostEqual(base.interval[1], perm.interval[1], delta=1e-12)
        wide = concordance_interval(a, b, level=0.99)
        self.assertLess(wide.interval[0], base.interval[0])
        self.assertGreater(wide.interval[1], base.interval[1])

    def test_refusals(self) -> None:
        """Too few pairs, a constant sample or negative correlation fail."""
        with self.assertRaises(ValueError):
            concordance_interval([1.0, 2.0], [1.0, 2.0])
        with self.assertRaises(ValueError):
            concordance_interval([1.0, 1.0, 1.0], [1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            concordance_interval([1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0])

    def test_coverage_within_monte_carlo_error(self) -> None:
        """Coverage of the true CCC at n = 60 is near 0.95 (seed 20261202)."""
        rng = random.Random(20261202)
        rho, shift, scale = 0.8, 0.5, 1.3
        truth = 2 * rho * scale / (1 + scale * scale + shift * shift)
        reps, n, hit = 2000, 60, 0
        for _ in range(reps):
            a = [rng.gauss(0, 1) for _ in range(n)]
            b = [
                shift + scale * (rho * v + math.sqrt(1 - rho * rho) * rng.gauss(0, 1))
                for v in a
            ]
            lo, hi = concordance_interval(a, b).interval
            hit += lo <= truth <= hi
        mcse = math.sqrt(0.95 * 0.05 / reps)
        self.assertLess(abs(hit / reps - 0.95), 4.0 * mcse)


def table_ratings(table: list[list[int]]) -> tuple[list[int], list[int]]:
    """Expand a contingency table into two rating lists.

    Args:
        table: Counts, rows for rater A and columns for rater B.

    Returns:
        The ratings of A and of B, one entry per subject.

    References:
        No mathematical equation is evaluated.

    """
    a: list[int] = []
    b: list[int] = []
    for i, row in enumerate(table):
        for j, count in enumerate(row):
            a.extend([i] * count)
            b.extend([j] * count)
    return a, b


class GwetAc1Tests(unittest.TestCase):
    """Gwet's AC1 for two raters."""

    def test_hand_case_two_categories(self) -> None:
        """Table [[40, 5], [10, 45]]: pa 0.85, pi 0.475, AC1 0.350/0.50125."""
        a, b = table_ratings([[40, 5], [10, 45]])
        res = gwet_ac1(a, b)
        pi = (45 / 100 + 50 / 100) / 2
        pe = 2 * pi * (1 - pi)
        self.assertAlmostEqual(res.observed_agreement, 0.85, delta=1e-12)
        self.assertAlmostEqual(res.chance_agreement, pe, delta=1e-12)
        self.assertAlmostEqual(res.ac1, (0.85 - pe) / (1 - pe), delta=1e-12)
        self.assertAlmostEqual(res.ac1, 0.7007481296758, delta=1e-12)

    def test_three_categories_formula(self) -> None:
        """AC1 recomputed from the marginals of a 3 x 3 table."""
        table = [[20, 5, 1], [4, 15, 6], [1, 4, 19]]
        a, b = table_ratings(table)
        res = gwet_ac1(a, b)
        n = 75
        pa = (20 + 15 + 19) / n
        pi = [
            (sum(table[k]) + sum(row[k] for row in table)) / (2 * n) for k in range(3)
        ]
        pe = sum(p * (1 - p) for p in pi) / 2
        self.assertAlmostEqual(res.ac1, (pa - pe) / (1 - pe), delta=1e-12)

    def test_perfect_agreement_is_one(self) -> None:
        """Identical ratings give AC1 = 1, also when one category dominates."""
        ratings = [0, 1, 2, 1, 0, 2, 2, 1]
        self.assertAlmostEqual(gwet_ac1(ratings, ratings).ac1, 1.0, delta=1e-12)
        only = [1] * 10
        res = gwet_ac1(only, only, categories=[0, 1])
        self.assertAlmostEqual(res.ac1, 1.0, delta=1e-12)
        self.assertEqual(res.chance_agreement, 0.0)

    def test_stable_at_high_prevalence(self) -> None:
        """Raw agreement 0.90 with one dominant category: AC1 above kappa."""
        a, b = table_ratings([[88, 5], [5, 2]])
        res = gwet_ac1(a, b)
        pa = 0.90
        p1 = (93 + 93) / 200
        kappa = (pa - (p1**2 + (1 - p1) ** 2)) / (1 - (p1**2 + (1 - p1) ** 2))
        self.assertGreater(res.ac1, kappa)
        self.assertGreater(res.ac1, 0.85)

    def test_label_and_order_invariance(self) -> None:
        """Relabelling categories and permuting subjects leave AC1 alone."""
        a, b = table_ratings([[20, 5, 1], [4, 15, 6], [1, 4, 19]])
        base = gwet_ac1(a, b)
        names = {0: "x", 1: "y", 2: "z"}
        relabelled = gwet_ac1([names[v] for v in a], [names[v] for v in b])
        self.assertAlmostEqual(relabelled.ac1, base.ac1, delta=1e-12)
        self.assertAlmostEqual(relabelled.se, base.se, delta=1e-12)
        rng = random.Random(2)
        order = list(range(len(a)))
        rng.shuffle(order)
        shuffled = gwet_ac1([a[i] for i in order], [b[i] for i in order])
        self.assertAlmostEqual(shuffled.se, base.se, delta=1e-12)
        swapped = gwet_ac1(b, a)
        self.assertAlmostEqual(swapped.ac1, base.ac1, delta=1e-12)

    def test_standard_error_close_to_jackknife(self) -> None:
        """The linearization se is within 10 % of the delete-one jackknife."""
        a, b = table_ratings([[60, 8], [12, 20]])
        n = len(a)
        res = gwet_ac1(a, b)
        loo = [gwet_ac1(a[:i] + a[i + 1 :], b[:i] + b[i + 1 :]).ac1 for i in range(n)]
        mean = sum(loo) / n
        jack = math.sqrt((n - 1) / n * sum((v - mean) ** 2 for v in loo))
        self.assertLess(abs(res.se / jack - 1.0), 0.10)

    def test_independent_ratings_give_zero_within_mcse(self) -> None:
        """Independent random ratings: mean AC1 near 0 (seed 20261202)."""
        rng = random.Random(20261202)
        reps, n = 1500, 80
        values, covered = [], 0
        for _ in range(reps):
            a = [rng.choice((0, 1, 2)) for _ in range(n)]
            b = [rng.choice((0, 1, 2)) for _ in range(n)]
            res = gwet_ac1(a, b, categories=[0, 1, 2])
            values.append(res.ac1)
            covered += res.interval[0] <= 0.0 <= res.interval[1]
        mcse = statistics.stdev(values) / math.sqrt(reps)
        # The ratio estimator has a small finite-sample bias of order 1 / n.
        self.assertLess(abs(statistics.fmean(values)), 5.0 * mcse)
        cov_mcse = math.sqrt(0.95 * 0.05 / reps)
        self.assertLess(abs(covered / reps - 0.95), 4.0 * cov_mcse)

    def test_refusals(self) -> None:
        """Mismatched lengths, one category or unknown labels fail."""
        with self.assertRaises(ValueError):
            gwet_ac1([0, 1], [0])
        with self.assertRaises(ValueError):
            gwet_ac1([1, 1, 1], [1, 1, 1])
        with self.assertRaises(ValueError):
            gwet_ac1([0, 1, 2], [0, 1, 2], categories=[0, 1])


def alpha_from_covariance(cov: list[list[float]]) -> float:
    """Return Cronbach's alpha of the sum score of a covariance matrix.

    Args:
        cov: Item covariance matrix.

    Returns:
        ``k / (k - 1) * (1 - trace / sum of all entries)``.

    References:
        [EQ-MEAS-REL-003].

    """
    k = len(cov)
    total = sum(sum(row) for row in cov)
    trace = sum(cov[i][i] for i in range(k))
    return k / (k - 1) * (1.0 - trace / total)


class McDonaldOmegaTests(StoredValueMixin):
    """Omega of a one-factor model, alpha and correlated errors."""

    def implied(
        self,
        loadings: list[float],
        errors: list[list[float]] | None = None,
    ) -> list[list[float]]:
        """Return the covariance of standardized items from a one-factor model.

        Args:
            loadings: Loadings.
            errors: Optional error covariances; the diagonal is replaced by
                ``1 - loading^2``.

        Returns:
            ``lambda lambda' + Psi``.

        References:
            [EQ-MEAS-PT-005].

        """
        k = len(loadings)
        out = [[loadings[i] * loadings[j] for j in range(k)] for i in range(k)]
        for i in range(k):
            out[i][i] += 1.0 - loadings[i] ** 2
            if errors is not None:
                for j in range(k):
                    if i != j:
                        out[i][j] += errors[i][j]
        return out

    def test_equal_loadings_omega_equals_alpha(self) -> None:
        """Under essential tau-equivalence and uncorrelated errors omega = alpha."""
        lam = [0.6, 0.6, 0.6, 0.6, 0.6]
        omega = mcdonald_omega(lam).omega
        alpha = alpha_from_covariance(self.implied(lam))
        self.assertAlmostEqual(omega, alpha, delta=1e-12)

    def test_unequal_loadings_alpha_is_lower_bound(self) -> None:
        """With unequal loadings alpha < omega, omega from the closed form."""
        lam = [0.9, 0.7, 0.5, 0.3]
        res = mcdonald_omega(lam)
        total = sum(lam) ** 2 + sum(1 - v * v for v in lam)
        self.assertAlmostEqual(res.omega, sum(lam) ** 2 / total, delta=1e-12)
        self.assertLess(alpha_from_covariance(self.implied(lam)), res.omega)

    def test_roadmap_correlated_error_case(self) -> None:
        """Four loadings 0.7, two error pairs of covariance 0.3 (roadmap F2).

        Alpha 0.852 against a true reliability of 0.708; no fixture ID, the
        printed values are recomputed from the implied covariance.
        """
        lam = [0.7] * 4
        err = [[0.0] * 4 for _ in range(4)]
        for i, j in ((0, 1), (2, 3)):
            err[i][j] = err[j][i] = 0.3
        cov = self.implied(lam, err)
        self.assertStored(alpha_from_covariance(cov), "0.852")
        res = mcdonald_omega(lam, error_covariances=err)
        self.assertStored(res.omega, "0.708")
        self.assertAlmostEqual(res.omega, 7.84 / 11.08, delta=1e-12)
        self.assertGreater(alpha_from_covariance(cov), res.omega)
        self.assertGreater(mcdonald_omega(lam).omega, res.omega)

    def test_uniquenesses_given_explicitly(self) -> None:
        """Explicit uniquenesses replace 1 - loading^2 (unstandardized items)."""
        res = mcdonald_omega([2.0, 1.0, 1.5], uniquenesses=[1.0, 0.5, 0.8])
        self.assertAlmostEqual(res.common_variance, 4.5**2, delta=1e-12)
        self.assertAlmostEqual(res.omega, 20.25 / (20.25 + 2.3), delta=1e-12)

    def test_sign_flip_and_order_invariance(self) -> None:
        """Reordering items leaves omega unchanged; a flipped loading lowers it."""
        lam = [0.8, 0.6, 0.7]
        self.assertAlmostEqual(
            mcdonald_omega(lam).omega,
            mcdonald_omega(list(reversed(lam))).omega,
            delta=1e-12,
        )
        self.assertLess(
            mcdonald_omega([0.8, -0.6, 0.7]).omega, mcdonald_omega(lam).omega
        )

    def test_refusals(self) -> None:
        """Too few items, loadings of modulus one or bad matrices fail."""
        with self.assertRaises(ValueError):
            mcdonald_omega([0.5])
        with self.assertRaises(ValueError):
            mcdonald_omega([0.5, 1.0])
        with self.assertRaises(ValueError):
            mcdonald_omega([0.5, 0.5], uniquenesses=[0.5, 0.0])
        with self.assertRaises(ValueError):
            mcdonald_omega([0.5, 0.5], error_covariances=[[0.0, 0.1], [0.2, 0.0]])


class RepeatedBlandAltmanTests(unittest.TestCase):
    """Limits of agreement with repeated readings, true value constant."""

    def test_hand_case_positive_interaction(self) -> None:
        """Three individuals, two readings per method, by hand.

        Differences of means 1, 4 and 8 (bias 13/3, variance 37/3); pooled
        within variances 4/3 and 2; mean noise 5/3; interaction 32/3; the
        variance of a single-reading difference is 14.
        """
        subjects = [
            ([1.0, 3.0], [0.0, 2.0]),
            ([6.0, 8.0], [2.0, 4.0]),
            ([9.0, 9.0], [0.0, 2.0]),
        ]
        res = repeated_bland_altman(subjects)
        self.assertAlmostEqual(res.bias, 13 / 3, delta=1e-12)
        self.assertAlmostEqual(res.within_variance_1, 4 / 3, delta=1e-12)
        self.assertAlmostEqual(res.within_variance_2, 2.0, delta=1e-12)
        self.assertAlmostEqual(res.interaction_variance_raw, 32 / 3, delta=1e-12)
        self.assertAlmostEqual(res.difference_variance, 14.0, delta=1e-12)
        self.assertAlmostEqual(res.bias_se, math.sqrt(37 / 3 / 3), delta=1e-12)
        spread = 1.96 * math.sqrt(14.0)
        self.assertAlmostEqual(res.limits[0], 13 / 3 - spread, delta=1e-12)
        self.assertAlmostEqual(res.limits[1], 13 / 3 + spread, delta=1e-12)

    def test_negative_interaction_estimate_is_kept_raw(self) -> None:
        """Equal individual differences give a negative raw estimate, zero used."""
        subjects = [
            ([1.0, 3.0], [0.0, 2.0]),
            ([4.0, 6.0], [3.0, 5.0]),
            ([7.0, 7.0], [5.0, 7.0]),
        ]
        res = repeated_bland_altman(subjects)
        self.assertAlmostEqual(res.interaction_variance_raw, -5 / 3, delta=1e-12)
        self.assertEqual(res.interaction_variance, 0.0)
        self.assertAlmostEqual(
            res.difference_variance,
            res.within_variance_1 + res.within_variance_2,
            delta=1e-12,
        )

    def test_shift_and_order_invariance(self) -> None:
        """A constant added to method 1 moves the bias only; order is free."""
        rng = random.Random(9)
        subjects = []
        for _ in range(12):
            mu = rng.gauss(0, 3)
            subjects.append(
                (
                    [mu + rng.gauss(0, 1) for _ in range(3)],
                    [mu + rng.gauss(0, 1) for _ in range(2)],
                )
            )
        base = repeated_bland_altman(subjects)
        shifted = repeated_bland_altman(
            [([v + 2.5 for v in f], s) for f, s in subjects]
        )
        self.assertAlmostEqual(shifted.bias, base.bias + 2.5, delta=1e-10)
        self.assertAlmostEqual(
            shifted.difference_variance, base.difference_variance, delta=1e-10
        )
        rev = repeated_bland_altman(list(reversed(subjects)))
        self.assertAlmostEqual(rev.limits[0], base.limits[0], delta=1e-10)
        self.assertAlmostEqual(rev.bias_interval[1], base.bias_interval[1], delta=1e-10)

    def test_agrees_with_single_reading_analysis_when_balanced_and_exact(self) -> None:
        """With no interaction and no noise it matches the paired analysis.

        Methods that differ by a constant and have zero within variance give
        limits that collapse to the bias, as in ``bland_altman``.
        """
        subjects = [([v, v], [v - 1.0, v - 1.0]) for v in (3.0, 5.0, 8.0, 9.5)]
        res = repeated_bland_altman(subjects)
        ba = bland_altman(
            [v for v in (3.0, 5.0, 8.0, 9.5)], [v - 1.0 for v in (3.0, 5.0, 8.0, 9.5)]
        )
        self.assertAlmostEqual(res.bias, ba.mean_difference, delta=1e-12)
        self.assertAlmostEqual(res.limits[0], ba.limits[0], delta=1e-12)
        self.assertEqual(res.difference_variance, 0.0)

    def simulate(
        self, rng: random.Random, n: int, m1: int, m2: int, sb: tuple[float, float]
    ) -> list[tuple[list[float], list[float]]]:
        """Draw one study from the model with bias 0.7 and within sd 1 and 1.

        Args:
            rng: Random generator.
            n: Number of individuals.
            m1: Readings per individual by method 1.
            m2: Readings per individual by method 2.
            sb: Standard deviations of the method-by-individual effects.

        Returns:
            Readings per individual.

        References:
            [EQ-MEAS-PT-006].

        """
        out = []
        for _ in range(n):
            mu = rng.gauss(0.0, 5.0)
            b1, b2 = rng.gauss(0.0, sb[0]), rng.gauss(0.0, sb[1])
            out.append(
                (
                    [mu + 0.7 + b1 + rng.gauss(0.0, 1.0) for _ in range(m1)],
                    [mu + b2 + rng.gauss(0.0, 1.0) for _ in range(m2)],
                )
            )
        return out

    def test_unbiased_components_and_bias_coverage(self) -> None:
        """Components are unbiased and the bias interval covers (seed 20261202)."""
        rng = random.Random(20261202)
        reps, hit = 1500, 0
        raw, w1 = [], []
        for _ in range(reps):
            res = repeated_bland_altman(self.simulate(rng, 40, 3, 2, (0.5, 0.3)))
            raw.append(res.interaction_variance_raw)
            w1.append(res.within_variance_1)
            hit += res.bias_interval[0] <= 0.7 <= res.bias_interval[1]
        for values, truth in ((raw, 0.34), (w1, 1.0)):
            mcse = statistics.stdev(values) / math.sqrt(reps)
            self.assertLess(abs(statistics.fmean(values) - truth), 4.0 * mcse)
        mcse_cov = math.sqrt(0.95 * 0.05 / reps)
        self.assertLess(abs(hit / reps - 0.95), 4.0 * mcse_cov)

    def test_naive_pooling_is_overconfident(self) -> None:
        """Treating all pairs as independent undercovers; the analysis does not."""
        rng = random.Random(77)
        reps, n, m = 1000, 40, 3
        proper = naive = 0
        for _ in range(reps):
            data = self.simulate(rng, n, m, m, (0.8, 0.6))
            res = repeated_bland_altman(data)
            proper += res.bias_interval[0] <= 0.7 <= res.bias_interval[1]
            diffs = [a - b for f, s in data for a, b in zip(f, s, strict=True)]
            half = 1.96 * statistics.stdev(diffs) / math.sqrt(len(diffs))
            naive += abs(statistics.fmean(diffs) - 0.7) <= half
        mcse = math.sqrt(0.95 * 0.05 / reps)
        self.assertLess(abs(proper / reps - 0.95), 4.0 * mcse)
        self.assertLess(naive / reps, 0.92)

    def test_limits_cover_new_single_differences(self) -> None:
        """About 95 % of fresh single-reading differences fall in the limits."""
        rng = random.Random(31)
        data = self.simulate(rng, 400, 3, 3, (0.5, 0.3))
        res = repeated_bland_altman(data)
        fresh = self.simulate(rng, 4000, 1, 1, (0.5, 0.3))
        inside = sum(res.limits[0] <= f[0] - s[0] <= res.limits[1] for f, s in fresh)
        mcse = math.sqrt(0.95 * 0.05 / 4000)
        self.assertLess(abs(inside / 4000 - 0.95), 5.0 * mcse + 0.01)

    def test_refusals(self) -> None:
        """Too few individuals, no replication or an empty method fail."""
        with self.assertRaises(ValueError):
            repeated_bland_altman([([1.0, 2.0], [1.0, 2.0])] * 2)
        with self.assertRaises(ValueError):
            repeated_bland_altman([([1.0], [1.0]), ([2.0], [2.5]), ([3.0], [3.1])])
        with self.assertRaises(ValueError):
            repeated_bland_altman([([1.0, 2.0], []), ([1.0], [1.0]), ([2.0], [1.0])])


if __name__ == "__main__":
    unittest.main()
