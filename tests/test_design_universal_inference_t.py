"""Tests for the universal-inference e-process of a normal mean.

No fixture of the roadmap covers this construction (the running likelihood
ratio of universal inference is classical and was not read), so every
expected number comes from a route recomputed in this file:

- the e-value against a direct product of normal densities over a numerical
  maximisation of the null likelihood in the standard deviation;
- the predictable estimates against the definition from the earlier
  readings only, and the invariance of the e-value to a change of location
  and scale of data, null and prior;
- the supermartingale property under the null: the likelihood ratio at the
  true parameter dominates the e-value pathwise (1e-12), has expectation one
  by Gauss-Hermite quadrature, and ``E[E_1]`` has a closed form checked by
  Simpson integration and ``E[E_2]``, ``E[E_3]`` are below one by quadrature;
- the confidence sequence against bisection on the e-process, and the
  equivalence of crossing ``1/alpha`` and leaving the sequence;
- seeded type I error, coverage and power within Monte Carlo standard
  errors, and a comparison with the scale-invariant t sequence.
"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.measurement.design import (
    UniversalTProcess,
    gaussian_t_confidence_sequence,
    predictable_normal_estimates,
    simulate_universal_t_study,
    universal_t_confidence_sequence,
    universal_t_e_process,
    universal_t_log_e_process,
    universal_t_log_numerator,
)
from uncertis.uq.modeling import gauss_hermite

REL = 1e-12
PRIOR = {"prior_mean": 0.3, "prior_scale": 1.4, "prior_weight": 2.0, "prior_df": 3.0}


def _log_normal(x: float, mean: float, var: float) -> float:
    """Return the log density of ``N(mean, var)`` at ``x``."""
    return -0.5 * math.log(2.0 * math.pi * var) - (x - mean) ** 2 / (2.0 * var)


def _direct_estimates(
    xs: list[float], mu_p: float, s_p: float, w: float, nu: float
) -> list[tuple[float, float]]:
    """Return the predictable estimates from the definition, two-pass sums."""
    out = []
    for i in range(len(xs)):
        past = xs[:i]
        k = len(past)
        mean = sum(past) / k if k else 0.0
        ss = sum((x - mean) ** 2 for x in past)
        out.append(((w * mu_p + sum(past)) / (w + k), (nu * s_p * s_p + ss) / (nu + k)))
    return out


def _max_null_loglik(xs: list[float], mu0: float) -> float:
    """Return ``max_sigma sum log N(x; mu0, sigma^2)`` by golden-section search."""

    def f(log_s: float) -> float:
        var = math.exp(2.0 * log_s)
        return sum(_log_normal(x, mu0, var) for x in xs)

    lo, hi = -12.0, 12.0
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = hi - phi * (hi - lo), lo + phi * (hi - lo)
    for _ in range(200):
        if f(c) > f(d):
            hi, d = d, c
            c = hi - phi * (hi - lo)
        else:
            lo, c = c, d
            d = lo + phi * (hi - lo)
    return f(0.5 * (lo + hi))


def _direct_log_e(xs: list[float], mu0: float, prior: dict[str, float]) -> list[float]:
    """Return ``log E_n`` from densities and a numerical null maximum."""
    est = _direct_estimates(
        xs,
        prior["prior_mean"],
        prior["prior_scale"],
        prior["prior_weight"],
        prior["prior_df"],
    )
    out = []
    acc = 0.0
    for n, (x, (m, s2)) in enumerate(zip(xs, est, strict=True), start=1):
        acc += _log_normal(x, m, s2)
        out.append(acc - _max_null_loglik(xs[:n], mu0))
    return out


class EValueTests(unittest.TestCase):
    """The e-value against direct definitions."""

    xs = [0.8, -0.4, 1.9, 0.2, 1.1, -0.7, 0.9, 1.4]

    def test_estimates_use_only_earlier_readings(self) -> None:
        """Predictable estimates equal the definition to 1e-12 and ignore the future."""
        got = predictable_normal_estimates(self.xs, **PRIOR)
        want = _direct_estimates(self.xs, 0.3, 1.4, 2.0, 3.0)
        for (m, s), (m2, s2) in zip(got, want, strict=True):
            self.assertLess(abs(m - m2), REL * max(1.0, abs(m2)))
            self.assertLess(abs(s - s2), REL * s2)
        self.assertEqual(got[0], (0.3, 1.4**2))
        for cut in range(1, len(self.xs)):
            changed = self.xs[:cut] + [99.0] * (len(self.xs) - cut)
            again = predictable_normal_estimates(changed, **PRIOR)
            self.assertEqual(got[: cut + 1], again[: cut + 1])

    def test_log_e_value_equals_the_density_ratio(self) -> None:
        """``log E_n`` equals the plug-in density over a numerical null maximum."""
        for mu0 in (0.0, 0.5, -1.0):
            got = universal_t_log_e_process(self.xs, mu0, **PRIOR)
            want = _direct_log_e(self.xs, mu0, PRIOR)
            for g, w in zip(got, want, strict=True):
                self.assertLess(abs(g - w), 1e-8, msg=f"mu0={mu0}")

    def test_numerator_is_free_of_the_null_mean(self) -> None:
        """``log E_n`` minus ``(n/2) log(2 pi e V_n / n)`` is free of ``mu0``."""
        num = universal_t_log_numerator(self.xs, **PRIOR)
        for mu0 in (-2.0, 0.0, 3.0):
            logs = universal_t_log_e_process(self.xs, mu0, **PRIOR)
            v = 0.0
            for n, (x, e, a) in enumerate(
                zip(self.xs, logs, num, strict=True), start=1
            ):
                v += (x - mu0) ** 2
                shift = 0.5 * n * math.log(2.0 * math.pi * math.e * v / n)
                self.assertLess(abs(e - shift - a), REL * max(1.0, abs(a)))

    def test_location_and_scale_equivariance(self) -> None:
        """Affine maps of data, null and prior leave the e-value unchanged (1e-11)."""
        base = universal_t_log_e_process(self.xs, 0.4, **PRIOR)
        for loc, scale in ((0.0, 3.0), (-5.0, 1.0), (2.5, 0.25)):
            ys = [loc + scale * x for x in self.xs]
            prior = {
                "prior_mean": loc + scale * PRIOR["prior_mean"],
                "prior_scale": scale * PRIOR["prior_scale"],
                "prior_weight": PRIOR["prior_weight"],
                "prior_df": PRIOR["prior_df"],
            }
            moved = universal_t_log_e_process(ys, loc + scale * 0.4, **prior)
            for a, b in zip(base, moved, strict=True):
                self.assertLess(abs(a - b), 1e-11)

    def test_degenerate_and_validation(self) -> None:
        """Readings equal to the null give ``-inf``; bad arguments raise."""
        self.assertEqual(universal_t_log_e_process([1.0, 1.0], 1.0), (-math.inf,) * 2)
        proc = universal_t_e_process([1.0, 1.0], null_mean=1.0)
        self.assertFalse(proc.rejects)
        self.assertEqual(proc.anytime_p_value, 1.0)
        with self.assertRaises(ValueError):
            universal_t_log_e_process([], 0.0)
        with self.assertRaises(ValueError):
            universal_t_log_e_process([1.0, math.nan], 0.0)
        with self.assertRaises(ValueError):
            universal_t_log_e_process([1.0], 0.0, prior_scale=0.0)
        with self.assertRaises(ValueError):
            universal_t_log_e_process([1.0], 0.0, prior_weight=-1.0)
        with self.assertRaises(ValueError):
            universal_t_e_process([1.0], null_mean=0.0, alpha=1.0)
        with self.assertRaises(ValueError):
            universal_t_confidence_sequence([1.0], 0.0)
        with self.assertRaises(ValueError):
            simulate_universal_t_study(0.0, 0.0, 1.0, 1)
        with self.assertRaises(ValueError):
            simulate_universal_t_study(0.0, 0.0, 1.0, 5, replications=3)

    def test_stopping_and_anytime_p_value(self) -> None:
        """First crossing and ``min(1, 1/max E)`` against the log path."""
        xs = [2.1, 1.7, 2.6, 1.9, 2.4, 2.2, 1.8, 2.5]
        proc = universal_t_e_process(xs, null_mean=0.0, alpha=0.05)
        self.assertIsInstance(proc, UniversalTProcess)
        logs = universal_t_log_e_process(xs, 0.0)
        self.assertEqual(proc.log_e_values, logs)
        first = next(n for n, v in enumerate(logs, start=1) if v >= math.log(20.0))
        self.assertEqual(proc.stop_index, first)
        self.assertTrue(proc.rejects)
        self.assertAlmostEqual(proc.anytime_p_value, min(1.0, math.exp(-max(logs))), 15)


def _simpson(f: object, a: float, b: float, n: int) -> float:
    """Return Simpson's rule for ``f`` on ``[a, b]`` with ``n`` (even) panels."""
    h = (b - a) / n
    total = f(a) + f(b)  # type: ignore[operator]
    for i in range(1, n):
        total += (4 if i % 2 else 2) * f(a + i * h)  # type: ignore[operator]
    return total * h / 3.0


class SupermartingaleTests(unittest.TestCase):
    """The e-process is dominated by a martingale with expectation one."""

    def test_pathwise_domination_by_the_true_likelihood_ratio(self) -> None:
        """``log E_n <= log M_n`` at 1e-12 on 200 null sequences, several sigma."""
        rng = random.Random(4)
        for sigma in (0.5, 1.0, 4.0):
            for _ in range(60):
                xs = [rng.gauss(0.7, sigma) for _ in range(10)]
                logs = universal_t_log_e_process(xs, 0.7, **PRIOR)
                est = predictable_normal_estimates(xs, **PRIOR)
                acc = 0.0
                for x, (m, s2), e in zip(xs, est, logs, strict=True):
                    acc += _log_normal(x, m, s2) - _log_normal(x, 0.7, sigma * sigma)
                    self.assertLessEqual(e, acc + 1e-12)

    def test_dominating_martingale_has_expectation_one(self) -> None:
        """Quadrature: ``E[M_2] = 1`` (1e-8), ``E[M_3] = 1`` (1e-4), ``E[E_n] < 1``."""
        mu0, sigma = 0.0, 1.3
        z, w = gauss_hermite(40)
        prior = {
            "prior_mean": 0.4,
            "prior_scale": 1.0,
            "prior_weight": 1.0,
            "prior_df": 1.0,
        }
        m2 = e2 = 0.0
        for z1, w1 in zip(z, w, strict=True):
            for z2, w2 in zip(z, w, strict=True):
                xs = [mu0 + sigma * z1, mu0 + sigma * z2]
                est = predictable_normal_estimates(xs, **prior)
                log_m = sum(
                    _log_normal(x, m, s2) - _log_normal(x, mu0, sigma**2)
                    for x, (m, s2) in zip(xs, est, strict=True)
                )
                m2 += w1 * w2 * math.exp(log_m)
                e2 += (
                    w1 * w2 * math.exp(universal_t_log_e_process(xs, mu0, **prior)[-1])
                )
        self.assertLess(abs(m2 - 1.0), 1e-8)
        self.assertLess(e2, 1.0)
        z, w = gauss_hermite(24)
        m3 = e3 = 0.0
        for z1, w1 in zip(z, w, strict=True):
            for z2, w2 in zip(z, w, strict=True):
                for z3, w3 in zip(z, w, strict=True):
                    xs = [mu0 + sigma * t for t in (z1, z2, z3)]
                    est = predictable_normal_estimates(xs, **prior)
                    log_m = sum(
                        _log_normal(x, m, s2) - _log_normal(x, mu0, sigma**2)
                        for x, (m, s2) in zip(xs, est, strict=True)
                    )
                    wt = w1 * w2 * w3
                    m3 += wt * math.exp(log_m)
                    e3 += wt * math.exp(universal_t_log_e_process(xs, mu0, **prior)[-1])
        self.assertLess(abs(m3 - 1.0), 1e-4)  # accuracy of the 24-node rule
        self.assertLess(e3, 1.0)

    def test_first_e_value_has_a_closed_form_mean(self) -> None:
        """``E[E_1]`` equals the folded-normal expression and Simpson integration."""
        mu0, sigma, m0, s0 = 0.2, 1.1, 0.9, 1.6
        prior = {
            "prior_mean": m0,
            "prior_scale": s0,
            "prior_weight": 1.0,
            "prior_df": 1.0,
        }

        def density(x: float) -> float:
            return math.exp(
                universal_t_log_e_process([x], mu0, **prior)[0]
                + _log_normal(x, mu0, sigma**2)
            )

        # The integrand is smooth on each side of mu0, so Simpson per side is exact
        # to rounding at this resolution.
        left = _simpson(density, mu0 - 14.0 * sigma, mu0, 40000)
        right = _simpson(density, mu0, mu0 + 14.0 * sigma, 40000)
        # Product of two normal densities, then the mean of |X - mu0| (folded normal).
        var_c = s0**2 * sigma**2 / (s0**2 + sigma**2)
        mean_c = (m0 * sigma**2 + mu0 * s0**2) / (s0**2 + sigma**2) - mu0
        evid = math.exp(_log_normal(mu0, m0, s0**2 + sigma**2))
        sd = math.sqrt(var_c)
        t = mean_c / sd
        phi = math.exp(-0.5 * t * t) / math.sqrt(2.0 * math.pi)
        cdf = 0.5 * (1.0 + math.erf(t / math.sqrt(2.0)))
        folded = sd * (2.0 * phi + t * (2.0 * cdf - 1.0))
        closed = math.sqrt(2.0 * math.pi * math.e) * evid * folded
        self.assertLess(abs(left + right - closed), 1e-9)
        self.assertLess(closed, 1.0)

    def test_type_i_error_by_ville(self) -> None:
        """Crossing frequency under the null is at most ``alpha`` (4 MCSE)."""
        for sigma, seed in ((1.0, 11), (5.0, 12)):
            study = simulate_universal_t_study(
                0.0, 0.0, sigma, 50, replications=1500, seed=seed, prior_scale=sigma
            )
            self.assertLessEqual(
                study.universal_rejection_rate, 0.05 + 4.0 * study.rejection_mcse
            )
            self.assertLessEqual(
                study.t_rejection_rate, 0.05 + 4.0 * study.rejection_mcse
            )


class ConfidenceSequenceTests(unittest.TestCase):
    """The closed-form sequence is the set where the e-process is below ``1/alpha``."""

    def test_interval_matches_bisection_on_the_e_process(self) -> None:
        """Ends equal the roots of ``log E_n(mu0) = log(1/alpha)`` (1e-9)."""
        rng = random.Random(21)
        xs = [rng.gauss(1.0, 2.0) for _ in range(12)]
        alpha = 0.1
        cs = universal_t_confidence_sequence(
            xs, alpha, running_intersection=False, **PRIOR
        )
        target = math.log(1.0 / alpha)
        for n in range(1, len(xs) + 1):
            xbar = sum(xs[:n]) / n
            lo, up = cs.interval(n)
            self.assertLess(lo, xbar)
            self.assertLess(xbar, up)
            self.assertLess(
                universal_t_log_e_process(xs[:n], xbar, **PRIOR)[-1], target
            )
            for side, end in ((1.0, up), (-1.0, lo)):
                inside, outside = xbar, xbar + side * 1000.0
                self.assertGreater(
                    universal_t_log_e_process(xs[:n], outside, **PRIOR)[-1], target
                )
                for _ in range(200):
                    mid = 0.5 * (inside + outside)
                    value = universal_t_log_e_process(xs[:n], mid, **PRIOR)[-1]
                    if value < target:
                        inside = mid
                    else:
                        outside = mid
                self.assertLess(
                    abs(inside - end), 1e-9 * max(1.0, abs(end)), msg=str(n)
                )

    def test_leaving_the_sequence_is_crossing_the_threshold(self) -> None:
        """The running sequence excludes ``mu0`` iff the path crosses ``1/alpha``."""
        rng = random.Random(22)
        xs = [rng.gauss(0.8, 1.0) for _ in range(30)]
        alpha = 0.05
        cs = universal_t_confidence_sequence(xs, alpha)
        target = math.log(1.0 / alpha)
        for j in range(-30, 31):
            mu0 = 0.8 + 0.07 * j
            logs = universal_t_log_e_process(xs, mu0)
            for n in range(1, len(xs) + 1):
                crossed = max(logs[:n]) >= target
                lo, up = cs.interval(n)
                outside = not lo < mu0 < up
                margin = min(abs(mu0 - lo), abs(mu0 - up))
                if margin > 1e-7:
                    self.assertEqual(crossed, outside, msg=f"{mu0} {n}")

    def test_intervals_are_nested_and_scale_with_the_data(self) -> None:
        """Running intersection is nested; the width scales with the data scale."""
        rng = random.Random(23)
        xs = [rng.gauss(0.0, 1.0) for _ in range(25)]
        cs = universal_t_confidence_sequence(xs, 0.05, **PRIOR)
        for a, b in zip(cs.lower, cs.lower[1:], strict=False):
            self.assertLessEqual(a, b)
        for a, b in zip(cs.upper, cs.upper[1:], strict=False):
            self.assertGreaterEqual(a, b)
        scaled = universal_t_confidence_sequence(
            [4.0 * x for x in xs],
            0.05,
            prior_mean=4.0 * PRIOR["prior_mean"],
            prior_scale=4.0 * PRIOR["prior_scale"],
            prior_weight=PRIOR["prior_weight"],
            prior_df=PRIOR["prior_df"],
        )
        for a, b in zip(cs.widths, scaled.widths, strict=True):
            self.assertLess(abs(4.0 * a - b), 1e-9 * b)
        self.assertEqual(cs.method, "universal-inference-t")
        self.assertEqual(cs.n, 25)


class StudyTests(unittest.TestCase):
    """Seeded coverage, power and comparison with the t sequence."""

    def test_coverage_is_at_least_one_minus_alpha(self) -> None:
        """Both sequences cover at all times at least ``0.95`` (4 MCSE)."""
        study = simulate_universal_t_study(
            2.0, 2.0, 3.0, 50, replications=1500, seed=31, prior_scale=3.0
        )
        self.assertGreaterEqual(
            study.universal_coverage, 0.95 - 4.0 * study.coverage_mcse
        )
        self.assertGreaterEqual(study.t_coverage, 0.95 - 4.0 * study.coverage_mcse)

    def test_power_against_a_shift_and_comparison_with_the_t_martingale(self) -> None:
        """Power rises with the shift; the t martingale is the more powerful here."""
        small = simulate_universal_t_study(
            0.5, 0.0, 1.0, 60, replications=1000, seed=32
        )
        large = simulate_universal_t_study(
            1.0, 0.0, 1.0, 60, replications=1000, seed=33
        )
        self.assertGreater(
            large.universal_rejection_rate, small.universal_rejection_rate
        )
        self.assertGreater(
            small.universal_rejection_rate, 0.05 + 4.0 * small.rejection_mcse
        )
        self.assertGreater(large.universal_rejection_rate, 0.9)
        # observed in these seeded runs, not a theorem: the plug-in estimate has to be
        # learned, so the universal sequence is wider and stops later than the t one
        self.assertLess(small.universal_rejection_rate, small.t_rejection_rate)
        self.assertGreater(large.universal_mean_stop, large.t_mean_stop)
        self.assertGreater(large.universal_mean_width, large.t_mean_width)

    def test_single_run_matches_the_pieces(self) -> None:
        """The study equals its parts replayed from the same stream (exact)."""
        study = simulate_universal_t_study(0.4, 0.0, 1.0, 20, replications=30, seed=5)
        rng = random.Random(5)
        crossed = covered = 0
        widths = []
        t_widths = []
        for _ in range(30):
            xs = [rng.gauss(0.4, 1.0) for _ in range(20)]
            crossed += max(universal_t_log_e_process(xs, 0.0)) >= math.log(20.0)
            cs = universal_t_confidence_sequence(xs, 0.05)
            covered += cs.covers(0.4)
            widths.append(cs.widths[-1])
            t_widths.append(gaussian_t_confidence_sequence(xs, 0.05).widths[-1])
        self.assertEqual(study.universal_rejection_rate, crossed / 30)
        self.assertEqual(study.universal_coverage, covered / 30)
        self.assertAlmostEqual(
            study.universal_mean_width, sum(widths) / 30, delta=1e-12
        )
        self.assertAlmostEqual(study.t_mean_width, sum(t_widths) / 30, delta=1e-12)


if __name__ == "__main__":
    unittest.main()
