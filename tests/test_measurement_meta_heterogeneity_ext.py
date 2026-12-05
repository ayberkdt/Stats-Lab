"""Hunter-Schmidt, empirical-Bayes and profile-likelihood heterogeneity.

The roadmap catalogue has no fixture for this package and the source paper
prints no value for these estimators, so every oracle is an independent route
named without the ``FX-`` prefix: closed forms for equal sampling variances,
the dense-matrix form of the projection ``P`` of the R source, the stated
estimating equation of the empirical-Bayes estimator solved by bisection, the
exact bias and variance of the Hunter-Schmidt estimators by a trace identity
checked by seeded simulation within the Monte Carlo standard error, a dense
grid of the profile likelihood, and seeded coverage simulation of the
profile-likelihood interval. The data are the 13 BCG trials of the metafor
paper.
"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.measurement import (
    log_risk_ratio_effects,
    random_effects_log_likelihood,
    tau2_boundary_lr,
    tau2_estimate,
    tau2_hs_eb,
    tau2_profile_likelihood_interval,
)
from uncertis.stats.distributions import Normal

TPOS = [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27]
TNEG = [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886]
CPOS = [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29]
CNEG = [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825]


def bcg() -> tuple[list[float], list[float]]:
    """Return the log relative risks and variances of the 13 BCG trials.

    Returns:
        ``(yi, vi)`` as computed from the 2x2 tables.

    References:
        [REF-VIECHTBAUER-2010]. No mathematical equation is evaluated.

    """
    y, v = log_risk_ratio_effects(TPOS, TNEG, CPOS, CNEG)
    return list(y), list(v)


def dense_p(v: list[float], tau2: float) -> list[list[float]]:
    """Return ``P = W - W 1 1' W / (1' W 1)`` as a dense matrix.

    Args:
        v: Sampling variances.
        tau2: Between-study variance.

    Returns:
        The ``k x k`` matrix as nested lists, by explicit loops.

    References:
        [EQ-MEAS-INT-040]. No mathematical equation is evaluated beyond the
        definition of ``P``.

    """
    w = [1.0 / (s + tau2) for s in v]
    total = math.fsum(w)
    k = len(v)
    return [
        [(w[i] if i == j else 0.0) - w[i] * w[j] / total for j in range(k)]
        for i in range(k)
    ]


def quad(m: list[list[float]], y: list[float]) -> float:
    """Return ``y' M y`` by explicit loops.

    Args:
        m: Square matrix.
        y: Vector.

    Returns:
        The quadratic form.

    References:
        [EQ-MEAS-INT-040]. No mathematical equation is evaluated.

    """
    return math.fsum(
        y[i] * m[i][j] * y[j] for i in range(len(y)) for j in range(len(y))
    )


def q_of(y: list[float], v: list[float], t: float) -> float:
    """Return ``Q(t)`` as ``y' P y`` with the dense projection.

    Args:
        y: Effects.
        v: Variances.
        t: Between-study variance.

    Returns:
        The generalized Q statistic by a route without residuals.

    References:
        [EQ-MEAS-INT-030]. No mathematical equation is evaluated.

    """
    return quad(dense_p(v, t), y)


def simulate(
    rng: random.Random, v: list[float], tau2: float, mu: float = 0.0
) -> list[float]:
    """Draw one set of effects from the random-effects model.

    Args:
        rng: Seeded generator.
        v: Sampling variances.
        tau2: Between-study variance.
        mu: Common mean.

    Returns:
        The effects ``mu + N(0, v_i + tau2)``.

    References:
        [EQ-MEAS-INT-030]. No mathematical equation is evaluated.

    """
    return [rng.gauss(mu, math.sqrt(s + tau2)) for s in v]


class HunterSchmidtTests(unittest.TestCase):
    """Closed forms, dense matrices and exact moments of HS and HSk."""

    def test_equal_variances_closed_form(self) -> None:
        """Equal variances: HS ``= (k-1)s^2/k - v``, HSk ``= s^2 - v``."""
        y = [0.31, -0.22, 0.58, 0.07, -0.41, 0.66, 0.12]
        v = [0.04] * len(y)
        k = len(y)
        ybar = math.fsum(y) / k
        s2 = math.fsum((a - ybar) ** 2 for a in y) / (k - 1)
        hs = tau2_hs_eb(y, v, method="HS")
        hsk = tau2_hs_eb(y, v, method="HSk")
        self.assertAlmostEqual(
            hs.tau2_unconstrained, (k - 1) * s2 / k - 0.04, delta=1e-13
        )
        self.assertAlmostEqual(hsk.tau2_unconstrained, s2 - 0.04, delta=1e-13)
        self.assertGreater(s2 - 0.04, 0.0)

    def test_dense_matrix_form_and_trace_standard_error(self) -> None:
        """BCG: ``(y'Py - k)/S1`` with the dense ``P`` and the trace form."""
        y, v = bcg()
        k = len(y)
        p0 = dense_p(v, 0.0)
        s1 = math.fsum(1.0 / s for s in v)
        rss = quad(p0, y)
        hs = (rss - k) / s1
        hsk = (k / (k - 1) * rss - k) / s1
        a = tau2_hs_eb(y, v, method="HS")
        b = tau2_hs_eb(y, v, method="HSk")
        self.assertAlmostEqual(a.tau2_unconstrained, hs, delta=1e-12 * abs(hs))
        self.assertAlmostEqual(b.tau2_unconstrained, hsk, delta=1e-12 * abs(hsk))
        tr_p = sum(p0[i][i] for i in range(k))
        tr_pp = math.fsum(p0[i][j] * p0[j][i] for i in range(k) for j in range(k))
        for est, factor in ((a, 1.0), (b, k / (k - 1))):
            t = est.tau2
            se = (
                factor
                * math.sqrt(2.0 * (k - 1) + 4.0 * t * tr_p + 2.0 * t * t * tr_pp)
                / s1
            )
            self.assertAlmostEqual(est.tau2_se, se, delta=1e-12 * se)
        self.assertGreater(a.tau2, 0.0)
        self.assertLess(a.tau2, b.tau2)

    def test_truncation_and_pooled_mean(self) -> None:
        """Agreeing studies: raw value below zero, truncated, mean checked."""
        y = [0.10, 0.11, 0.09, 0.10]
        v = [0.5, 0.4, 0.6, 0.5]
        est = tau2_hs_eb(y, v, method="HS")
        self.assertLess(est.tau2_unconstrained, 0.0)
        self.assertEqual(est.tau2, 0.0)
        w = [1.0 / s for s in v]
        mu = math.fsum(a * b for a, b in zip(w, y, strict=True)) / math.fsum(w)
        self.assertAlmostEqual(est.mean, mu, delta=1e-14)
        self.assertAlmostEqual(est.mean_se, 1.0 / math.sqrt(math.fsum(w)), delta=1e-14)
        self.assertTrue(est.notes)

    def test_exact_bias_and_variance_by_simulation(self) -> None:
        """Trace identities: ``E HS``, ``E HSk`` and ``SD HS`` at the truth.

        With ``Sigma = V + t I``: ``E y'Py = (k-1) + t tr P`` and
        ``Var y'Py = 2 (k-1) + 4 t tr P + 2 t^2 tr P^2`` (derived here), so
        ``E HS = (t tr P - 1) / S1`` and ``E HSk = k t tr P / ((k-1) S1)``.
        Checked by seeded simulation within 3.5 standard errors.
        """
        _y, v = bcg()
        k = len(v)
        t = 0.3
        p0 = dense_p(v, 0.0)
        s1 = math.fsum(1.0 / s for s in v)
        tr_p = sum(p0[i][i] for i in range(k))
        tr_pp = math.fsum(p0[i][j] * p0[j][i] for i in range(k) for j in range(k))
        rng = random.Random(20261203)
        n = 4000
        hs_vals = []
        hsk_vals = []
        for _ in range(n):
            y = simulate(rng, v, t, mu=-0.7)
            hs_vals.append(tau2_hs_eb(y, v, method="HS").tau2_unconstrained)
            hsk_vals.append(tau2_hs_eb(y, v, method="HSk").tau2_unconstrained)
        for vals, mean_exact in (
            (hs_vals, (t * tr_p - 1.0) / s1),
            (hsk_vals, k * t * tr_p / ((k - 1) * s1)),
        ):
            m = math.fsum(vals) / n
            sd = math.sqrt(math.fsum((a - m) ** 2 for a in vals) / (n - 1))
            self.assertLessEqual(abs(m - mean_exact), 3.5 * sd / math.sqrt(n))
        sd_hs = math.sqrt(
            math.fsum((a - math.fsum(hs_vals) / n) ** 2 for a in hs_vals) / (n - 1)
        )
        sd_exact = math.sqrt(2.0 * (k - 1) + 4.0 * t * tr_p + 2.0 * t * t * tr_pp) / s1
        # the standard error of a sample SD is about SD / sqrt(2 (n - 1))
        self.assertLessEqual(abs(sd_hs - sd_exact), 4.0 * sd_exact / math.sqrt(2 * n))

    def test_invalid_inputs(self) -> None:
        """Unknown method, bad threshold and bad data are refused."""
        y, v = bcg()
        with self.assertRaises(ValueError):
            tau2_hs_eb(y, v, method="XX")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            tau2_hs_eb(y, v, method="EB", threshold=0.0)
        with self.assertRaises(ValueError):
            tau2_hs_eb(y, v[:-1])
        with self.assertRaises(ValueError):
            tau2_hs_eb(y[:1], v[:1])


class EmpiricalBayesTests(unittest.TestCase):
    """The estimating equation, closed form and boundary of EB."""

    def test_equal_variances_closed_form(self) -> None:
        """Equal variances: ``Q(t) = (k-1) s^2 / (v + t) = k - 1``."""
        y = [0.31, -0.22, 0.58, 0.07, -0.41, 0.66, 0.12]
        k = len(y)
        ybar = math.fsum(y) / k
        s2 = math.fsum((a - ybar) ** 2 for a in y) / (k - 1)
        est = tau2_hs_eb(y, [0.04] * k, method="EB")
        self.assertAlmostEqual(est.tau2, s2 - 0.04, delta=1e-11)

    def test_bcg_solves_the_estimating_equation_by_bisection(self) -> None:
        """BCG: ``k Q(t) / (k - 1) = k`` solved by own bisection on dense ``P``."""
        y, v = bcg()
        k = len(y)
        est = tau2_hs_eb(y, v, method="EB")

        def gap(t: float) -> float:
            """Return ``k Q(t) / (k - 1) - k``.

            Args:
                t: Between-study variance.

            Returns:
                The estimating function of the source.

            References:
                [EQ-MEAS-INT-040]. No mathematical equation is evaluated.

            """
            return k * q_of(y, v, t) / (k - 1) - k

        lo, hi = 0.0, 10.0
        self.assertGreater(gap(lo), 0.0)
        self.assertLess(gap(hi), 0.0)
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if gap(mid) > 0.0:
                lo = mid
            else:
                hi = mid
        self.assertAlmostEqual(est.tau2, 0.5 * (lo + hi), delta=1e-10)
        self.assertAlmostEqual(gap(est.tau2), 0.0, delta=1e-8)
        # the same root as the Paule-Mandel estimator (same equation)
        self.assertAlmostEqual(
            est.tau2, tau2_estimate(y, v, method="PM").tau2, delta=1e-10
        )

    def test_standard_error_formula(self) -> None:
        """BCG: ``sqrt(2 k^2 / (k-1)) / sum w`` and the pooled mean at ``tau^2``."""
        y, v = bcg()
        k = len(y)
        est = tau2_hs_eb(y, v, method="EB")
        w = [1.0 / (s + est.tau2) for s in v]
        total = math.fsum(w)
        self.assertAlmostEqual(
            est.tau2_se, math.sqrt(2.0 * k * k / (k - 1)) / total, delta=1e-13
        )
        mu = math.fsum(a * b for a, b in zip(w, y, strict=True)) / total
        self.assertAlmostEqual(est.mean, mu, delta=1e-13)
        # the commented-out long form of the source (lines 1941-1943), with
        # elementwise sums over the dense P and P V, equals the short form
        p = dense_p(v, est.tau2)
        pv = [[p[i][j] * v[j] for j in range(k)] for i in range(k)]
        sum_pv_pvt = math.fsum(pv[i][j] * pv[j][i] for i in range(k) for j in range(k))
        sum_pv_p = math.fsum(pv[i][j] * p[i][j] for i in range(k) for j in range(k))
        sum_pp = math.fsum(p[i][j] * p[i][j] for i in range(k) for j in range(k))
        t = est.tau2
        full = (
            (k / (k - 1))
            * math.sqrt(2.0 * sum_pv_pvt + 4.0 * t * sum_pv_p + 2.0 * t * t * sum_pp)
            / total
        )
        self.assertAlmostEqual(est.tau2_se, full, delta=1e-12)

    def test_boundary_and_source_threshold(self) -> None:
        """Boundary: ``Q(0) < k - 1`` gives zero; threshold 1e-5 stays near."""
        est0 = tau2_hs_eb([0.10, 0.11, 0.09, 0.10], [0.5, 0.4, 0.6, 0.5], method="EB")
        self.assertEqual(est0.tau2, 0.0)
        y, v = bcg()
        exact = tau2_hs_eb(y, v, method="EB").tau2
        loose = tau2_hs_eb(y, v, method="EB", threshold=1e-5)
        self.assertLessEqual(abs(loose.tau2 - exact), 1e-4)
        self.assertLess(loose.iterations, tau2_hs_eb(y, v, method="EB").iterations + 1)

    def test_non_convergence_is_refused(self) -> None:
        """One step with a tight threshold does not converge."""
        y, v = bcg()
        with self.assertRaises(ValueError):
            tau2_hs_eb(y, v, method="EB", threshold=1e-14, max_iterations=1)

    def test_unbiased_equation_by_simulation(self) -> None:
        """``E Q(t) = k - 1`` at the truth, so the EB equation is unbiased."""
        _y, v = bcg()
        k = len(v)
        t = 0.3
        rng = random.Random(20261204)
        n = 3000
        vals = [q_of(simulate(rng, v, t), v, t) for _ in range(n)]
        m = math.fsum(vals) / n
        sd = math.sqrt(math.fsum((a - m) ** 2 for a in vals) / (n - 1))
        self.assertLessEqual(abs(m - (k - 1)), 3.5 * sd / math.sqrt(n))


class ProfileLikelihoodTests(unittest.TestCase):
    """The profile-likelihood interval of ``tau^2``."""

    def test_limits_hit_the_cut_and_grid_agrees(self) -> None:
        """BCG, ML and REML: ``2 (l(hat) - l) = chi^2``; dense grid hull."""
        y, v = bcg()
        z = Normal(0.0, 1.0).quantile(0.975)
        cut = z * z  # chi-square(1) quantile as the squared normal quantile
        for restricted in (False, True):
            iv = tau2_profile_likelihood_interval(y, v, restricted=restricted)
            self.assertAlmostEqual(iv.critical_value, cut, delta=1e-9)
            lhat = random_effects_log_likelihood(
                y, v, iv.tau2_hat, restricted=restricted
            )
            for limit in (iv.lower, iv.upper):
                drop = 2.0 * (
                    lhat
                    - random_effects_log_likelihood(y, v, limit, restricted=restricted)
                )
                self.assertAlmostEqual(drop, cut, delta=1e-8)
            self.assertEqual(len(iv.pieces), 1)
            self.assertFalse(iv.lower_at_boundary)
            top = 2.0 * iv.upper
            step = top / 20000
            inside = []
            best = -math.inf
            for i in range(20001):
                t = i * step
                value = random_effects_log_likelihood(y, v, t, restricted=restricted)
                best = max(best, value)
                inside.append((t, value))
            self.assertLessEqual(best, lhat + 1e-12)
            kept = [t for t, value in inside if 2.0 * (lhat - value) <= cut]
            self.assertLessEqual(abs(min(kept) - iv.lower), step * (1.0 + 1e-9))
            self.assertLessEqual(abs(max(kept) - iv.upper), step * (1.0 + 1e-9))
            self.assertLessEqual(kept[-1] - kept[0], iv.upper - iv.lower + 2 * step)
            self.assertTrue(iv.lower < iv.tau2_hat < iv.upper)

    def test_equal_variances_closed_form_profile(self) -> None:
        """Equal variances: own bisection on the closed-form profile in ``u = v + t``.

        ML: ``l(u) = -(k log u + (k-1) s^2 / u) / 2``; REML:
        ``l(u) = -((k-1) log u + (k-1) s^2 / u) / 2`` (derived here, constants
        dropped); the interval in ``t`` is ``u - v`` with ``u >= v`` clipped.
        """
        y = [0.31, -0.22, 0.58, 0.07, -0.41, 0.66, 0.12]
        k = len(y)
        v0 = 0.04
        ybar = math.fsum(y) / k
        ss = math.fsum((a - ybar) ** 2 for a in y)
        z = Normal(0.0, 1.0).quantile(0.975)
        cut = z * z
        for restricted in (False, True):
            if restricted:
                a, u_hat = k - 1, ss / (k - 1)
            else:
                a, u_hat = k, ss / k

            def prof(u: float, a: int = a) -> float:
                """Return the closed-form profile at ``u = v + t``.

                Args:
                    u: Marginal variance.
                    a: Coefficient of the log term.

                Returns:
                    The log-likelihood up to a constant.

                References:
                    [EQ-MEAS-INT-041]. No mathematical equation is evaluated.

                """
                return -0.5 * (a * math.log(u) + ss / u)

            def cross(inner: float, outer: float, u_hat: float = u_hat) -> float:
                """Bisect ``2 (l(u_hat) - l(u)) = cut`` between two ends.

                Args:
                    inner: End of the bracket inside the set.
                    outer: End of the bracket outside the set.
                    u_hat: The maximizer.

                Returns:
                    The crossing point.

                References:
                    [EQ-MEAS-INT-041]. No mathematical equation is evaluated.

                """
                for _ in range(300):
                    mid = 0.5 * (inner + outer)
                    if 2.0 * (prof(u_hat) - prof(mid)) <= cut:
                        inner = mid
                    else:
                        outer = mid
                return 0.5 * (inner + outer)

            u_lo = cross(u_hat, 1e-6)
            u_up = cross(u_hat, 1e3)
            iv = tau2_profile_likelihood_interval(y, [v0] * k, restricted=restricted)
            self.assertAlmostEqual(iv.tau2_hat, max(0.0, u_hat - v0), delta=1e-9)
            self.assertAlmostEqual(iv.lower, max(0.0, u_lo - v0), delta=1e-8)
            self.assertAlmostEqual(iv.upper, u_up - v0, delta=1e-8)

    def test_boundary_rule_on_random_data(self) -> None:
        """Lower limit is 0 exactly when the boundary ratio is at most the cut."""
        rng = random.Random(7)
        z = Normal(0.0, 1.0).quantile(0.975)
        cut = z * z
        seen = set()
        for _ in range(60):
            k = rng.randint(3, 9)
            v = [rng.uniform(0.05, 0.5) for _ in range(k)]
            y = simulate(rng, v, rng.choice([0.0, 0.05, 0.3]))
            for restricted in (False, True):
                iv = tau2_profile_likelihood_interval(y, v, restricted=restricted)
                lr, _t = tau2_boundary_lr(y, v, restricted=restricted)
                self.assertEqual(iv.lower == 0.0, lr <= cut)
                self.assertEqual(iv.lower_at_boundary, iv.lower == 0.0)
                self.assertLessEqual(iv.lower, iv.tau2_hat)
                self.assertLessEqual(iv.tau2_hat, iv.upper)
                seen.add(iv.lower == 0.0)
        self.assertEqual(seen, {False, True})

    def test_estimate_at_zero_has_boundary_lower_limit(self) -> None:
        """Agreeing studies: ``tau^2_hat = 0``, lower limit 0, upper positive."""
        iv = tau2_profile_likelihood_interval(
            [0.10, 0.11, 0.09, 0.10], [0.5, 0.4, 0.6, 0.5]
        )
        self.assertEqual(iv.tau2_hat, 0.0)
        self.assertEqual(iv.lower, 0.0)
        self.assertGreater(iv.upper, 0.0)
        self.assertTrue(iv.notes)

    def test_level_monotone_and_validation(self) -> None:
        """A higher level gives a wider interval; bad levels are refused."""
        y, v = bcg()
        a = tau2_profile_likelihood_interval(y, v, level=0.90)
        b = tau2_profile_likelihood_interval(y, v, level=0.99)
        self.assertLess(b.lower, a.lower)
        self.assertGreater(b.upper, a.upper)
        for bad in (0.0, 1.0, 1.5):
            with self.assertRaises(ValueError):
                tau2_profile_likelihood_interval(y, v, level=bad)

    def _coverage(
        self, tau2: float, restricted: bool, n: int, seed: int
    ) -> tuple[float, float]:
        """Return the coverage share and its Monte Carlo standard error.

        Args:
            tau2: True between-study variance.
            restricted: REML if true, else ML.
            n: Number of replications.
            seed: Seed of the generator.

        Returns:
            ``(share, mcse)`` of the intervals that contain ``tau2``.

        References:
            [EQ-MEAS-INT-041]. No mathematical equation is evaluated.

        """
        _y, v = bcg()
        rng = random.Random(seed)
        hit = 0
        for _ in range(n):
            iv = tau2_profile_likelihood_interval(
                simulate(rng, v, tau2), v, restricted=restricted
            )
            hit += iv.lower <= tau2 <= iv.upper
        share = hit / n
        return share, math.sqrt(share * (1.0 - share) / n)

    def test_coverage_simulation_interior(self) -> None:
        """True ``tau^2 = 0.3`` on the BCG variances: share within 4 MCSE of 0.95."""
        for restricted, seed in ((True, 20261203), (False, 20261204)):
            share, mcse = self._coverage(0.3, restricted, 700, seed)
            self.assertLessEqual(abs(share - 0.95), 4.0 * max(mcse, 0.005))

    def test_coverage_simulation_at_the_boundary(self) -> None:
        """True ``tau^2 = 0``: the cut is conservative, share >= 0.95 - 3.5 MCSE."""
        for restricted, seed in ((True, 20261205), (False, 20261206)):
            share, mcse = self._coverage(0.0, restricted, 400, seed)
            self.assertGreaterEqual(share, 0.95 - 3.5 * max(mcse, 0.005))


if __name__ == "__main__":
    unittest.main()
