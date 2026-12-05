"""Tests for the joint AR(1) baseline estimate and the estimation-aware CUSUM limit.

No fixture of ``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``
covers these quantities, so the oracles carry ``ORACLE-`` names and are
independent routes:

* ``ORACLE-DENSE``: the Gaussian log-likelihood from the dense covariance
  ``v phi^|i-j|``, its Cholesky factor and a dense GLS mean;
* ``ORACLE-GRID``: a likelihood grid in ``phi`` (dense GLS profile) and a
  local three-dimensional grid around the estimate;
* ``ORACLE-FD``: central differences of the log-likelihood;
* ``ORACLE-CHAIN``: the two-sided Brook-Evans chain of
  :func:`uncertis.measurement.cusum_signal_probabilities` for the
  false-alarm probability of independent readings;
* ``ORACLE-SIM``: seeded replication, only a check within its standard
  error, never an expected value.

References:
    [REF-PAGE-1954]. Equations [EQ-MEAS-QC-073], [EQ-MEAS-QC-074],
    [EQ-MEAS-QC-075], [EQ-MEAS-QC-076].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.core.random_streams import derive_seed
from uncertis.measurement import (
    ar1_log_likelihood,
    ar1_observed_information,
    ar1_score,
    ar1_simulate,
    bootstrap_limit_multiplier,
    cusum_limit_curve,
    cusum_peak,
    cusum_signal_probabilities,
    estimated_baseline_chart,
    estimated_baseline_false_alarm_study,
    fit_ar1,
    known_limit_table,
    known_parameter_cusum_limit,
)
from uncertis.numerics.linalg import cholesky, cholesky_solve, log_det_spd

LOG_2PI = math.log(2.0 * math.pi)


def covariance(n: int, v: float, phi: float) -> list[list[float]]:
    """Return the dense AR(1) covariance ``v phi^|i-j|``.

    References:
        [EQ-MEAS-QC-073]. Independent of the library's recursion.

    """
    return [[v * phi ** abs(i - j) for j in range(n)] for i in range(n)]


def dense_loglik(x: list[float], mu: float, v: float, phi: float) -> float:
    """Return the dense Gaussian log-likelihood.

    References:
        [EQ-MEAS-QC-073]. Cholesky route.

    """
    n = len(x)
    chol = cholesky(tuple(map(tuple, covariance(n, v, phi))))
    y = [t - mu for t in x]
    sol = cholesky_solve(chol, tuple(y))
    quad = sum(a * b for a, b in zip(y, sol, strict=True))
    logdet = log_det_spd(tuple(map(tuple, covariance(n, v, phi))))
    return -0.5 * (n * LOG_2PI + logdet + quad)


def dense_profile(x: list[float], phi: float) -> tuple[float, float, float]:
    """Return ``(mu_hat, v_hat, loglik)`` at ``phi`` by dense GLS.

    References:
        [EQ-MEAS-QC-074]. Dense route: ``mu = 1' R^-1 x / 1' R^-1 1``.

    """
    n = len(x)
    corr = tuple(map(tuple, covariance(n, 1.0, phi)))
    chol = cholesky(corr)
    rx = cholesky_solve(chol, tuple(x))
    r1 = cholesky_solve(chol, (1.0,) * n)
    mu = sum(rx) / sum(r1)
    y = [t - mu for t in x]
    ry = cholesky_solve(chol, tuple(y))
    q = sum(a * b for a, b in zip(y, ry, strict=True))
    v = q / n
    logdet = log_det_spd(corr)
    return mu, v, -0.5 * (n * (LOG_2PI + math.log(v)) + logdet + n)


def sample(n: int, mu: float, v: float, phi: float, seed: int) -> list[float]:
    """Return a seeded AR(1) record.

    References:
        [EQ-MEAS-QC-073].

    """
    return ar1_simulate(n, mu, v, phi, random.Random(derive_seed(seed, "sample")))


class TestLikelihoodAndFit(unittest.TestCase):
    """Likelihood, score, estimate and standard errors."""

    def setUp(self) -> None:
        """Create a short record and a longer one."""
        self.short = sample(12, 3.0, 2.0, 0.6, 1)
        self.record = sample(15, 10.0, 4.0, 0.5, 2)
        self.long = sample(60, 10.0, 4.0, 0.5, 3)

    def test_oracle_dense_likelihood(self) -> None:
        """ORACLE-DENSE: the recursion equals the Cholesky likelihood (1e-12)."""
        for mu, v, phi in ((3.0, 2.0, 0.6), (2.5, 1.3, -0.4), (0.0, 5.0, 0.95)):
            ours = ar1_log_likelihood(self.short, mu, v, phi)
            dense = dense_loglik(self.short, mu, v, phi)
            self.assertLess(abs(ours - dense), 1e-12 * abs(dense))

    def test_oracle_fd_score(self) -> None:
        """ORACLE-FD: the analytic score equals central differences (1e-6)."""
        theta = (2.8, 1.7, 0.45)
        score = ar1_score(self.short, *theta)
        for j in range(3):
            h = 1e-6 * max(1.0, abs(theta[j]))
            up = list(theta)
            dn = list(theta)
            up[j] += h
            dn[j] -= h
            fd = (
                ar1_log_likelihood(self.short, *up)
                - ar1_log_likelihood(self.short, *dn)
            ) / (2.0 * h)
            self.assertLess(abs(fd - score[j]), 1e-6 * max(1.0, abs(fd)), msg=f"j={j}")

    def test_oracle_grid_profile_in_phi(self) -> None:
        """ORACLE-GRID: the estimate maximizes the dense profile on a grid."""
        fit = fit_ar1(self.record, errors=False)
        grid = [-0.99 + 0.004 * i for i in range(496)]
        values = [dense_profile(self.record, g)[2] for g in grid]
        best = max(range(len(grid)), key=values.__getitem__)
        self.assertLess(abs(grid[best] - fit.phi), 0.004)
        self.assertGreaterEqual(fit.log_likelihood, max(values) - 1e-12)
        mu, v, ll = dense_profile(self.record, fit.phi)
        self.assertLess(abs(mu - fit.mean), 1e-10 * max(1.0, abs(mu)))
        self.assertLess(abs(v - fit.variance), 1e-10 * v)
        self.assertLess(abs(ll - fit.log_likelihood), 1e-10 * abs(ll))

    def test_oracle_grid_local_three_dimensional(self) -> None:
        """ORACLE-GRID: every point of a 5x5x5 local grid is no better."""
        fit = fit_ar1(self.long, errors=False)
        base = ar1_log_likelihood(self.long, fit.mean, fit.variance, fit.phi)
        self.assertAlmostEqual(base, fit.log_likelihood, delta=1e-10 * abs(base))
        steps = (-2e-3, -1e-3, 0.0, 1e-3, 2e-3)
        for a in steps:
            for b in steps:
                for c in steps:
                    if (a, b, c) == (0.0, 0.0, 0.0):
                        continue
                    value = ar1_log_likelihood(
                        self.long,
                        fit.mean + a * math.sqrt(fit.variance),
                        fit.variance * (1.0 + b),
                        fit.phi + c,
                    )
                    self.assertLess(value, base)

    def test_estimate_is_a_stationary_point(self) -> None:
        """ORACLE-FD: the score of the estimate is zero (1e-8 of its scale)."""
        fit = fit_ar1(self.long, errors=False)
        score = ar1_score(self.long, fit.mean, fit.variance, fit.phi)
        scales = (
            len(self.long) / fit.variance,
            len(self.long) / fit.variance**2,
            len(self.long) / (1.0 - fit.phi**2),
        )
        for s, scale in zip(score, scales, strict=True):
            self.assertLess(abs(s), 1e-8 * scale)

    def test_location_and_scale_equivariance(self) -> None:
        """The estimate of a x + b is (a mu + b, a^2 v, phi) (1e-9)."""
        fit = fit_ar1(self.long, errors=False)
        moved = fit_ar1([-2.5 * t + 7.0 for t in self.long], errors=False)
        self.assertLess(abs(moved.mean - (-2.5 * fit.mean + 7.0)), 1e-9)
        self.assertLess(abs(moved.variance - 6.25 * fit.variance), 1e-9 * fit.variance)
        self.assertLess(abs(moved.phi - fit.phi), 1e-9)

    def test_innovation_variance_and_information_matrix(self) -> None:
        """The innovation variance is v (1 - phi^2); the information is SPD."""
        fit = fit_ar1(self.long)
        self.assertAlmostEqual(
            fit.innovation_variance, fit.variance * (1.0 - fit.phi**2), delta=1e-14
        )
        info = ar1_observed_information(self.long, fit.mean, fit.variance, fit.phi)
        for i in range(3):
            self.assertGreater(info[i][i], 0.0)
            for j in range(3):
                self.assertEqual(info[i][j], info[j][i])
        det = (
            info[0][0] * (info[1][1] * info[2][2] - info[1][2] * info[2][1])
            - info[0][1] * (info[1][0] * info[2][2] - info[1][2] * info[2][0])
            + info[0][2] * (info[1][0] * info[2][1] - info[1][1] * info[2][0])
        )
        self.assertGreater(det, 0.0)
        assert fit.std_errors is not None
        self.assertTrue(all(s > 0.0 for s in fit.std_errors))

    def test_oracle_sim_standard_errors(self) -> None:
        """ORACLE-SIM: mean reported error within 8 percent of the replicate spread.

        600 records of 200 readings at (10, 4, 0.5); the measured ratios of the
        mean standard error to the spread of the estimates are near one for
        all three parameters.
        """
        rng = random.Random(derive_seed(5, "se"))
        draws = []
        ses = []
        for _ in range(600):
            fit = fit_ar1(ar1_simulate(200, 10.0, 4.0, 0.5, rng))
            draws.append((fit.mean, fit.variance, fit.phi))
            assert fit.std_errors is not None
            ses.append(fit.std_errors)
        for j in range(3):
            m = sum(d[j] for d in draws) / len(draws)
            spread = math.sqrt(sum((d[j] - m) ** 2 for d in draws) / (len(draws) - 1))
            reported = sum(s[j] for s in ses) / len(ses)
            self.assertLess(abs(reported / spread - 1.0), 0.08, msg=f"j={j}")

    def test_validation(self) -> None:
        """Short, constant and non-finite records and bad parameters are refused."""
        with self.assertRaises(ValueError):
            fit_ar1([1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            fit_ar1([2.0] * 20)
        with self.assertRaises(ValueError):
            fit_ar1([1.0, 2.0, float("nan"), 3.0, 4.0])
        with self.assertRaises(ValueError):
            ar1_log_likelihood(self.short, 0.0, -1.0, 0.3)
        with self.assertRaises(ValueError):
            ar1_log_likelihood(self.short, 0.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            ar1_simulate(0, 0.0, 1.0, 0.3, random.Random(1))
        with self.assertRaises(ValueError):
            cusum_peak([0.1], -0.1)


class TestPeakAndLimits(unittest.TestCase):
    """The peak identity and the known-parameter limit."""

    def test_peak_identity_matches_the_library_monitor(self) -> None:
        """A chart with limit h signals within the path exactly when peak >= h."""
        from uncertis.measurement import CusumMonitor

        rng = random.Random(derive_seed(6, "peak"))
        for _ in range(200):
            z = [rng.gauss(0.0, 1.0) for _ in range(40)]
            peak = cusum_peak(z, 0.5)
            for h in (0.5 * peak, 0.999 * peak, 1.001 * peak, 2.0 * peak + 0.1):
                if h <= 0.0:
                    continue
                mon = CusumMonitor(0.5, h, two_sided=True)
                signalled = mon.run_length(z) is not None
                self.assertEqual(signalled, peak >= h)
        self.assertEqual(cusum_peak([], 0.5), 0.0)
        self.assertEqual(cusum_peak([0.1, -0.1, 0.2], 0.5), 0.0)
        self.assertAlmostEqual(cusum_peak([2.0, 2.0], 0.5, two_sided=False), 3.0)
        self.assertAlmostEqual(cusum_peak([-2.0, -2.0], 0.5, two_sided=False), 0.0)
        self.assertAlmostEqual(cusum_peak([-2.0, -2.0], 0.5), 3.0)

    def test_oracle_chain_known_limit_for_independent_readings(self) -> None:
        """ORACLE-CHAIN: the simulated limit has false-alarm probability alpha.

        Independent readings, two-sided chart, k = 0.5, T = 60, alpha = 0.1,
        8000 paths: the chain's probability of a signal within T readings at
        the simulated limit is within four binomial errors plus 0.004 of alpha.
        """
        alpha = 0.1
        limit = known_parameter_cusum_limit(0.0, 0.5, 60, alpha, n_paths=8000, seed=2)
        prob = cusum_signal_probabilities(0.5, limit, 60, n_states=14)[-1]
        se = math.sqrt(alpha * (1.0 - alpha) / 8000)
        self.assertLess(abs(prob - alpha), 4.0 * se + 0.004)

    def test_limit_grows_with_autocorrelation_and_horizon(self) -> None:
        """Positive autocorrelation and a longer horizon need a wider limit."""
        table = known_limit_table((-0.5, 0.0, 0.5, 0.8), 0.5, 60, 0.1, n_paths=1500)
        self.assertTrue(all(b > a for a, b in zip(table, table[1:], strict=False)))
        short = known_parameter_cusum_limit(0.3, 0.5, 20, 0.1, n_paths=1500)
        long = known_parameter_cusum_limit(0.3, 0.5, 200, 0.1, n_paths=1500)
        self.assertLess(short, long)

    def test_validation(self) -> None:
        """Bad design inputs are refused."""
        with self.assertRaises(ValueError):
            known_parameter_cusum_limit(1.0, 0.5, 10, 0.1)
        with self.assertRaises(ValueError):
            known_parameter_cusum_limit(0.1, 0.5, 10, 1.5)
        with self.assertRaises(ValueError):
            known_parameter_cusum_limit(0.1, 0.5, 0, 0.1)
        with self.assertRaises(ValueError):
            known_limit_table((0.3, 0.1), 0.5, 10, 0.1)
        with self.assertRaises(ValueError):
            bootstrap_limit_multiplier(0.1, 40, 0.5, 10, 0.1, (0.0, 0.5), (1.0,))
        with self.assertRaises(ValueError):
            cusum_limit_curve(5, 0.5, 10, 0.1, (0.0, 0.5))


class TestEstimationAwareLimit(unittest.TestCase):
    """The bootstrap multiplier and the unconditional false-alarm rate."""

    def test_multiplier_tends_to_one_for_a_long_baseline(self) -> None:
        """The corrected limit approaches the known-parameter limit as n grows.

        Fitted phi = 0.5, k = 0.5, T = 100, alpha = 0.1, 800 worlds: the
        measured multipliers are 2.43, 1.38 and 1.07 at n = 40, 120 and 500.
        """
        grid = (0.0, 0.25, 0.5, 0.75)
        known = known_limit_table(grid, 0.5, 100, 0.1, n_paths=1500, seed=4)
        short = bootstrap_limit_multiplier(
            0.5, 40, 0.5, 100, 0.1, grid, known, n_boot=800, seed=5
        )
        mid = bootstrap_limit_multiplier(
            0.5, 120, 0.5, 100, 0.1, grid, known, n_boot=800, seed=5
        )
        long = bootstrap_limit_multiplier(
            0.5, 500, 0.5, 100, 0.1, grid, known, n_boot=800, seed=5
        )
        self.assertGreater(short, 1.6)
        self.assertGreater(short, mid)
        self.assertGreater(mid, long)
        self.assertLess(abs(long - 1.0), 0.12)

    def test_seeded_reproducibility(self) -> None:
        """The same seed gives the same multiplier; another seed does not."""
        grid = (0.0, 0.5)
        known = (5.0, 12.0)
        a = bootstrap_limit_multiplier(0.3, 30, 0.5, 20, 0.1, grid, known, n_boot=100)
        b = bootstrap_limit_multiplier(0.3, 30, 0.5, 20, 0.1, grid, known, n_boot=100)
        c = bootstrap_limit_multiplier(
            0.3, 30, 0.5, 20, 0.1, grid, known, n_boot=100, seed=1
        )
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_oracle_sim_false_alarm_short_baseline(self) -> None:
        """ORACLE-SIM: 40 baseline readings, truth (10, 4, 0.5), T = 100.

        The known-parameter chart has false-alarm probability near 0.1
        (measured 0.0875, error 0.0063). The plug-in limit (estimates treated
        as the truth) is far too narrow (measured rate 0.4205, mean limit
        11.9); the corrected limit (mean 28.6) moves most of the way back but
        not all of it (measured 0.1365, error 0.0077), the first-order nature
        of the calibration.
        """
        curve = cusum_limit_curve(
            40, 0.5, 100, 0.1, (0.0, 0.25, 0.5, 0.75, 0.95), n_boot=1000, seed=7
        )
        study = estimated_baseline_false_alarm_study(
            10.0, 4.0, 0.5, curve, 2000, seed=8
        )
        known_se = math.hypot(study.mc_se[0], 0.0067)
        self.assertLess(abs(study.known_rate - 0.1), 4.0 * known_se)
        self.assertGreater(study.plug_in_rate, 0.3)
        self.assertLess(study.corrected_rate, 0.5 * study.plug_in_rate)
        self.assertGreater(study.corrected_rate, 0.07)
        self.assertLess(study.corrected_rate, 0.18)
        self.assertGreater(study.mean_corrected_limit, 1.5 * study.mean_plug_in_limit)
        self.assertLess(abs(study.mean_phi_hat - 0.5), 0.1)
        self.assertEqual(study.replications, 2000)

    def test_oracle_sim_false_alarm_longer_baseline(self) -> None:
        """ORACLE-SIM: 200 baseline readings; the corrected rate is near 0.1.

        Measured: known 0.12, plug-in 0.1967, corrected 0.0927 (binomial
        error 0.0075). The corrected rate is within four errors (binomial and
        the multiplier's own Monte Carlo noise, taken as 0.0122 for 600
        worlds) of alpha.
        """
        curve = cusum_limit_curve(
            200, 0.5, 100, 0.1, (0.0, 0.3, 0.5, 0.7, 0.9), n_boot=600, seed=9
        )
        study = estimated_baseline_false_alarm_study(
            10.0, 4.0, 0.5, curve, 1500, seed=10
        )
        noise = math.hypot(study.mc_se[2], 0.0123)
        self.assertLess(abs(study.corrected_rate - 0.1), 4.0 * noise)
        self.assertGreater(study.plug_in_rate, study.corrected_rate)
        self.assertGreater(study.plug_in_rate, 0.12)

    def test_chart_integration(self) -> None:
        """The chart object fits, designs, and builds a library monitor."""
        record = sample(80, 10.0, 4.0, 0.4, 11)
        chart = estimated_baseline_chart(
            record, 0.5, 50, 0.1, n_boot=300, known_paths=500, seed=3
        )
        self.assertGreater(chart.multiplier, 1.0)
        self.assertAlmostEqual(
            chart.corrected_limit, chart.multiplier * chart.plug_in_limit, delta=1e-12
        )
        fit = fit_ar1(record)
        self.assertEqual(chart.fit, fit)
        monitor = chart.monitor()
        self.assertEqual(monitor.target, fit.mean)
        self.assertAlmostEqual(monitor.scale, math.sqrt(fit.variance), delta=1e-14)
        self.assertEqual(monitor.h, chart.corrected_limit)
        self.assertEqual(chart.monitor(corrected=False).h, chart.plug_in_limit)
        shifted = ar1_simulate(60, 10.0 + 4.0, 4.0, 0.4, random.Random(1))
        self.assertIsNotNone(monitor.run_length(shifted))


if __name__ == "__main__":
    unittest.main()
