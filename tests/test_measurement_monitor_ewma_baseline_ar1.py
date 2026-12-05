"""Tests for the EWMA limit with an estimated AR(1) baseline.

No fixture of ``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``
covers this chart, so the oracles carry ``ORACLE-`` names and are independent
routes:

* ``ORACLE-SUM``: the variance of the EWMA statistic as the double sum
  ``lambda^2 sum a^(i+j) phi^|i-j|`` written in this file;
* ``ORACLE-LYAP``: the same variance from the covariance recursion of the
  state ``(y_t, z_t)`` (a two by two Lyapunov step), written in this file;
* ``ORACLE-CHAIN``: a Brook-Evans chain for independent readings iterated over
  a horizon (exact probability of a signal within ``T`` readings up to the
  cell discretization), written in this file;
* ``ORACLE-ARL``: ``measurement.ewma_arl`` (independent readings) and
  ``measurement.ewma_arl_ar1`` (AR(1) readings, Nystroem grid) for the mean run
  length, and ``measurement.EwmaMonitor`` for the signalling rule;
* ``ORACLE-MC``: seeded simulation, a check within its standard error, never
  an expected value.

References:
    [REF-ROBERTS-1959], [REF-PAGE-1954]. Equations [EQ-MEAS-QC-090],
    [EQ-MEAS-QC-091], [EQ-MEAS-QC-092], [EQ-MEAS-QC-093].

"""

from __future__ import annotations

import math
import random
import unittest
from statistics import NormalDist

from uncertis.foundations.random_streams import derive_seed
from uncertis.measurement import (
    EstimatedEwmaChart,
    EstimatedEwmaStudy,
    EwmaLimitCurve,
    EwmaMonitor,
    EwmaRunLengthStudy,
    ar1_simulate,
    estimated_ewma_chart,
    estimated_ewma_false_alarm_study,
    ewma_ar1_variance,
    ewma_arl,
    ewma_arl_ar1,
    ewma_bootstrap_limit_multiplier,
    ewma_direct_limit,
    ewma_false_alarm_probability,
    ewma_limit_curve,
    ewma_peak,
    ewma_run_length_study,
    ewma_width_for_arl,
    fit_ar1,
    known_ewma_limit_table,
    known_parameter_ewma_limit,
)

NORMAL = NormalDist()
LAM = 0.2
SQRT_ASYMPTOTIC = math.sqrt(LAM / (2.0 - LAM))


def variance_double_sum(lam: float, phi: float, t: int) -> float:
    """Return ``Var(y_t)`` as the double sum over the weights (ORACLE-SUM)."""
    a = 1.0 - lam
    return (
        lam
        * lam
        * math.fsum(
            a ** (i + j) * phi ** abs(i - j) for i in range(t) for j in range(t)
        )
    )


def variance_state_recursion(lam: float, phi: float, t: int) -> float:
    """Return ``Var(y_t)`` from the state covariance recursion (ORACLE-LYAP).

    The state ``(y_t, z_t)`` obeys ``y_t = a y_{t-1} + lam phi z_{t-1} +
    lam s e_t`` and ``z_t = phi z_{t-1} + s e_t`` with ``s^2 = 1 - phi^2``,
    ``y_0 = 0`` and ``z_0`` standard normal.
    """
    a = 1.0 - lam
    f = ((a, lam * phi), (0.0, phi))
    g = (lam, 1.0)
    s2 = 1.0 - phi * phi
    p = [[0.0, 0.0], [0.0, 1.0]]
    for _ in range(t):
        fp = [
            [f[i][0] * p[0][j] + f[i][1] * p[1][j] for j in range(2)] for i in range(2)
        ]
        p = [
            [
                fp[i][0] * f[j][0] + fp[i][1] * f[j][1] + s2 * g[i] * g[j]
                for j in range(2)
            ]
            for i in range(2)
        ]
    return p[0][0]


def chain_signal_probability(
    lam: float, limit: float, horizon: int, cells: int
) -> float:
    """Return P(signal within ``horizon``) of independent readings (ORACLE-CHAIN)."""
    width = 2.0 * limit / cells
    centres = [-limit + (j + 0.5) * width for j in range(cells)]
    rows = []
    for c in centres:
        base = (1.0 - lam) * c
        cdf = [
            NORMAL.cdf(((-limit + j * width) - base) / lam) for j in range(cells + 1)
        ]
        rows.append([cdf[j + 1] - cdf[j] for j in range(cells)])
    alive = [1.0] * cells
    for _ in range(horizon):
        alive = [math.fsum(r[j] * alive[j] for j in range(cells)) for r in rows]
    return 1.0 - alive[cells // 2]


def averaged_rate(
    phi: float, m: int, lam: float, horizon: int, limit: float, worlds: int, seed: int
) -> tuple[float, float]:
    """Return the probability of a signal averaged over Phase I records.

    Uses the public fit and simulator only; the limit is constant.
    """
    rng = random.Random(seed)
    hits = 0
    done = 0
    while done < worlds:
        phase_one = ar1_simulate(m, 0.0, 1.0, phi, rng)
        phase_two = ar1_simulate(horizon, 0.0, 1.0, phi, rng)
        try:
            fit = fit_ar1(phase_one, errors=False)
        except ValueError:
            continue
        done += 1
        sd = math.sqrt(fit.variance)
        y = 0.0
        for w in phase_two:
            y = lam * ((w - fit.mean) / sd) + (1.0 - lam) * y
            if abs(y) >= limit:
                hits += 1
                break
    rate = hits / worlds
    return rate, math.sqrt(rate * (1.0 - rate) / worlds)


class EwmaAr1VarianceTests(unittest.TestCase):
    """Closed form of the variance of the EWMA statistic of an AR(1) process."""

    def test_recursion_equals_double_sum(self) -> None:
        """ORACLE-SUM: the recursion equals the double sum at 1e-12."""
        for lam in (0.05, 0.2, 0.5, 1.0):
            for phi in (-0.7, 0.0, 0.4, 0.9):
                for t in (1, 2, 5, 30):
                    got = ewma_ar1_variance(lam, phi, t)
                    want = variance_double_sum(lam, phi, t)
                    self.assertAlmostEqual(got / want, 1.0, delta=1e-12)

    def test_recursion_equals_state_covariance(self) -> None:
        """ORACLE-LYAP: the recursion equals the state covariance at 1e-12."""
        for lam in (0.1, 0.3, 0.8):
            for phi in (-0.5, 0.25, 0.8):
                for t in (1, 3, 12, 60):
                    got = ewma_ar1_variance(lam, phi, t)
                    want = variance_state_recursion(lam, phi, t)
                    self.assertAlmostEqual(got / want, 1.0, delta=1e-12)

    def test_asymptote_and_special_cases(self) -> None:
        """The limit formula equals the recursion at large t and its special cases."""
        for lam, phi in ((0.2, 0.5), (0.05, -0.6), (0.4, 0.9)):
            a = 1.0 - lam
            closed = ewma_ar1_variance(lam, phi)
            self.assertAlmostEqual(
                closed, lam / (2.0 - lam) * (1.0 + a * phi) / (1.0 - a * phi), places=15
            )
            long_run = ewma_ar1_variance(lam, phi, 3000)
            self.assertAlmostEqual(long_run / closed, 1.0, delta=1e-12)
        # phi = 0 gives the asymptotic variance used by EwmaMonitor
        self.assertAlmostEqual(
            ewma_ar1_variance(LAM, 0.0), LAM / (2.0 - LAM), places=15
        )
        # lambda = 1 is the reading itself, whatever phi
        self.assertAlmostEqual(ewma_ar1_variance(1.0, 0.7), 1.0, places=15)
        self.assertAlmostEqual(ewma_ar1_variance(1.0, 0.7, 4), 1.0, places=15)
        # first reading: Var(y_1) = lambda^2
        self.assertAlmostEqual(ewma_ar1_variance(0.3, 0.9, 1), 0.09, places=15)

    def test_positive_correlation_raises_the_variance(self) -> None:
        """The variance increases with phi (checked on a grid)."""
        values = [ewma_ar1_variance(LAM, p) for p in (-0.5, 0.0, 0.5, 0.9)]
        for lo, hi in zip(values, values[1:], strict=False):
            self.assertLess(lo, hi)

    def test_variance_against_simulation(self) -> None:
        """ORACLE-MC: simulated Var(y_5) and Var(y_80) within four standard errors."""
        rng = random.Random(20261203)
        phi, paths = 0.6, 6000
        s = math.sqrt(1.0 - phi * phi)
        y5: list[float] = []
        y80: list[float] = []
        for _ in range(paths):
            z = rng.gauss(0.0, 1.0)
            y = LAM * z
            for t in range(2, 81):
                z = phi * z + s * rng.gauss(0.0, 1.0)
                y = LAM * z + (1.0 - LAM) * y
                if t == 5:
                    y5.append(y)
            y80.append(y)
        for sample, t in ((y5, 5), (y80, None)):
            mean = math.fsum(sample) / paths
            var = math.fsum((v - mean) ** 2 for v in sample) / (paths - 1)
            want = ewma_ar1_variance(LAM, phi, t)
            se = want * math.sqrt(2.0 / (paths - 1))
            self.assertLess(abs(var - want), 4.0 * se)

    def test_validation(self) -> None:
        """Out-of-range inputs raise ValueError."""
        for args in ((0.0, 0.5), (1.5, 0.5), (0.2, 1.0), (0.2, -1.0)):
            with self.assertRaises(ValueError):
                ewma_ar1_variance(*args)
        with self.assertRaises(ValueError):
            ewma_ar1_variance(0.2, 0.5, 0)
        with self.assertRaises(ValueError):
            ewma_ar1_variance(0.2, 0.5, True)


class EwmaPeakTests(unittest.TestCase):
    """The peak and the signalling rule of the monitor."""

    def test_hand_path(self) -> None:
        """A path with y = 0.5, -1.25, -0.625 has peak 1.25."""
        self.assertEqual(ewma_peak((1.0, -3.0, 0.0), 0.5), 1.25)
        self.assertEqual(ewma_peak((), 0.5), 0.0)

    def test_peak_matches_monitor_rule(self) -> None:
        """ORACLE-ARL: the monitor signals within the path exactly when peak >= h."""
        rng = random.Random(5)
        for _ in range(200):
            path = ar1_simulate(40, 2.0, 4.0, 0.5, rng)
            z = [(v - 2.0) / 2.0 for v in path]
            peak = ewma_peak(z, LAM)
            for limit in (0.5 * peak, peak, peak * (1.0 + 1e-9), 2.0 * peak):
                width = limit / SQRT_ASYMPTOTIC
                monitor = EwmaMonitor(LAM, width, target=2.0, scale=2.0)
                # the monitor's own limit is width * sqrt(lambda/(2-lambda)),
                # so the comparison is made on the statistic it holds
                signalled = monitor.run_length(path) is not None
                self.assertEqual(signalled, peak >= monitor.limit)

    def test_peak_equals_largest_monitor_statistic(self) -> None:
        """The peak is the largest |value| the monitor holds along the path."""
        rng = random.Random(6)
        path = ar1_simulate(60, 0.0, 1.0, 0.4, rng)
        monitor = EwmaMonitor(LAM, 1e9)
        largest = 0.0
        for v in path:
            monitor.update(v)
            largest = max(largest, abs(monitor.value))
        self.assertEqual(ewma_peak(path, LAM), largest)

    def test_validation(self) -> None:
        """A weight outside (0, 1] raises ValueError."""
        for lam in (0.0, 1.2, -0.1, math.nan):
            with self.assertRaises(ValueError):
                ewma_peak((1.0,), lam)

    def test_non_finite_reading_is_refused(self) -> None:
        """A NaN or infinite reading raises, as EwmaMonitor.update does."""
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                ewma_peak((1.0, bad, 5.0), 0.5)
            with self.assertRaises(ValueError):
                EwmaMonitor(0.5, 3.0).update(bad)


class KnownParameterTests(unittest.TestCase):
    """Known-parameter limit, probability and run length."""

    def test_limit_is_a_quantile_of_the_peak(self) -> None:
        """The limit leaves a fraction alpha of the simulated peaks at or above it."""
        rng_seed = derive_seed(3, "ewma-known-limit")
        h = known_parameter_ewma_limit(0.5, LAM, 100, 0.05, n_paths=2000, seed=3)
        rng = random.Random(rng_seed)
        peaks = [
            ewma_peak(ar1_simulate(100, 0.0, 1.0, 0.5, rng), LAM) for _ in range(2000)
        ]
        self.assertEqual(sum(p >= h for p in peaks), 100)

    def test_phi_zero_matches_the_horizon_chain(self) -> None:
        """ORACLE-CHAIN: at phi = 0 the limit gives alpha within the quantile error."""
        alpha, paths = 0.05, 4000
        h = known_parameter_ewma_limit(0.0, LAM, 60, alpha, n_paths=paths, seed=4)
        exact = chain_signal_probability(LAM, h, 60, 81)
        coarse = chain_signal_probability(LAM, h, 15, 81)
        fine = chain_signal_probability(LAM, h, 15, 161)
        self.assertLess(abs(coarse - fine), 1e-3)
        self.assertLess(
            abs(exact - alpha), 4.0 * math.sqrt(alpha * (1 - alpha) / paths)
        )

    def test_phi_zero_probability_matches_the_horizon_chain(self) -> None:
        """ORACLE-CHAIN: the simulated probability equals the chain within 4 MCSE."""
        limit = 1.0
        exact = chain_signal_probability(LAM, limit, 60, 81)
        rate, se = ewma_false_alarm_probability(
            0.0, LAM, limit, 60, n_paths=8000, seed=9
        )
        self.assertGreater(se, 0.0)
        self.assertLess(abs(rate - exact), 4.0 * se + 1e-3)

    def test_phi_zero_run_length_matches_ewma_arl(self) -> None:
        """ORACLE-ARL: the mean run length equals ewma_arl at phi = 0."""
        width = 2.0
        study = ewma_run_length_study(
            0.0, LAM, width * SQRT_ASYMPTOTIC, n_paths=3000, seed=11
        )
        self.assertEqual(study.n_censored, 0)
        want = ewma_arl(LAM, width)
        self.assertLess(abs(study.mean - want), 4.0 * study.standard_error)

    def test_width_for_target_arl_gives_that_run_length(self) -> None:
        """ORACLE-ARL: the width of ewma_width_for_arl gives a simulated ARL of 100."""
        width = ewma_width_for_arl(LAM, 100.0)
        study = ewma_run_length_study(
            0.0, LAM, width * SQRT_ASYMPTOTIC, n_paths=3000, seed=12
        )
        self.assertEqual(study.n_censored, 0)
        self.assertLess(abs(study.mean - 100.0), 4.0 * study.standard_error)

    def test_autocorrelated_run_length_matches_the_nystroem_arl(self) -> None:
        """ORACLE-ARL: mean run length equals ewma_arl_ar1 at phi = 0.5."""
        width = 2.0
        means = {}
        for phi in (0.5,):
            study = ewma_run_length_study(
                phi, LAM, width * SQRT_ASYMPTOTIC, n_paths=2500, seed=11
            )
            self.assertEqual(study.n_censored, 0)
            want = ewma_arl_ar1(LAM, width, phi=phi)
            self.assertLess(abs(study.mean - want), 4.0 * study.standard_error)
            means[phi] = study.mean
        # positive correlation shortens the in-control run length
        self.assertLess(means[0.5], ewma_arl(LAM, width))

    def test_limit_increases_with_phi_and_is_reproducible(self) -> None:
        """The limit grows with phi on the table and repeats with the same seed."""
        grid = (-0.4, 0.2, 0.8)
        table = known_ewma_limit_table(grid, LAM, 100, 0.05, n_paths=600, seed=2)
        self.assertEqual(
            table, known_ewma_limit_table(grid, LAM, 100, 0.05, n_paths=600, seed=2)
        )
        for lo, hi in zip(table, table[1:], strict=False):
            self.assertLess(lo, hi)

    def test_validation(self) -> None:
        """Out-of-range inputs raise ValueError."""
        with self.assertRaises(ValueError):
            known_parameter_ewma_limit(1.0, LAM, 100, 0.05)
        with self.assertRaises(ValueError):
            known_parameter_ewma_limit(0.5, LAM, 0, 0.05)
        with self.assertRaises(ValueError):
            known_parameter_ewma_limit(0.5, LAM, 100, 1.0)
        with self.assertRaises(ValueError):
            known_parameter_ewma_limit(0.5, LAM, 100, 0.05, n_paths=5)
        with self.assertRaises(ValueError):
            ewma_false_alarm_probability(0.5, LAM, 0.0, 100)
        with self.assertRaises(ValueError):
            ewma_run_length_study(0.5, LAM, -1.0)
        with self.assertRaises(ValueError):
            ewma_run_length_study(0.5, LAM, 1.0, max_length=0)
        self.assertIsInstance(
            ewma_run_length_study(0.5, LAM, 1.0, n_paths=10, max_length=3),
            EwmaRunLengthStudy,
        )


class EstimatedBaselineTests(unittest.TestCase):
    """The limit that allows for a baseline estimated from m readings."""

    PHI = 0.5
    HORIZON = 100
    ALPHA = 0.05

    def test_direct_limit_trend_and_averaged_rate(self) -> None:
        """The averaged-calibration limit falls with m towards the known limit.

        Fresh worlds at the limit for m = 60 then signal with probability alpha.
        """
        known = known_parameter_ewma_limit(
            self.PHI, LAM, self.HORIZON, self.ALPHA, n_paths=3000, seed=2
        )
        worlds = 1200
        limits = {
            m: ewma_direct_limit(
                self.PHI, m, LAM, self.HORIZON, self.ALPHA, n_worlds=worlds, seed=3
            )
            for m in (20, 60, 150)
        }
        self.assertGreater(limits[20], limits[60] + 0.15)
        self.assertGreater(limits[60], limits[150] + 0.05)
        self.assertGreater(limits[20], 1.3 * known)
        self.assertLess(abs(limits[150] / known - 1.0), 0.12)
        rate, se = averaged_rate(
            self.PHI, 60, LAM, self.HORIZON, limits[60], worlds, seed=20261204
        )
        # the limit is itself a quantile of 1200 peaks, so allow its own error
        allowance = 4.0 * math.hypot(se, math.sqrt(0.05 * 0.95 / worlds))
        self.assertLess(abs(rate - self.ALPHA), allowance)

    def test_multiplier_trend_in_m(self) -> None:
        """The bootstrap multiplier falls towards one as the record grows."""
        grid = (0.2, 0.5, 0.8)
        known = known_ewma_limit_table(
            grid, LAM, self.HORIZON, self.ALPHA, n_paths=1500, seed=1
        )
        mult = [
            ewma_bootstrap_limit_multiplier(
                self.PHI,
                m,
                LAM,
                self.HORIZON,
                self.ALPHA,
                grid,
                known,
                n_boot=600,
                seed=5,
            )
            for m in (30, 100, 250)
        ]
        self.assertGreater(mult[0], mult[1] + 0.15)
        self.assertGreater(mult[1], mult[2] + 0.04)
        self.assertGreater(mult[0], 1.3)
        self.assertLess(abs(mult[2] - 1.0), 0.12)

    def test_study_at_one_hundred_readings(self) -> None:
        """ORACLE-MC: the corrected limit removes most of the plug-in excess.

        The check is one-sided on purpose. The plug-in rate is clearly above
        alpha, the corrected rate is clearly below the plug-in rate and not
        below alpha (minus three binomial standard errors), and it stays well
        under the plug-in excess. A remainder above alpha is expected (about
        0.009 with a well-resolved curve, ADR-0310) and is not asserted away;
        this coarse curve (three grid points, 400 bootstrap worlds) has its own
        noise that ``mc_se`` does not include.
        """
        grid = (0.2, 0.5, 0.8)
        curve = ewma_limit_curve(
            100,
            LAM,
            self.HORIZON,
            self.ALPHA,
            grid,
            n_boot=400,
            known_paths=800,
            seed=5,
        )
        self.assertIsInstance(curve, EwmaLimitCurve)
        study = estimated_ewma_false_alarm_study(
            0.0, 1.0, self.PHI, curve, 1500, seed=7, known_paths=1500
        )
        self.assertIsInstance(study, EstimatedEwmaStudy)
        se_known, se_plug, se_corr = study.mc_se
        self.assertLess(abs(study.known_rate - self.ALPHA), 4.0 * se_known + 0.005)
        self.assertGreater(study.plug_in_rate, self.ALPHA + 4.0 * se_plug)
        self.assertGreater(study.corrected_rate, self.ALPHA - 3.0 * se_corr)
        self.assertLess(study.corrected_rate, self.ALPHA + 0.04)
        self.assertLess(study.corrected_rate, study.plug_in_rate - 4.0 * se_plug)
        self.assertGreater(study.mean_corrected_limit, study.mean_plug_in_limit)
        self.assertLess(abs(study.mean_phi_hat - self.PHI), 0.1)

    def test_study_at_thirty_readings_improves_but_keeps_a_remainder(self) -> None:
        """ORACLE-MC: at m = 30 the corrected rate is far below the plug-in rate."""
        grid = (0.2, 0.5, 0.8)
        curve = ewma_limit_curve(
            30,
            LAM,
            self.HORIZON,
            self.ALPHA,
            grid,
            n_boot=400,
            known_paths=800,
            seed=5,
        )
        study = estimated_ewma_false_alarm_study(
            0.0, 1.0, self.PHI, curve, 1500, seed=7, known_paths=1500
        )
        self.assertGreater(study.plug_in_rate, 4.0 * self.ALPHA)
        self.assertLess(study.corrected_rate, 0.5 * study.plug_in_rate)
        self.assertGreater(study.corrected_rate, self.ALPHA)

    def test_curve_interpolation(self) -> None:
        """The curve returns the table values at grid points and interpolates."""
        curve = EwmaLimitCurve(
            phis=(0.0, 0.5, 1.0 - 1e-9),
            known=(1.0, 2.0, 4.0),
            multiplier=(1.2, 1.6, 2.0),
            n=50,
            smoothing=LAM,
            horizon=100,
            alpha=0.05,
            n_boot=10,
        )
        plug, corr = curve.limits(0.5)
        self.assertAlmostEqual(plug, 2.0, places=14)
        self.assertAlmostEqual(corr, 3.2, places=14)
        plug, corr = curve.limits(0.25)
        self.assertAlmostEqual(plug, math.sqrt(2.0), places=14)
        self.assertAlmostEqual(corr, 1.4 * math.sqrt(2.0), places=14)
        self.assertEqual(curve.limits(-0.9), (1.0, 1.2))

    def test_chart_from_a_record(self) -> None:
        """The chart holds the fit, consistent limits and an equivalent monitor."""
        rng = random.Random(8)
        record = ar1_simulate(80, 5.0, 4.0, 0.5, rng)
        chart = estimated_ewma_chart(
            record, LAM, 100, 0.05, n_boot=150, known_paths=300, seed=1
        )
        self.assertIsInstance(chart, EstimatedEwmaChart)
        fit = fit_ar1(record)
        self.assertEqual(chart.fit.phi, fit.phi)
        self.assertEqual(chart.fit.mean, fit.mean)
        self.assertAlmostEqual(
            chart.corrected_limit, chart.multiplier * chart.plug_in_limit, places=14
        )
        monitor = chart.monitor()
        self.assertAlmostEqual(monitor.limit, chart.corrected_limit, places=12)
        self.assertEqual(monitor.target, fit.mean)
        self.assertAlmostEqual(monitor.scale, math.sqrt(fit.variance), places=14)
        plug_monitor = chart.monitor(corrected=False)
        self.assertAlmostEqual(plug_monitor.limit, chart.plug_in_limit, places=12)
        self.assertAlmostEqual(
            chart.ar1_width(),
            chart.corrected_limit / math.sqrt(ewma_ar1_variance(LAM, fit.phi)),
            places=14,
        )
        again = estimated_ewma_chart(
            record, LAM, 100, 0.05, n_boot=150, known_paths=300, seed=1
        )
        self.assertEqual(again.corrected_limit, chart.corrected_limit)

    def test_validation(self) -> None:
        """Out-of-range inputs raise ValueError."""
        with self.assertRaises(ValueError):
            estimated_ewma_chart([1.0, 2.0, 3.0], LAM, 100, 0.05)
        with self.assertRaises(ValueError):
            ewma_direct_limit(0.5, 5, LAM, 100, 0.05)
        with self.assertRaises(ValueError):
            ewma_bootstrap_limit_multiplier(
                0.5, 50, LAM, 100, 0.05, (0.0, 0.5), (1.0,), n_boot=20
            )
        with self.assertRaises(ValueError):
            ewma_limit_curve(50, LAM, 100, 0.05, (0.5,))
        with self.assertRaises(ValueError):
            estimated_ewma_chart([float(i % 3) for i in range(20)], 1.5, 100, 0.05)


if __name__ == "__main__":
    unittest.main()
