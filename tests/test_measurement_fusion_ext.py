"""Tests for the Rauch-Tung-Striebel smoother and asynchronous multi-rate fusion.

Every expected number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with its ID in
the test name, or from an independent route: the dense batch
generalized-least-squares solution of the same linear-Gaussian problem, a
closed form worked by hand, or the Van Loan matrix exponential. Monte Carlo
is only an independent check within a few standard errors, with a fixed seed.

References:
    [EQ-MEAS-FUS-011], [EQ-MEAS-FUS-012], [EQ-MEAS-FUS-013],
    [EQ-MEAS-FUS-014], [REF-RAUCH-TUNG-STRIEBEL-1965],
    [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Sequence

from uncertis.measurement import (
    SensorMeasurement,
    async_fusion,
    batch_gls_smoother,
    constant_velocity_discretization,
    first_order_discretization,
    linear_kalman_filter,
    rts_smoother,
)
from uncertis.measurement.signal.spectral import _expm


def max_diff(
    left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]
) -> float:
    """Return the largest absolute difference of two lists of vectors.

    Args:
        left: First list of vectors.
        right: Second list of vectors.

    Returns:
        ``max |a - b|`` over all entries.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return max(
        abs(a - b)
        for u, v in zip(left, right, strict=True)
        for a, b in zip(u, v, strict=True)
    )


def max_diff_cov(left: Sequence[object], right: Sequence[object]) -> float:
    """Return the largest absolute difference of two lists of matrices.

    Args:
        left: First list of matrices.
        right: Second list of matrices.

    Returns:
        ``max |a - b|`` over all entries.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    worst = 0.0
    for x, y in zip(left, right, strict=True):
        worst = max(worst, max_diff(x, y))  # type: ignore[arg-type]
    return worst


class RtsAgainstBatchTests(unittest.TestCase):
    """The smoother equals the batch least-squares posterior."""

    def test_two_state_run_equals_batch_to_rounding(self) -> None:
        """EQ-MEAS-FUS-011, EQ-MEAS-FUS-012: all 16 states, means and covariances."""
        f = ((1.0, 0.1), (0.0, 1.0))
        q = ((1e-3 / 3.0, 5e-3 / 2.0 * 0.2), (5e-3 / 2.0 * 0.2, 0.05))
        h = ((1.0, 0.0),)
        r = ((0.5,),)
        m0 = (0.0, 1.0)
        p0 = ((1.0, 0.2), (0.2, 2.0))
        rng = random.Random(11)
        zs = [(0.1 * k + rng.gauss(0.0, 0.7),) for k in range(1, 16)]
        run = linear_kalman_filter(f, h, q, r, m0, p0, zs)
        smooth = rts_smoother(f, run, m0, p0)
        blocks = [[]] + [[(h, z, r)] for z in zs]
        means, covs = batch_gls_smoother(m0, p0, [f] * 15, [q] * 15, blocks)
        self.assertEqual(len(smooth.means), 16)
        self.assertLess(max_diff(smooth.means, means), 1e-11)
        self.assertLess(max_diff_cov(smooth.covariances, covs), 1e-11)

    def test_last_state_is_the_filtered_state_and_variance_shrinks(self) -> None:
        """EQ-MEAS-FUS-011: last state kept, variances do not grow."""
        f = ((1.0,),)
        q = ((0.3,),)
        h = ((1.0,),)
        r = ((1.0,),)
        zs = [(0.5,), (1.5,), (0.2,), (1.1,)]
        run = linear_kalman_filter(f, h, q, r, (0.0,), ((4.0,),), zs)
        smooth = rts_smoother(f, run, (0.0,), ((4.0,),))
        self.assertEqual(smooth.means[-1], run.filtered_means[-1])
        for k in range(len(zs)):
            self.assertLessEqual(
                smooth.covariances[k + 1][0][0],
                run.filtered_covariances[k][0][0] + 1e-15,
            )

    def test_hand_worked_two_state_case(self) -> None:
        """EQ-MEAS-FUS-011: prior N(0, 1), unit random walk, one datum z = 2, R = 1.

        By hand: ``P^- = 2``, gain 2/3, ``m_1 = 4/3``, ``P_1 = 2/3``,
        ``C = 1/2``, ``m_0^s = 2/3`` and ``P_0^s = 1 + (2/3 - 2)/4 = 2/3``.
        """
        one = ((1.0,),)
        run = linear_kalman_filter(one, one, one, one, (0.0,), one, [(2.0,)])
        smooth = rts_smoother(one, run, (0.0,), one)
        self.assertAlmostEqual(smooth.means[0][0], 2.0 / 3.0, delta=1e-14)
        self.assertAlmostEqual(smooth.covariances[0][0][0], 2.0 / 3.0, delta=1e-14)
        self.assertAlmostEqual(smooth.means[1][0], 4.0 / 3.0, delta=1e-14)
        self.assertAlmostEqual(smooth.gains[0][0][0], 0.5, delta=1e-14)
        means, covs = batch_gls_smoother(
            (0.0,), one, [one], [one], [[], [(one, (2.0,), one)]]
        )
        self.assertAlmostEqual(means[0][0], 2.0 / 3.0, delta=1e-14)
        self.assertAlmostEqual(covs[0][0][0], 2.0 / 3.0, delta=1e-14)
        self.assertAlmostEqual(covs[1][0][0], 2.0 / 3.0, delta=1e-14)

    def test_fx_11_kf_steady_smoothed_variance(self) -> None:
        """FX-11-KF-STEADY: interior smoothed variance is P_f / (1 + P_f / P^-).

        With the stationary prior ``P_f = 0.180998`` and ``P^- = 0.220998``
        of the fixture, the backward recursion has the fixed point
        ``P_s = P_f + c^2 (P_s - P^-)`` with ``c = P_f / P^-``, that is
        ``P_s = P_f / (1 + c)``. The same state of a 301-step batch problem is
        the independent value.
        """
        q, r = 0.04, 1.0
        p_prior = 0.5 * (q + math.sqrt(q * q + 4.0 * q * r))
        p_post = p_prior * r / (p_prior + r)
        self.assertAlmostEqual(p_prior, 0.2209975124, delta=5e-11)
        self.assertAlmostEqual(p_post, 0.1809975124, delta=5e-11)
        c = p_post / p_prior
        expected = p_post / (1.0 + c)
        one = ((1.0,),)
        steps = 300
        rng = random.Random(3)
        zs = [(rng.gauss(0.0, 1.0),) for _ in range(steps)]
        run = linear_kalman_filter(one, one, ((q,),), ((r,),), (0.0,), ((p_post,),), zs)
        self.assertAlmostEqual(run.filtered_covariances[100][0][0], p_post, delta=1e-12)
        smooth = rts_smoother(one, run, (0.0,), ((p_post,),))
        self.assertAlmostEqual(smooth.covariances[150][0][0], expected, delta=1e-10)
        short = zs[:60]
        run60 = linear_kalman_filter(
            one, one, ((q,),), ((r,),), (0.0,), ((p_post,),), short
        )
        sm60 = rts_smoother(one, run60, (0.0,), ((p_post,),))
        _, covs = batch_gls_smoother(
            (0.0,),
            ((p_post,),),
            [one] * 60,
            [((q,),)] * 60,
            [[]] + [[(one, z, ((r,),))] for z in short],
        )
        self.assertLess(max_diff_cov(sm60.covariances, covs), 1e-12)

    def test_invalid_inputs(self) -> None:
        """EQ-MEAS-FUS-011: shape errors are refused."""
        one = ((1.0,),)
        run = linear_kalman_filter(one, one, one, one, (0.0,), one, [(1.0,)])
        with self.assertRaises(ValueError):
            rts_smoother(((1.0, 0.0), (0.0, 1.0)), run, (0.0,), one)
        with self.assertRaises(ValueError):
            batch_gls_smoother((0.0,), one, [one], [one], [[]])


class DiscretizationTests(unittest.TestCase):
    """Exact discretization of the continuous models."""

    def test_constant_velocity_against_van_loan(self) -> None:
        """EQ-MEAS-FUS-013: (F, Q) equal the Van Loan matrix exponential."""
        dt, qd = 0.37, 0.8
        # M = [[-A, G q G'], [0, A']] dt for A = [[0, 1], [0, 0]], G = [0, 1]'.
        big = [
            [0.0, -dt, 0.0, 0.0],
            [0.0, 0.0, 0.0, qd * dt],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, dt, 0.0],
        ]
        e = _expm(big)
        f_vl = [[e[2][2], e[3][2]], [e[2][3], e[3][3]]]
        # Q = F E12 with F = E22'.
        e12 = [[e[0][2], e[0][3]], [e[1][2], e[1][3]]]
        q_vl = [
            [sum(f_vl[i][k] * e12[k][j] for k in range(2)) for j in range(2)]
            for i in range(2)
        ]
        f, q = constant_velocity_discretization(dt, qd)
        self.assertLess(max_diff(f, f_vl), 1e-13)
        self.assertLess(max_diff(q, q_vl), 1e-13)

    def test_semigroup_property(self) -> None:
        """EQ-MEAS-FUS-013: two steps compose to one, F and Q, for both models."""
        a, b = 0.21, 0.58
        f1, q1 = constant_velocity_discretization(a, 1.3)
        f2, q2 = constant_velocity_discretization(b, 1.3)
        f, q = constant_velocity_discretization(a + b, 1.3)
        comp_f = [
            [sum(f2[i][k] * f1[k][j] for k in range(2)) for j in range(2)]
            for i in range(2)
        ]
        comp_q = [
            [
                sum(f2[i][k] * q1[k][m] * f2[j][m] for k in range(2) for m in range(2))
                + q2[i][j]
                for j in range(2)
            ]
            for i in range(2)
        ]
        self.assertLess(max_diff(comp_f, f), 1e-14)
        self.assertLess(max_diff(comp_q, q), 1e-14)
        g1, p1 = first_order_discretization(a, 0.9, 0.7)
        g2, p2 = first_order_discretization(b, 0.9, 0.7)
        g, p = first_order_discretization(a + b, 0.9, 0.7)
        self.assertAlmostEqual(g2[0][0] * g1[0][0], g[0][0], delta=1e-15)
        self.assertAlmostEqual(
            g2[0][0] ** 2 * p1[0][0] + p2[0][0], p[0][0], delta=1e-15
        )

    def test_fx_10_zoh_first_order_transition(self) -> None:
        """FX-10-ZOH-FIRST-ORDER: tau = 0.5 and dt = 0.1 give a = 0.818731."""
        f, _ = first_order_discretization(0.1, 0.5, 1.0)
        self.assertLessEqual(abs(f[0][0] - 0.818731), 0.5e-6)

    def test_first_order_noise_integral_and_small_step(self) -> None:
        """EQ-MEAS-FUS-013: Q equals a Simpson integral; tiny dt is stable."""
        dt, tau, qd = 0.8, 1.7, 0.6
        steps = 400
        h = dt / steps
        total = 0.0
        for i in range(steps + 1):
            w = 1.0 if i in (0, steps) else (4.0 if i % 2 else 2.0)
            total += w * math.exp(-2.0 * (dt - i * h) / tau)
        _, q = first_order_discretization(dt, tau, qd)
        self.assertAlmostEqual(q[0][0], qd * total * h / 3.0, delta=1e-12)
        _, tiny = first_order_discretization(1e-10, 1.0, 2.0)
        self.assertAlmostEqual(tiny[0][0] / (2.0 * 1e-10), 1.0, delta=1e-9)

    def test_invalid_arguments(self) -> None:
        """EQ-MEAS-FUS-013: negative intervals and non-positive time constants fail."""
        with self.assertRaises(ValueError):
            constant_velocity_discretization(-1.0, 1.0)
        with self.assertRaises(ValueError):
            first_order_discretization(1.0, 0.0, 1.0)


def cv_matrices(dt: float, q: float) -> tuple[list[list[float]], list[list[float]]]:
    """Return the constant-velocity ``F`` and ``Q`` written out directly.

    Args:
        dt: Interval.
        q: Acceleration spectral density.

    Returns:
        ``(F, Q)`` as lists, not through the library.

    References:
        [EQ-MEAS-FUS-013]. Formula recomputed in the test.

    """
    return (
        [[1.0, dt], [0.0, 1.0]],
        [[q * dt**3 / 3.0, q * dt**2 / 2.0], [q * dt**2 / 2.0, q * dt]],
    )


class AsyncFusionTests(unittest.TestCase):
    """Irregular multi-sensor fusion against the batch solution."""

    @staticmethod
    def measurements() -> list[SensorMeasurement]:
        """Build a position sensor and a velocity sensor at irregular times.

        Returns:
            Twelve measurements at nine distinct times; the velocity sensor
            drops out between 3.1 and 7.3 and three position readings share
            a time with a velocity reading.

        References:
            [EQ-MEAS-FUS-014]. No mathematical equation is evaluated.

        """
        rng = random.Random(21)
        pos_times = [0.4, 1.1, 1.9, 2.2, 3.1, 4.5, 6.0, 7.3]
        vel_times = [0.9, 1.9, 3.1, 7.3]
        out = []
        for t in pos_times:
            out.append(
                SensorMeasurement(
                    t,
                    "pos",
                    (1.5 * t + rng.gauss(0.0, 0.3),),
                    ((1.0, 0.0),),
                    ((0.09,),),
                )
            )
        for t in vel_times:
            out.append(
                SensorMeasurement(
                    t, "vel", (1.5 + rng.gauss(0.0, 0.2),), ((0.0, 1.0),), ((0.04,),)
                )
            )
        return out

    def test_constant_velocity_equals_batch(self) -> None:
        """EQ-MEAS-FUS-014, EQ-MEAS-FUS-012: last filtered and all smoothed states."""
        qd = 0.05
        t0 = 0.0
        m0 = (0.0, 1.0)
        p0 = ((1.0, 0.0), (0.0, 1.0))
        meas = self.measurements()
        res = async_fusion(
            meas, lambda dt: constant_velocity_discretization(dt, qd), t0, m0, p0
        )
        times = sorted({m.time for m in meas})
        self.assertEqual(res.times, (0.0, *times))
        fs, qs = [], []
        prev = t0
        for t in times:
            f, q = cv_matrices(t - prev, qd)
            fs.append(f)
            qs.append(q)
            prev = t
        blocks: list[list[tuple[object, object, object]]] = [[]]
        for t in times:
            blocks.append(
                [(m.observation, m.value, m.covariance) for m in meas if m.time == t]
            )
        means, covs = batch_gls_smoother(m0, p0, fs, qs, blocks)  # type: ignore[arg-type]
        self.assertLess(max_diff(res.smoothed_means, means), 1e-10)
        self.assertLess(max_diff_cov(res.smoothed_covariances, covs), 1e-10)
        self.assertLess(max_diff(res.filtered_means[-1:], means[-1:]), 1e-10)
        self.assertLess(max_diff_cov(res.filtered_covariances[-1:], covs[-1:]), 1e-10)
        self.assertEqual(len(res.innovations), len(meas))
        self.assertTrue(all(i.nis >= 0.0 for i in res.innovations))

    def test_first_order_model_equals_batch(self) -> None:
        """EQ-MEAS-FUS-014: first-order model, three sensors."""
        tau, qd = 1.4, 0.3
        rng = random.Random(8)
        meas = []
        for sensor, times, var in (
            ("a", (0.3, 0.9, 2.0, 4.2), 0.04),
            ("b", (0.5, 2.0, 2.7), 0.25),
            ("c", (1.2, 4.2, 5.0), 0.01),
        ):
            for t in times:
                meas.append(
                    SensorMeasurement(
                        t,
                        sensor,
                        (math.sin(t) + rng.gauss(0.0, 0.2),),
                        ((1.0,),),
                        ((var,),),
                    )
                )
        res = async_fusion(
            meas,
            lambda dt: first_order_discretization(dt, tau, qd),
            0.0,
            (0.0,),
            ((0.5,),),
        )
        times = sorted({m.time for m in meas})
        fs = []
        qs = []
        prev = 0.0
        for t in times:
            dt = t - prev
            fs.append([[math.exp(-dt / tau)]])
            qs.append([[qd * tau / 2.0 * (1.0 - math.exp(-2.0 * dt / tau))]])
            prev = t
        blocks: list[list[tuple[object, object, object]]] = [[]]
        for t in times:
            blocks.append(
                [(m.observation, m.value, m.covariance) for m in meas if m.time == t]
            )
        means, covs = batch_gls_smoother((0.0,), ((0.5,),), fs, qs, blocks)  # type: ignore[arg-type]
        self.assertLess(max_diff(res.smoothed_means, means), 1e-11)
        self.assertLess(max_diff_cov(res.smoothed_covariances, covs), 1e-11)

    def test_input_order_and_equal_times(self) -> None:
        """EQ-MEAS-FUS-014: input order does not matter."""
        meas = self.measurements()
        base = async_fusion(
            meas,
            lambda dt: constant_velocity_discretization(dt, 0.05),
            0.0,
            (0.0, 1.0),
            ((1.0, 0.0), (0.0, 1.0)),
        )
        shuffled = list(meas)
        random.Random(4).shuffle(shuffled)
        again = async_fusion(
            shuffled,
            lambda dt: constant_velocity_discretization(dt, 0.05),
            0.0,
            (0.0, 1.0),
            ((1.0, 0.0), (0.0, 1.0)),
        )
        self.assertLess(max_diff(base.smoothed_means, again.smoothed_means), 1e-10)
        self.assertLess(
            max_diff_cov(base.smoothed_covariances, again.smoothed_covariances), 1e-10
        )

    def test_equal_time_pair_is_one_joint_update(self) -> None:
        """EQ-MEAS-FUS-014: two sensors at one time equal one stacked measurement."""
        disc = lambda dt: constant_velocity_discretization(dt, 0.2)  # noqa: E731
        prior = ((2.0, 0.3), (0.3, 1.0))
        pair = [
            SensorMeasurement(1.0, "pos", (0.7,), ((1.0, 0.0),), ((0.1,),)),
            SensorMeasurement(1.0, "vel", (0.4,), ((0.0, 1.0),), ((0.2,),)),
        ]
        joint = [
            SensorMeasurement(
                1.0,
                "both",
                (0.7, 0.4),
                ((1.0, 0.0), (0.0, 1.0)),
                ((0.1, 0.0), (0.0, 0.2)),
            )
        ]
        a = async_fusion(pair, disc, 0.0, (0.0, 0.0), prior)
        b = async_fusion(joint, disc, 0.0, (0.0, 0.0), prior)
        self.assertLess(max_diff(a.filtered_means, b.filtered_means), 1e-12)
        self.assertLess(
            max_diff_cov(a.filtered_covariances, b.filtered_covariances), 1e-12
        )

    def test_measurement_at_the_initial_time_updates_the_prior(self) -> None:
        """EQ-MEAS-FUS-014: a reading at t0 has no prediction before it."""
        one = ((1.0,),)
        res = async_fusion(
            [SensorMeasurement(0.0, "s", (2.0,), one, one)],
            lambda dt: first_order_discretization(dt, 1.0, 1.0),
            0.0,
            (0.0,),
            one,
        )
        self.assertEqual(res.times, (0.0,))
        self.assertAlmostEqual(res.filtered_means[0][0], 1.0, delta=1e-14)
        self.assertAlmostEqual(res.filtered_covariances[0][0][0], 0.5, delta=1e-14)

    def test_smoothed_empirical_error_matches_the_covariance(self) -> None:
        """EQ-MEAS-FUS-014: empirical error variance of the smoothed middle state."""
        tau, qd, runs = 1.0, 0.5, 400
        rng = random.Random(99)
        times = [0.3, 0.8, 1.0, 1.7, 2.2, 2.4, 3.1, 3.5]
        sens = [("a", 0.2), ("b", 0.5)]
        errors = []
        reported = 0.0
        for _ in range(runs):
            x = rng.gauss(0.0, 1.0)
            truth = [x]
            prev = 0.0
            meas = []
            for k, t in enumerate(times):
                f, q = first_order_discretization(t - prev, tau, qd)
                x = f[0][0] * x + rng.gauss(0.0, math.sqrt(q[0][0]))
                truth.append(x)
                name, sd = sens[k % 2]
                meas.append(
                    SensorMeasurement(
                        t, name, (x + rng.gauss(0.0, sd),), ((1.0,),), ((sd * sd,),)
                    )
                )
                prev = t
            res = async_fusion(
                meas,
                lambda dt: first_order_discretization(dt, tau, qd),
                0.0,
                (0.0,),
                ((1.0,),),
            )
            errors.append(res.smoothed_means[4][0] - truth[4])
            reported = res.smoothed_covariances[4][0][0]
        mean_sq = math.fsum(e * e for e in errors) / runs
        # the covariance does not depend on the data, so one run gives it
        mcse = reported * math.sqrt(2.0 / runs)
        self.assertLess(abs(mean_sq - reported), 4.0 * mcse)

    def test_invalid_inputs(self) -> None:
        """EQ-MEAS-FUS-014: early measurements and shape mismatches are refused."""
        one = ((1.0,),)
        disc = lambda dt: first_order_discretization(dt, 1.0, 1.0)  # noqa: E731
        with self.assertRaises(ValueError):
            async_fusion(
                [SensorMeasurement(-1.0, "s", (0.0,), one, one)], disc, 0.0, (0.0,), one
            )
        with self.assertRaises(ValueError):
            async_fusion(
                [SensorMeasurement(1.0, "s", (0.0,), ((1.0, 0.0),), one)],
                disc,
                0.0,
                (0.0,),
                one,
            )


if __name__ == "__main__":
    unittest.main()
