"""Tests for run length and detection delay of charts under AR(1) readings.

No fixture of ``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md`` covers these
charts, so the oracles carry ``ORACLE-`` names and are independent routes: the
Brook-Evans chain of :mod:`uncertis.measurement.quality_control.monitors` extrapolated
in the cell count, closed forms of the Shewhart chart, a Simpson solution of the
one-dimensional integral equation, and seeded simulation of the library monitors. Monte
Carlo is a check within its standard error, never an expected value.

References:
    [REF-BROOK-EVANS-1972], [REF-PAGE-1954], [REF-ROBERTS-1959].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable
from statistics import NormalDist

from uncertis.core.random_streams import derive_seed
from uncertis.measurement import (
    CusumMonitor,
    EwmaMonitor,
    cusum_arl,
    cusum_arl_ar1,
    cusum_delay_ar1,
    cusum_residual_delay,
    ewma_arl,
    ewma_arl_ar1,
    ewma_delay_ar1,
    ewma_residual_delay,
    false_alarm_study,
)
from uncertis.numerics.linalg import lu_solve

NORMAL = NormalDist()
GRID = {"n_states": 12, "n_z": 10, "quad": 48, "z_span": 6.0}
Monitor = EwmaMonitor | CusumMonitor


def richardson(chart: Callable[[int], float], coarse: int, fine: int) -> float:
    """Return the Brook-Evans value extrapolated from two cell counts.

    The Brook-Evans error falls like ``1 / N^2`` (the registry record of the
    chain); eliminating that term gives
    ``(N_2^2 f(N_2) - N_1^2 f(N_1)) / (N_2^2 - N_1^2)``.

    References:
        [EQ-MEAS-QC-012].

    """
    return (fine**2 * chart(fine) - coarse**2 * chart(coarse)) / (fine**2 - coarse**2)


def simulate_delays(
    make: Callable[[], Monitor],
    *,
    phi: float,
    shift: float,
    change_time: int,
    reps: int,
    seed: int,
    residual: bool = False,
) -> tuple[float, float, int]:
    """Simulate the delay after a change, given no signal before it.

    The noise is a stationary AR(1) process with unit variance; the readings
    are ``z_t + shift`` after ``change_time``. A residual chart sees the
    standardized one-step prediction errors of the readings.

    Returns:
        The mean delay, its standard error and the number of kept replicates.

    References:
        [EQ-MEAS-QC-018]. Generator of the AR(1) data; the monitors are the
        library classes, a route independent of the matrix solution.

    """
    innovation = math.sqrt(1.0 - phi * phi)
    delays: list[int] = []
    for i in range(reps):
        rng = random.Random(derive_seed(seed, "delay-ar1", i))
        monitor = make()
        z = rng.gauss(0.0, 1.0)
        previous_reading = 0.0
        t = 1
        while True:
            if t > 1:
                z = phi * z + innovation * rng.gauss(0.0, 1.0)
            reading = z + (shift if t > change_time else 0.0)
            if residual:
                scale = 1.0 if t == 1 else innovation
                value = (reading - phi * previous_reading) / scale
            else:
                value = reading
            previous_reading = reading
            fired = monitor.update(value)
            if fired and t <= change_time:
                break
            if fired:
                delays.append(t - change_time)
                break
            t += 1
            if t > 100000:
                raise AssertionError("run did not end")
    n = len(delays)
    mean = math.fsum(delays) / n
    var = math.fsum((d - mean) ** 2 for d in delays) / (n - 1)
    return mean, math.sqrt(var / n), n


def simpson_shewhart_arl(limit: float, phi: float, points: int = 161) -> float:
    """Solve ``u(z) = 1 + int_{-L}^{L} g(z' | z) u(z') dz'`` by Simpson's rule.

    The Shewhart chart (EWMA with ``lambda = 1``) on AR(1) noise signals when
    ``|z| >= L``; the first noise value is ``N(0, 1)``.

    References:
        [EQ-MEAS-QC-050]. Independent one-dimensional route (derived here).

    """
    h = 2.0 * limit / (points - 1)
    xs = [-limit + i * h for i in range(points)]
    weights = [
        h / 3.0 * (1 if i in (0, points - 1) else 4 if i % 2 else 2)
        for i in range(points)
    ]
    s = math.sqrt(1.0 - phi * phi)

    def kernel(x: float, mean: float, sd: float) -> float:
        return NORMAL.pdf((x - mean) / sd) / sd

    system = tuple(
        tuple(
            (1.0 if i == j else 0.0) - weights[j] * kernel(xs[j], phi * xs[i], s)
            for j in range(points)
        )
        for i in range(points)
    )
    u = lu_solve(system, (1.0,) * points)
    return 1.0 + math.fsum(
        weights[j] * kernel(xs[j], 0.0, 1.0) * u[j] for j in range(points)
    )


class TestIndependentLimit(unittest.TestCase):
    """The zero-autocorrelation limit equals the Brook-Evans results."""

    def test_oracle_ewma_phi_zero_matches_extrapolated_brook_evans(self) -> None:
        """ORACLE-BE-EWMA: phi = 0 at lambda 0.2, L 2.7, and shifts 0 and 1."""
        for shift in (0.0, 1.0):
            ours = ewma_arl_ar1(0.2, 2.7, phi=0.0, shift=shift, **GRID)
            ref = richardson(
                lambda n, s=shift: ewma_arl(0.2, 2.7, shift=s, n_states=n), 101, 201
            )
            self.assertAlmostEqual(ours / ref, 1.0, delta=1e-4, msg=f"{ours} {ref}")

    def test_oracle_cusum_phi_zero_matches_extrapolated_brook_evans(self) -> None:
        """ORACLE-BE-CUSUM: phi = 0 at k 0.5, h 3, and shifts 0 and 1."""
        for shift in (0.0, 1.0):
            ours = cusum_arl_ar1(0.5, 3.0, phi=0.0, shift=shift, **GRID)
            ref = richardson(
                lambda n, s=shift: cusum_arl(0.5, 3.0, shift=s, n_states=n), 100, 200
            )
            self.assertAlmostEqual(ours / ref, 1.0, delta=1e-4, msg=f"{ours} {ref}")

    def test_oracle_shewhart_closed_form_at_phi_zero(self) -> None:
        """ORACLE-SHEWHART: lambda = 1 gives 1 / P(|z + delta| >= L) at phi = 0."""
        limit = 2.0
        for shift in (0.0, 0.7):
            tail = NORMAL.cdf(-limit - shift) + 1.0 - NORMAL.cdf(limit - shift)
            ours = ewma_arl_ar1(1.0, limit, phi=0.0, shift=shift, **GRID)
            self.assertAlmostEqual(ours * tail, 1.0, delta=1e-8)

    def test_oracle_shewhart_simpson_at_autocorrelation(self) -> None:
        """ORACLE-SHEWHART-SIMPSON: lambda = 1 against a Simpson solution.

        A reading beyond ``L`` signals, so integrating the next noise value
        over ``[-L, L]`` only (``z_span = L``) loses nothing.
        """
        grid = {"n_states": 10, "n_z": 10, "quad": 32, "z_span": 2.0}
        for phi in (0.5, -0.4):
            ref = simpson_shewhart_arl(2.0, phi)
            ours = ewma_arl_ar1(1.0, 2.0, phi=phi, **grid)
            self.assertAlmostEqual(ours / ref, 1.0, delta=1e-6, msg=f"{ours} {ref}")

    def test_oracle_residual_chart_has_independent_run_length(self) -> None:
        """ORACLE-RESIDUAL-ARL: in control the residual chart ignores phi."""
        ref_e = richardson(lambda n: ewma_arl(0.2, 2.7, n_states=n), 101, 201)
        ref_c = richardson(lambda n: cusum_arl(0.5, 3.0, n_states=n), 100, 200)
        for phi in (-0.6, 0.6):
            ours_e = ewma_residual_delay(0.2, 2.7, phi=phi)
            ours_c = cusum_residual_delay(0.5, 3.0, phi=phi)
            self.assertAlmostEqual(ours_e / ref_e, 1.0, delta=1e-4)
            self.assertAlmostEqual(ours_c / ref_c, 1.0, delta=1e-4)

    def test_oracle_residual_shift_algebra_by_shewhart_closed_form(self) -> None:
        """ORACLE-RESIDUAL-SHIFT: lambda = 1 residual delay in closed form.

        The first changed residual is ``N(a, 1)`` and the later ones
        ``N(b, 1)`` (``a = delta`` for ``tau = 0``, ``delta / s`` otherwise,
        ``b = delta (1 - phi) / s``); with ``p_a`` and ``p_b`` the signal
        probabilities the mean delay is ``1 + (1 - p_a) / p_b``.
        """
        limit, delta = 2.0, 0.9

        def signal(mean: float) -> float:
            return NORMAL.cdf(-limit - mean) + 1.0 - NORMAL.cdf(limit - mean)

        for phi in (0.6, -0.3):
            s = math.sqrt(1.0 - phi * phi)
            b = delta * (1.0 - phi) / s
            for tau, a in ((0, delta), (1, delta / s), (4, delta / s)):
                want = 1.0 + (1.0 - signal(a)) / signal(b)
                got = ewma_residual_delay(
                    1.0, limit, phi=phi, shift=delta, change_time=tau
                )
                self.assertAlmostEqual(got / want, 1.0, delta=1e-8)

    def test_oracle_phi_zero_residual_equals_reading_chart(self) -> None:
        """ORACLE-PHI-ZERO: residual and reading charts coincide at phi = 0."""
        for tau in (0, 3):
            a = ewma_residual_delay(0.2, 2.0, phi=0.0, shift=1.0, change_time=tau)
            b = ewma_delay_ar1(0.2, 2.0, phi=0.0, shift=1.0, change_time=tau, **GRID)
            self.assertAlmostEqual(a / b, 1.0, delta=1e-5, msg=f"{a} {b}")
            c = cusum_residual_delay(0.5, 2.5, phi=0.0, shift=1.0, change_time=tau)
            d = cusum_delay_ar1(0.5, 2.5, phi=0.0, shift=1.0, change_time=tau, **GRID)
            self.assertAlmostEqual(c / d, 1.0, delta=1e-5, msg=f"{c} {d}")


class TestGridConvergence(unittest.TestCase):
    """The Nystroem solution converges as the node counts grow."""

    def test_oracle_nystroem_convergence(self) -> None:
        """ORACLE-CONVERGENCE: errors against a finer grid fall with the grid."""
        grids = (
            {"n_states": 8, "n_z": 6, "quad": 32, "z_span": 6.0},
            {"n_states": 12, "n_z": 10, "quad": 48, "z_span": 6.0},
            {"n_states": 16, "n_z": 14, "quad": 48, "z_span": 6.0},
        )
        for call in (
            lambda g: ewma_arl_ar1(0.2, 2.7, phi=0.5, **g),
            lambda g: cusum_arl_ar1(0.5, 3.0, phi=0.5, **g),
        ):
            v = [call(g) for g in grids]
            self.assertLess(abs(v[1] - v[2]), abs(v[0] - v[2]))
            self.assertLess(abs(v[1] - v[2]) / v[2], 2e-3, msg=str(v))


class TestSimulation(unittest.TestCase):
    """Seeded simulation of the library monitors, within the standard error."""

    def check(self, value: float, sim: tuple[float, float, int]) -> None:
        """Assert agreement within four standard errors plus 1 percent grid error."""
        mean, mcse, _ = sim
        self.assertLessEqual(
            abs(mean - value), 4.0 * mcse + 1e-2 * value, msg=f"{value} vs {sim}"
        )

    def test_oracle_in_control_arl_against_false_alarm_study(self) -> None:
        """ORACLE-SIM-ARL0: positive autocorrelation, library study, 3000 runs."""
        phi = 0.5
        ewma = false_alarm_study(
            lambda: EwmaMonitor(0.2, 2.0),
            phi=phi,
            horizon=800,
            replications=3000,
            seed=11,
        )
        cusum = false_alarm_study(
            lambda: CusumMonitor(0.5, 2.5, two_sided=False),
            phi=phi,
            horizon=1500,
            replications=3000,
            seed=12,
        )
        for study, value in (
            (ewma, ewma_arl_ar1(0.2, 2.0, phi=phi, **GRID)),
            (cusum, cusum_arl_ar1(0.5, 2.5, phi=phi, **GRID)),
        ):
            self.assertLess(study.censored_fraction, 1e-3)
            self.check(
                value,
                (study.restricted_mean_run_length, study.restricted_mean_mcse, 0),
            )

    def test_oracle_in_control_arl_negative_autocorrelation(self) -> None:
        """ORACLE-SIM-ARL0-NEG: negative autocorrelation lengthens the run.

        The limits are narrower than elsewhere (lambda 0.2, L 1.6; k 0.5, h
        1.5) so that the run length is short enough for 3000 replicates.
        """
        phi = -0.5
        independent_e = ewma_arl(0.2, 1.6)
        independent_c = cusum_arl(0.5, 1.5)
        value_e = ewma_arl_ar1(0.2, 1.6, phi=phi, **GRID)
        value_c = cusum_arl_ar1(0.5, 1.5, phi=phi, **GRID)
        self.assertGreater(value_e, 4.0 * independent_e)
        self.assertGreater(value_c, 1.5 * independent_c)
        self.check(
            value_e,
            simulate_delays(
                lambda: EwmaMonitor(0.2, 1.6),
                phi=phi,
                shift=0.0,
                change_time=0,
                reps=3000,
                seed=21,
            ),
        )
        self.check(
            value_c,
            simulate_delays(
                lambda: CusumMonitor(0.5, 1.5, two_sided=False),
                phi=phi,
                shift=0.0,
                change_time=0,
                reps=3000,
                seed=22,
            ),
        )

    def test_oracle_zero_state_delay_with_shift(self) -> None:
        """ORACLE-SIM-DELAY0: shift 1 from the first reading, phi 0.5 and -0.5."""
        for phi, seed in ((0.5, 31), (-0.5, 32)):
            self.check(
                ewma_arl_ar1(0.2, 2.0, phi=phi, shift=1.0, **GRID),
                simulate_delays(
                    lambda: EwmaMonitor(0.2, 2.0),
                    phi=phi,
                    shift=1.0,
                    change_time=0,
                    reps=3000,
                    seed=seed,
                ),
            )
            self.check(
                cusum_arl_ar1(0.5, 2.5, phi=phi, shift=1.0, **GRID),
                simulate_delays(
                    lambda: CusumMonitor(0.5, 2.5, two_sided=False),
                    phi=phi,
                    shift=1.0,
                    change_time=0,
                    reps=3000,
                    seed=seed + 10,
                ),
            )

    def test_oracle_conditional_delay_after_in_control_readings(self) -> None:
        """ORACLE-SIM-CED: shift 1 after 5 readings, conditioned on no signal."""
        for phi, seed in ((0.5, 41), (-0.5, 42)):
            e = simulate_delays(
                lambda: EwmaMonitor(0.2, 2.0),
                phi=phi,
                shift=1.0,
                change_time=5,
                reps=3000,
                seed=seed,
            )
            self.assertGreater(e[2], 2000)
            self.check(
                ewma_delay_ar1(0.2, 2.0, phi=phi, shift=1.0, change_time=5, **GRID), e
            )
            c = simulate_delays(
                lambda: CusumMonitor(0.5, 2.5, two_sided=False),
                phi=phi,
                shift=1.0,
                change_time=5,
                reps=3000,
                seed=seed + 10,
            )
            self.check(
                cusum_delay_ar1(0.5, 2.5, phi=phi, shift=1.0, change_time=5, **GRID), c
            )

    def test_oracle_residual_chart_delay(self) -> None:
        """ORACLE-SIM-RESIDUAL: residual charts, shift 1, phi 0.5 and -0.5."""
        for phi, seed in ((0.5, 51), (-0.5, 52)):
            for tau in (0, 5):
                self.check(
                    ewma_residual_delay(0.2, 2.0, phi=phi, shift=1.0, change_time=tau),
                    simulate_delays(
                        lambda: EwmaMonitor(0.2, 2.0),
                        phi=phi,
                        shift=1.0,
                        change_time=tau,
                        reps=3000,
                        seed=seed + tau,
                        residual=True,
                    ),
                )
                self.check(
                    cusum_residual_delay(0.5, 2.5, phi=phi, shift=1.0, change_time=tau),
                    simulate_delays(
                        lambda: CusumMonitor(0.5, 2.5, two_sided=False),
                        phi=phi,
                        shift=1.0,
                        change_time=tau,
                        reps=3000,
                        seed=seed + tau + 10,
                        residual=True,
                    ),
                )


class TestComparison(unittest.TestCase):
    """Residual and reading charts compared, and argument checks."""

    def test_residual_chart_is_slower_for_positive_autocorrelation(self) -> None:
        """A persistent shift is seen weakly by residuals when phi is positive."""
        reading = ewma_delay_ar1(0.2, 2.0, phi=0.5, shift=1.0, change_time=5, **GRID)
        resid = ewma_residual_delay(0.2, 2.0, phi=0.5, shift=1.0, change_time=5)
        self.assertGreater(resid, reading)
        reading_n = ewma_delay_ar1(0.2, 2.0, phi=-0.5, shift=1.0, change_time=5, **GRID)
        resid_n = ewma_residual_delay(0.2, 2.0, phi=-0.5, shift=1.0, change_time=5)
        self.assertLess(resid_n, reading_n)

    def test_argument_checks(self) -> None:
        """Out-of-range arguments are refused."""
        with self.assertRaises(ValueError):
            ewma_arl_ar1(0.2, 2.0, phi=1.0)
        with self.assertRaises(ValueError):
            ewma_arl_ar1(0.0, 2.0, phi=0.1)
        with self.assertRaises(ValueError):
            cusum_arl_ar1(-0.1, 2.0, phi=0.1)
        with self.assertRaises(ValueError):
            cusum_arl_ar1(0.5, 2.0, phi=0.1, n_z=1)
        with self.assertRaises(ValueError):
            cusum_delay_ar1(0.5, 2.0, phi=0.1, change_time=-1)
        with self.assertRaises(ValueError):
            ewma_residual_delay(0.2, 2.0, phi=0.1, n_states=0)
        with self.assertRaises(ValueError):
            cusum_residual_delay(0.5, 0.0, phi=0.1)


if __name__ == "__main__":
    unittest.main()
