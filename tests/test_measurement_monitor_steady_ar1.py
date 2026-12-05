"""Tests for the steady-state delay and the estimated autocorrelation of charts.

No fixture of ``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``
covers these charts, so the oracles carry ``ORACLE-`` names and are
independent routes: a Brook-Evans cell chain written in this file with its
own power iteration (extrapolated in the cell count), closed forms of the
Shewhart chart, a Simpson solution of the one-dimensional equation, the
conditional expected delay after a long in-control run, and seeded
simulation. Monte Carlo is a check within its standard error, never an
expected value.

References:
    [REF-BROOK-EVANS-1972], [REF-PAGE-1954], [REF-ROBERTS-1959].

"""

from __future__ import annotations

import math
import random
import unittest
from statistics import NormalDist

from uncertis.core.random_streams import derive_seed
from uncertis.measurement import (
    cusum_arl_ar1,
    cusum_delay_ar1,
    cusum_estimated_phi_study,
    cusum_limit_correction,
    cusum_limit_for_arl_ar1,
    cusum_residual_steady_delay,
    cusum_steady_delay_ar1,
    ewma_arl_ar1,
    ewma_delay_ar1,
    ewma_estimated_phi_study,
    ewma_limit_correction,
    ewma_limit_for_arl_ar1,
    ewma_residual_steady_delay,
    ewma_steady_delay_ar1,
    lag_one_estimate_law,
)
from uncertis.numerics.linalg import lu_solve

NORMAL = NormalDist()
GRID = {"n_states": 10, "n_z": 8, "quad": 24, "z_span": 6.0}
STUDY_GRID = {"n_states": 10, "n_z": 8, "quad": 24, "z_span": 4.0}


def chain_matrix(
    kind: str, param: float, limit: float, shift: float, cells: int
) -> list[list[float]]:
    """Return the Brook-Evans transition matrix of independent readings.

    The EWMA statistic lives on ``(-H, H)`` split in equal cells; the CUSUM
    on ``[0, h]`` with a half cell at zero.

    References:
        [EQ-MEAS-QC-012]. Written here so the steady-state route does not
        share code with the module under test.

    """
    if kind == "ewma":
        half = limit * math.sqrt(param / (2.0 - param))
        width = 2.0 * half / cells
        centres = [-half + (i + 0.5) * width for i in range(cells)]
        edges = [(-half + j * width, -half + (j + 1) * width) for j in range(cells)]
        rows = []
        for centre in centres:
            row = []
            for lo, hi in edges:
                a = ((lo - (1.0 - param) * centre) / param) - shift
                b = ((hi - (1.0 - param) * centre) / param) - shift
                row.append(NORMAL.cdf(b) - NORMAL.cdf(a))
            rows.append(row)
        return rows
    width = 2.0 * limit / (2 * cells - 1)
    centres = [i * width for i in range(cells)]
    edges = [(0.0, 0.5 * width)] + [
        ((j - 0.5) * width, (j + 0.5) * width) for j in range(1, cells)
    ]
    rows = []
    for centre in centres:
        row = []
        for index, (lo, hi) in enumerate(edges):
            upper = NORMAL.cdf(hi - centre + param - shift)
            lower = 0.0 if index == 0 else NORMAL.cdf(lo - centre + param - shift)
            row.append(upper - lower)
        rows.append(row)
    return rows


def chain_steady_delay(
    kind: str, param: float, limit: float, shift: float, cells: int
) -> float:
    """Return ``l u / l 1`` for the cell chain, ``l`` the left Perron vector.

    References:
        [EQ-MEAS-QC-060]. The quasi-stationary law is found by power
        iteration on the in-control chain; ``u`` solves ``(I - P_delta) u = 1``.

    """
    p0 = chain_matrix(kind, param, limit, 0.0, cells)
    pd = chain_matrix(kind, param, limit, shift, cells)
    system = tuple(
        tuple((1.0 if i == j else 0.0) - pd[i][j] for j in range(cells))
        for i in range(cells)
    )
    u = lu_solve(system, (1.0,) * cells)
    left = [1.0 / cells] * cells
    for _ in range(100000):
        new = [
            math.fsum(left[i] * p0[i][j] for i in range(cells)) for j in range(cells)
        ]
        total = math.fsum(new)
        new = [v / total for v in new]
        done = max(abs(a - b) for a, b in zip(new, left, strict=True)) < 1e-14
        left = new
        if done:
            break
    return math.fsum(a * b for a, b in zip(left, u, strict=True)) / math.fsum(left)


def richardson_steady(
    kind: str, param: float, limit: float, shift: float, coarse: int, fine: int
) -> float:
    """Return the cell-chain steady delay extrapolated in the cell count.

    References:
        [EQ-MEAS-QC-012]. The error falls like ``1 / N^2``.

    """
    f1 = chain_steady_delay(kind, param, limit, shift, coarse)
    f2 = chain_steady_delay(kind, param, limit, shift, fine)
    return (fine**2 * f2 - coarse**2 * f1) / (fine**2 - coarse**2)


def simpson_nodes(
    low: float, high: float, points: int
) -> tuple[list[float], list[float]]:
    """Return Simpson nodes and weights on ``[low, high]``.

    References:
        [EQ-MEAS-QC-050]. Independent one-dimensional rule.

    """
    h = (high - low) / (points - 1)
    xs = [low + i * h for i in range(points)]
    ws = [
        h / 3.0 * (1 if i in (0, points - 1) else 4 if i % 2 else 2)
        for i in range(points)
    ]
    return xs, ws


def shewhart_steady_delay(
    limit: float, phi: float, shift: float, points: int = 161
) -> float:
    """Return the AR(1) Shewhart steady-state delay by a Simpson solution.

    A reading ``z + shift`` signals when ``|z + shift| >= L``. The
    quasi-stationary left vector of the in-control kernel on ``[-L, L]`` is
    found by power iteration; the remaining run length after the change is
    solved on ``[-L - shift, L - shift]`` and evaluated at the in-control
    nodes by the Nystroem formula.

    References:
        [EQ-MEAS-QC-060]. Independent one-dimensional route (derived here).

    """
    s = math.sqrt(1.0 - phi * phi)

    def kernel(x: float, mean: float) -> float:
        return NORMAL.pdf((x - mean) / s) / s

    xs, ws = simpson_nodes(-limit, limit, points)
    k0 = [
        [ws[j] * kernel(xs[j], phi * xs[i]) for j in range(points)]
        for i in range(points)
    ]
    left = [1.0 / points] * points
    for _ in range(100000):
        new = [
            math.fsum(left[i] * k0[i][j] for i in range(points)) for j in range(points)
        ]
        total = math.fsum(new)
        new = [v / total for v in new]
        done = max(abs(a - b) for a, b in zip(new, left, strict=True)) < 1e-14
        left = new
        if done:
            break
    ys, wy = simpson_nodes(-limit - shift, limit - shift, points)
    system = tuple(
        tuple(
            (1.0 if i == j else 0.0) - wy[j] * kernel(ys[j], phi * ys[i])
            for j in range(points)
        )
        for i in range(points)
    )
    u_nodes = lu_solve(system, (1.0,) * points)
    u_at = [
        1.0
        + math.fsum(wy[j] * kernel(ys[j], phi * x) * u_nodes[j] for j in range(points))
        for x in xs
    ]
    return math.fsum(a * b for a, b in zip(left, u_at, strict=True)) / math.fsum(left)


def ar1_stream(phi: float, rng: random.Random):  # type: ignore[no-untyped-def]
    """Yield a stationary unit-variance AR(1) sequence.

    References:
        [EQ-MEAS-QC-018]. Generator of the AR(1) data.

    """
    innovation = math.sqrt(1.0 - phi * phi)
    z = rng.gauss(0.0, 1.0)
    yield z
    while True:
        z = phi * z + innovation * rng.gauss(0.0, 1.0)
        yield z


def run_chart(
    kind: str, param: float, limit: float, readings, shift_after: int, shift: float
) -> int | None:  # type: ignore[no-untyped-def]
    """Run an EWMA or upper CUSUM on ``readings`` and return the signal time.

    The reading at time ``t`` is shifted by ``shift`` when ``t > shift_after``.
    A signal at time ``t <= shift_after`` is returned as the negative time.

    References:
        [EQ-MEAS-QC-011]. The charts of the monitors, written out here.

    """
    y = 0.0
    big_h = limit * math.sqrt(param / (2.0 - param)) if kind == "ewma" else limit
    for t, z in enumerate(readings, start=1):
        r = z + (shift if t > shift_after else 0.0)
        if kind == "ewma":
            y = (1.0 - param) * y + param * r
            fired = abs(y) >= big_h
        else:
            y = max(0.0, y + r - param)
            fired = y >= big_h
        if fired:
            return t
        if t > 200000:
            raise AssertionError("run did not end")
    return None


def simulated_steady(
    kind: str,
    param: float,
    limit: float,
    *,
    phi: float,
    shift: float,
    tau: int,
    reps: int,
    seed: int,
) -> tuple[float, float, int]:
    """Simulate the delay after ``tau`` in-control readings, given no signal.

    Returns:
        The mean delay, its standard error and the number kept.

    References:
        [EQ-MEAS-QC-060]. Checks the steady-state value at a long ``tau``.

    """
    delays = []
    for i in range(reps):
        rng = random.Random(derive_seed(seed, "steady-ar1", i))
        t = run_chart(kind, param, limit, ar1_stream(phi, rng), tau, shift)
        if t is not None and t > tau:
            delays.append(t - tau)
    n = len(delays)
    mean = math.fsum(delays) / n
    var = math.fsum((d - mean) ** 2 for d in delays) / (n - 1)
    return mean, math.sqrt(var / n), n


class TestSteadyStateDelay(unittest.TestCase):
    """The steady-state delay against independent routes."""

    def test_oracle_limit_of_conditional_delay_after_long_run(self) -> None:
        """ORACLE-STEADY-CED: equals ``CED(tau)`` at ``tau = 150`` on one grid."""
        for phi in (0.5, -0.4):
            ours = ewma_steady_delay_ar1(0.2, 2.7, phi=phi, shift=1.0, **GRID)
            ref = ewma_delay_ar1(0.2, 2.7, phi=phi, shift=1.0, change_time=150, **GRID)
            self.assertAlmostEqual(ours / ref, 1.0, delta=1e-9, msg=f"{ours} {ref}")
        ours_c = cusum_steady_delay_ar1(0.5, 3.0, phi=0.5, shift=1.0, **GRID)
        ref_c = cusum_delay_ar1(0.5, 3.0, phi=0.5, shift=1.0, change_time=150, **GRID)
        self.assertAlmostEqual(ours_c / ref_c, 1.0, delta=1e-9, msg=f"{ours_c} {ref_c}")

    def test_oracle_phi_zero_matches_extrapolated_cell_chain(self) -> None:
        """ORACLE-STEADY-BE: phi = 0 equals the extrapolated Brook-Evans route."""
        grid = {"n_states": 12, "n_z": 10, "quad": 48, "z_span": 6.0}
        for shift in (1.0, 2.0):
            ours = ewma_steady_delay_ar1(0.2, 2.7, phi=0.0, shift=shift, **grid)
            ref = richardson_steady("ewma", 0.2, 2.7, shift, 60, 120)
            self.assertAlmostEqual(ours / ref, 1.0, delta=5e-4, msg=f"{ours} {ref}")
        ours_c = cusum_steady_delay_ar1(0.5, 3.0, phi=0.0, shift=1.0, **grid)
        ref_c = richardson_steady("cusum", 0.5, 3.0, 1.0, 60, 120)
        self.assertAlmostEqual(ours_c / ref_c, 1.0, delta=5e-4, msg=f"{ours_c} {ref_c}")

    def test_oracle_residual_chart_at_phi_zero_is_independent_steady_delay(
        self,
    ) -> None:
        """ORACLE-STEADY-RESIDUAL-BE: the residual chart at phi = 0 is the iid chart."""
        ref = richardson_steady("ewma", 0.2, 2.7, 1.0, 60, 120)
        ours = ewma_residual_steady_delay(0.2, 2.7, phi=0.0, shift=1.0)
        self.assertAlmostEqual(ours / ref, 1.0, delta=5e-4, msg=f"{ours} {ref}")
        ref_c = richardson_steady("cusum", 0.5, 3.0, 1.0, 60, 120)
        ours_c = cusum_residual_steady_delay(0.5, 3.0, phi=0.0, shift=1.0)
        self.assertAlmostEqual(ours_c / ref_c, 1.0, delta=5e-4, msg=f"{ours_c} {ref_c}")

    def test_oracle_shewhart_closed_form(self) -> None:
        """ORACLE-STEADY-SHEWHART: lambda = 1, phi = 0 gives 1 / P(signal)."""
        limit = 2.0
        for shift in (0.7, 1.5):
            tail = NORMAL.cdf(-limit - shift) + 1.0 - NORMAL.cdf(limit - shift)
            ours = ewma_steady_delay_ar1(1.0, limit, phi=0.0, shift=shift, **GRID)
            self.assertAlmostEqual(ours * tail, 1.0, delta=1e-8)

    def test_oracle_shewhart_simpson_under_autocorrelation(self) -> None:
        """ORACLE-STEADY-SIMPSON: lambda = 1 against a Simpson solution."""
        # The shifted reading ``z + 0.7`` stays in control for ``z`` down to
        # ``-L - 0.7``, so the noise range must reach ``L + shift``.
        grid = {"n_states": 10, "n_z": 14, "quad": 32, "z_span": 3.0}
        for phi, shift in ((0.5, 0.7), (-0.4, 0.7), (0.5, 0.0)):
            ref = shewhart_steady_delay(2.0, phi, shift)
            ours = ewma_steady_delay_ar1(1.0, 2.0, phi=phi, shift=shift, **grid)
            self.assertAlmostEqual(ours / ref, 1.0, delta=1e-6, msg=f"{ours} {ref}")

    def test_oracle_residual_shewhart_closed_form(self) -> None:
        """ORACLE-STEADY-RESIDUAL-SHEWHART: ``1 + (1 - p_a) / p_b`` for lambda = 1."""
        limit = 2.0
        for phi in (0.6, -0.3):
            s = math.sqrt(1.0 - phi * phi)
            a, b = 1.0 / s, (1.0 - phi) / s
            p_a = NORMAL.cdf(-limit - a) + 1.0 - NORMAL.cdf(limit - a)
            p_b = NORMAL.cdf(-limit - b) + 1.0 - NORMAL.cdf(limit - b)
            ours = ewma_residual_steady_delay(1.0, limit, phi=phi, shift=1.0)
            self.assertAlmostEqual(ours, 1.0 + (1.0 - p_a) / p_b, delta=1e-8)

    def test_oracle_steady_delay_with_autocorrelation_ordering(self) -> None:
        """ORACLE-STEADY-ORDER: a persistent shift is seen sooner as phi falls."""
        values = [
            ewma_steady_delay_ar1(0.2, 2.7, phi=p, shift=1.0, **GRID)
            for p in (-0.5, 0.0, 0.5)
        ]
        self.assertLess(values[0], values[1])
        self.assertLess(values[1], values[2])

    def test_oracle_seeded_simulation_after_long_run(self) -> None:
        """ORACLE-STEADY-SIM: simulated delay after 40 in-control readings."""
        cases = (
            ("ewma", 0.2, 2.7, 0.5, 1.0, ewma_steady_delay_ar1),
            ("cusum", 0.5, 3.0, -0.5, 1.0, cusum_steady_delay_ar1),
        )
        for i, (kind, param, limit, phi, shift, fn) in enumerate(cases):
            grid = {"n_states": 12, "n_z": 10, "quad": 32, "z_span": 6.0}
            ours = fn(param, limit, phi=phi, shift=shift, **grid)
            mean, mcse, kept = simulated_steady(
                kind,
                param,
                limit,
                phi=phi,
                shift=shift,
                tau=40,
                reps=14000,
                seed=20260301 + i,
            )
            self.assertGreater(kept, 3000)
            self.assertLess(
                abs(ours - mean),
                4.0 * mcse + 0.01 * ours,
                msg=f"{kind}: grid {ours} sim {mean} mcse {mcse} kept {kept}",
            )

    def test_validation(self) -> None:
        """Out-of-range arguments are rejected."""
        with self.assertRaises(ValueError):
            ewma_steady_delay_ar1(0.2, 2.7, phi=1.0)
        with self.assertRaises(ValueError):
            ewma_steady_delay_ar1(0.2, 2.7, phi=0.3, tol=0.0)
        with self.assertRaises(ValueError):
            cusum_steady_delay_ar1(0.5, 3.0, phi=0.3, max_iter=0)
        with self.assertRaises(ValueError):
            ewma_steady_delay_ar1(0.2, 2.7, phi=0.3, max_iter=2, **GRID)
        with self.assertRaises(ValueError):
            cusum_residual_steady_delay(0.5, -1.0, phi=0.3)


def mean_sd(values: list[float]) -> tuple[float, float]:
    """Return the sample mean and standard deviation.

    References:
        [EQ-MEAS-QC-018]. Monte Carlo summary.

    """
    n = len(values)
    mean = math.fsum(values) / n
    return mean, math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (n - 1))


def sample_lag_one(x: list[float]) -> float:
    """Return the sample lag-one autocorrelation with the mean removed.

    References:
        [EQ-MEAS-QC-061]. The estimator the Phase I record gives.

    """
    n = len(x)
    xbar = math.fsum(x) / n
    num = math.fsum((x[t] - xbar) * (x[t + 1] - xbar) for t in range(n - 1))
    den = math.fsum((v - xbar) ** 2 for v in x)
    return num / den


def lagrange(xs: list[float], ys: list[float], at: float) -> float:
    """Evaluate the interpolating polynomial through ``(xs, ys)`` at a point.

    References:
        [EQ-MEAS-QC-062]. Interpolates the designed limit in the estimate so
        that a simulation can use a limit per replicate.

    """
    total = 0.0
    for i, (xi, yi) in enumerate(zip(xs, ys, strict=True)):
        w = 1.0
        for j, xj in enumerate(xs):
            if j != i:
                w *= (at - xj) / (xi - xj)
        total += w * yi
    return total


def simulated_marginal_run_length(
    kind: str,
    param: float,
    study_nodes: list[float],
    limits: list[float],
    *,
    phi: float,
    mean: float,
    sd: float,
    reps: int,
    seed: int,
) -> tuple[float, float]:
    """Simulate the run length with the limit drawn from the estimate's law.

    Each replicate draws ``phi_hat`` from the normal law, takes the limit by
    polynomial interpolation of the designed limits, and runs the chart on
    fresh AR(1) data at the true ``phi``.

    References:
        [EQ-MEAS-QC-062]. Independent of the quadrature and of the integral
        equation.

    """
    runs = []
    for i in range(reps):
        rng = random.Random(derive_seed(seed, "estimated-phi", i))
        phi_hat = rng.gauss(mean, sd)
        limit = lagrange(study_nodes, limits, phi_hat)
        t = run_chart(kind, param, limit, ar1_stream(phi, rng), 10**9, 0.0)
        assert t is not None
        runs.append(float(t))
    m, s = mean_sd(runs)
    return m, s / math.sqrt(reps)


class TestEstimatedAutocorrelation(unittest.TestCase):
    """Limits designed with an estimated autocorrelation."""

    PHI = 0.4
    TARGET = 100.0

    @classmethod
    def setUpClass(cls) -> None:
        """Compute the studies several tests share (one design pass each)."""
        base = {"target_arl": cls.TARGET, "phi": cls.PHI, "n_readings": 100}
        cls.base = base
        cls.ewma = ewma_estimated_phi_study(0.2, n_law=9, **base, **STUDY_GRID)
        cls.cusum = cusum_estimated_phi_study(0.5, n_law=9, **base, **STUDY_GRID)
        cls.ewma_c = ewma_limit_correction(0.2, n_law=5, **base, **STUDY_GRID)

    def test_oracle_law_of_the_estimate(self) -> None:
        """ORACLE-LAW: mean ``phi + bias`` and variance ``(1 - phi^2) / n``."""
        mean, sd = lag_one_estimate_law(0.5, 200, bias=-0.01)
        self.assertAlmostEqual(mean, 0.49, delta=1e-15)
        self.assertAlmostEqual(sd, math.sqrt(0.75 / 200), delta=1e-15)
        with self.assertRaises(ValueError):
            lag_one_estimate_law(0.5, 2)

    def test_oracle_law_against_replicated_estimator(self) -> None:
        """ORACLE-LAW-SIM: the sample lag-one autocorrelation of 200 readings."""
        phi, n, reps = 0.4, 200, 3000
        estimates = []
        for i in range(reps):
            rng = random.Random(derive_seed(20260302, "r1", i))
            stream = ar1_stream(phi, rng)
            estimates.append(sample_lag_one([next(stream) for _ in range(n)]))
        mean, sd = mean_sd(estimates)
        law_mean, law_sd = lag_one_estimate_law(phi, n)
        mcse_mean = sd / math.sqrt(reps)
        # The estimator is biased downward by about (1 + 4 phi) / n, a
        # classical size that was not read here; the check only requires the
        # bias to be within that order and the spread within 5 percent.
        self.assertLess(abs(mean - law_mean), 4.0 * mcse_mean + 3.0 * (1 + 4 * phi) / n)
        self.assertLess(mean, law_mean + 2.0 * mcse_mean)
        self.assertAlmostEqual(sd / law_sd, 1.0, delta=0.05, msg=f"{sd} {law_sd}")

    def test_oracle_design_round_trip(self) -> None:
        """ORACLE-DESIGN: the designed limit reproduces the target run length."""
        for phi in (0.0, 0.4):
            width = ewma_limit_for_arl_ar1(0.2, 100.0, phi=phi, **STUDY_GRID)
            arl = ewma_arl_ar1(0.2, width, phi=phi, **STUDY_GRID)
            self.assertAlmostEqual(arl / 100.0, 1.0, delta=1e-8)
            h = cusum_limit_for_arl_ar1(0.5, 100.0, phi=phi, **STUDY_GRID)
            arl_c = cusum_arl_ar1(0.5, h, phi=phi, **STUDY_GRID)
            self.assertAlmostEqual(arl_c / 100.0, 1.0, delta=1e-8)
        # lambda = 1 has a closed form: L = Phi^{-1}(1 - 1 / (2 ARL)).
        for target in (50.0, 370.0):
            width = ewma_limit_for_arl_ar1(
                1.0, target, phi=0.0, n_states=8, n_z=4, quad=24, z_span=6.0
            )
            self.assertAlmostEqual(
                width / NORMAL.inv_cdf(1.0 - 0.5 / target), 1.0, delta=1e-7
            )

    def test_oracle_larger_estimate_gives_wider_limit(self) -> None:
        """ORACLE-MONOTONE: width and realized run length increase with phi_hat."""
        for study in (self.ewma, self.cusum):
            self.assertEqual(sorted(study.limits), list(study.limits))
            self.assertEqual(sorted(study.arls), list(study.arls))
            self.assertAlmostEqual(math.fsum(study.weights), 1.0, delta=1e-12)
        # Positive Jensen gap: the mean run length exceeds the target while the
        # median estimate gives the target exactly.
        self.assertGreater(self.ewma.mean_arl, self.TARGET)
        self.assertGreater(self.ewma.std_arl, 0.0)

    def test_oracle_long_record_recovers_the_target(self) -> None:
        """ORACLE-LONG-RECORD: n -> infinity gives the target run length."""
        study = ewma_estimated_phi_study(
            0.2,
            target_arl=100.0,
            phi=self.PHI,
            n_readings=10**9,
            n_law=3,
            levels=(0.5,),
            **STUDY_GRID,
        )
        self.assertAlmostEqual(study.mean_arl / 100.0, 1.0, delta=1e-6)
        self.assertAlmostEqual(study.mean_rate * 100.0, 1.0, delta=1e-6)
        self.assertLess(study.std_arl / 100.0, 1e-3)

    def test_oracle_median_of_the_run_length_is_the_target(self) -> None:
        """ORACLE-MEDIAN: with no bias the median estimate gives the target."""
        for study in (self.ewma, self.cusum):
            self.assertAlmostEqual(study.quantile_arls[1] / 100.0, 1.0, delta=1e-8)
            self.assertLess(study.quantile_arls[0], 100.0)
            self.assertGreater(study.quantile_arls[2], 100.0)
            self.assertEqual(study.quantile_levels, (0.05, 0.5, 0.95))

    def test_oracle_quadrature_converges_in_the_law_nodes(self) -> None:
        """ORACLE-LAW-NODES: the mean run length is stable in the node count."""
        coarse = ewma_estimated_phi_study(
            0.2, n_law=5, levels=(0.5,), **self.base, **STUDY_GRID
        )
        self.assertAlmostEqual(coarse.mean_arl / self.ewma.mean_arl, 1.0, delta=1e-3)
        self.assertAlmostEqual(coarse.mean_rate / self.ewma.mean_rate, 1.0, delta=1e-4)

    def test_oracle_seeded_simulation_of_the_marginal_run_length(self) -> None:
        """ORACLE-ESTIMATED-SIM: EWMA and CUSUM, limit drawn from the law."""
        mean, sd = lag_one_estimate_law(self.PHI, 100)
        for kind, param, study in (
            ("ewma", 0.2, self.ewma),
            ("cusum", 0.5, self.cusum),
        ):
            sim, mcse = simulated_marginal_run_length(
                kind,
                param,
                list(study.phi_hat),
                list(study.limits),
                phi=self.PHI,
                mean=mean,
                sd=sd,
                reps=4000,
                seed=20260303,
            )
            self.assertLess(
                abs(study.mean_arl - sim),
                4.0 * mcse + 0.01 * study.mean_arl,
                msg=f"{kind}: quadrature {study.mean_arl} sim {sim} mcse {mcse}",
            )

    def test_oracle_correction_meets_the_target_in_expectation(self) -> None:
        """ORACLE-CORRECTION: the corrected study has the target mean run length."""
        base = self.base
        study = ewma_estimated_phi_study(
            0.2, n_law=5, correction=self.ewma_c, levels=(0.5,), **base, **STUDY_GRID
        )
        self.assertAlmostEqual(study.mean_arl / 100.0, 1.0, delta=1e-7)
        self.assertLess(self.ewma_c, 0.0)
        rate_c = ewma_limit_correction(
            0.2, criterion="rate", n_law=5, **base, **STUDY_GRID
        )
        rate_study = ewma_estimated_phi_study(
            0.2, n_law=5, correction=rate_c, levels=(0.5,), **base, **STUDY_GRID
        )
        self.assertAlmostEqual(rate_study.mean_rate * 100.0, 1.0, delta=1e-7)
        cusum_c = cusum_limit_correction(0.5, n_law=5, **base, **STUDY_GRID)
        cusum_study = cusum_estimated_phi_study(
            0.5, n_law=5, correction=cusum_c, levels=(0.5,), **base, **STUDY_GRID
        )
        self.assertAlmostEqual(cusum_study.mean_arl / 100.0, 1.0, delta=1e-7)
        self.assertLess(cusum_c, 0.0)
        # The rate criterion needs a wider limit than the run-length one.
        self.assertGreater(rate_c, self.ewma_c)

    def test_oracle_corrected_simulation_meets_the_target(self) -> None:
        """ORACLE-CORRECTED-SIM: simulated mean run length of the corrected EWMA."""
        study = ewma_estimated_phi_study(
            0.2,
            n_law=9,
            correction=self.ewma_c,
            levels=(0.5,),
            **self.base,
            **STUDY_GRID,
        )
        mean, sd = lag_one_estimate_law(self.PHI, 100)
        sim, mcse = simulated_marginal_run_length(
            "ewma",
            0.2,
            list(study.phi_hat),
            list(study.limits),
            phi=self.PHI,
            mean=mean,
            sd=sd,
            reps=4000,
            seed=20260304,
        )
        self.assertLess(
            abs(sim - 100.0), 4.0 * mcse + 1.0, msg=f"{sim} {mcse} {self.ewma_c}"
        )

    def test_oracle_end_to_end_with_the_sample_estimator(self) -> None:
        """ORACLE-END-TO-END: Phase I records, the sample r1, then a chart run.

        The normal law is an approximation of the estimator, so the check
        allows four standard errors plus five percent.
        """
        n, reps = 200, 3000
        study = ewma_estimated_phi_study(
            0.2,
            target_arl=100.0,
            phi=self.PHI,
            n_readings=n,
            n_law=9,
            levels=(0.5,),
            **STUDY_GRID,
        )
        nodes, limits = list(study.phi_hat), list(study.limits)
        runs = []
        for i in range(reps):
            rng = random.Random(derive_seed(20260305, "end-to-end", i))
            record = ar1_stream(self.PHI, rng)
            r1 = sample_lag_one([next(record) for _ in range(n)])
            r1 = min(max(r1, nodes[0]), nodes[-1])
            limit = lagrange(nodes, limits, r1)
            t = run_chart("ewma", 0.2, limit, ar1_stream(self.PHI, rng), 10**9, 0.0)
            assert t is not None
            runs.append(float(t))
        sim, sd = mean_sd(runs)
        mcse = sd / math.sqrt(reps)
        self.assertLess(
            abs(sim - study.mean_arl),
            4.0 * mcse + 0.05 * study.mean_arl,
            msg=f"quadrature {study.mean_arl} sim {sim} mcse {mcse}",
        )
        # The replicated estimator has mean 0.3864 (ORACLE-LAW-SIM, 3000
        # records), a downward bias of 0.0136; with that bias in the law the
        # quadrature agrees with the simulation within four standard errors
        # plus one percent.
        biased = ewma_estimated_phi_study(
            0.2,
            target_arl=100.0,
            phi=self.PHI,
            n_readings=n,
            bias=-0.0136,
            n_law=9,
            levels=(0.5,),
            **STUDY_GRID,
        )
        self.assertLess(
            abs(sim - biased.mean_arl),
            4.0 * mcse + 0.01 * biased.mean_arl,
            msg=f"biased quadrature {biased.mean_arl} sim {sim} mcse {mcse}",
        )

    def test_validation(self) -> None:
        """Out-of-range arguments are rejected."""
        with self.assertRaises(ValueError):
            ewma_limit_for_arl_ar1(0.2, 1.0, phi=0.3)
        with self.assertRaises(ValueError):
            ewma_limit_for_arl_ar1(0.2, 1e30, phi=0.3, **STUDY_GRID)
        with self.assertRaises(ValueError):
            ewma_estimated_phi_study(
                0.2, target_arl=100.0, phi=0.3, n_readings=2, **STUDY_GRID
            )
        with self.assertRaises(ValueError):
            ewma_estimated_phi_study(
                0.2, target_arl=100.0, phi=0.9, n_readings=5, **STUDY_GRID
            )
        with self.assertRaises(ValueError):
            ewma_estimated_phi_study(
                0.2,
                target_arl=100.0,
                phi=0.3,
                n_readings=50,
                levels=(1.5,),
                **STUDY_GRID,
            )
        with self.assertRaises(ValueError):
            ewma_limit_correction(
                0.2,
                target_arl=100.0,
                phi=0.3,
                n_readings=50,
                criterion="median",
                **STUDY_GRID,
            )
        with self.assertRaises(ValueError):
            cusum_limit_for_arl_ar1(-0.5, 100.0, phi=0.3)


if __name__ == "__main__":
    unittest.main()
