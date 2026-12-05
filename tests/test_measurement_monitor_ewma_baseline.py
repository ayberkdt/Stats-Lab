"""Tests for the EWMA limit that accounts for an estimated baseline.

No fixture of ``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``
covers this chart, so the oracles carry ``ORACLE-`` names and are independent
routes:

* ``ORACLE-CHAIN``: a Brook-Evans chain for readings ``N(a, b^2)`` written in
  this file, which needs no scale-equivariance argument;
* ``ORACLE-SIMPSON``: composite Simpson integration over the baseline mean
  with the normal density, written in this file;
* ``ORACLE-FD``: constants of the rates from finite differences of
  ``ewma_arl`` (Richardson extrapolated);
* ``ORACLE-MC``: seeded draws of the baseline (``Z``, ``W``) or of raw
  baseline readings, a check within its standard error, never an expected
  value.

The known-baseline values are always computed with the same ``n_states`` as
the averaged ones, so the discretization of ``ewma_arl`` cancels.

References:
    [REF-ROBERTS-1959], [REF-BROOK-EVANS-1972]. Equations [EQ-MEAS-QC-084],
    [EQ-MEAS-QC-085], [EQ-MEAS-QC-086].

"""

from __future__ import annotations

import math
import random
import unittest
from statistics import NormalDist

from uncertis.core.random_streams import derive_seed
from uncertis.measurement import (
    BaselineChartStudy,
    EstimatedBaselineLimit,
    EstimatedBaselineRunLength,
    ewma_arl,
    ewma_arl_estimated_baseline,
    ewma_baseline_conditional_arl,
    ewma_estimated_baseline_study,
    ewma_exceedance_probability,
    ewma_limit_estimated_baseline,
    ewma_width_for_arl,
)
from uncertis.numerics.linalg import lu_solve

NORMAL = NormalDist()
LAM = 0.2


def shifted_scaled_chain_arl(
    lam: float, big_l: float, mean: float, sd: float, cells: int
) -> float:
    """Return the run length of an EWMA of readings ``N(mean, sd^2)``.

    The band is ``(-H, H)`` with ``H = L sqrt(lam / (2 - lam))``, cut into an
    odd number of cells represented by their centres, as in the library
    chain, but the readings are not rescaled first.

    References:
        [EQ-MEAS-QC-084]. Brook-Evans chain for ``y' = (1 - lam) y + lam r``
        with ``r ~ N(mean, sd^2)``.

    """
    half = big_l * math.sqrt(lam / (2.0 - lam))
    w = 2.0 * half / cells
    centres = [-half + (j + 0.5) * w for j in range(cells)]

    def cdf(x: float) -> float:
        """Return the distribution function of ``N(mean, sd^2)``.

        References:
            [EQ-MEAS-QC-084]. Evaluates ``erfc`` of the standardized point.

        """
        return 0.5 * math.erfc(-(x - mean) / (sd * math.sqrt(2.0)))

    system = []
    for i, c in enumerate(centres):
        base = (1.0 - lam) * c
        row = []
        for j in range(cells):
            lo = (-half + j * w - base) / lam
            hi = (-half + (j + 1) * w - base) / lam
            row.append((1.0 if i == j else 0.0) - (cdf(hi) - cdf(lo)))
        system.append(tuple(row))
    return float(lu_solve(tuple(system), (1.0,) * cells)[(cells - 1) // 2])


def richardson_second_derivative(func, step: float) -> float:
    """Return ``func''(0)`` of an even function by Richardson extrapolation.

    References:
        [EQ-MEAS-QC-086]. ``2 (f(h) - f(0)) / h^2`` at ``h`` and ``h / 2``
        combined as ``(4 d(h/2) - d(h)) / 3``.

    """

    def d(h: float) -> float:
        """Return the one-sided second difference of an even function.

        References:
            [EQ-MEAS-QC-086]. Evaluates ``2 (f(h) - f(0)) / h^2``.

        """
        return 2.0 * (func(h) - func(0.0)) / (h * h)

    return (4.0 * d(0.5 * step) - d(step)) / 3.0


class TestConditionalRunLength(unittest.TestCase):
    """The equivariance that turns the estimated baseline into a width and a shift."""

    def test_oracle_chain_scaled_readings(self) -> None:
        """ORACLE-CHAIN: ARL of N(a, b^2) readings equals the rescaled library chain."""
        for xbar, s in ((0.0, 1.0), (0.3, 0.9), (-0.5, 1.2), (0.1, 0.7)):
            # readings (x - xbar) / s with x ~ N(0, 1): N(-xbar / s, 1 / s^2)
            direct = shifted_scaled_chain_arl(LAM, 2.7, -xbar / s, 1.0 / s, 41)
            got = ewma_baseline_conditional_arl(
                LAM, 2.7, baseline_offset=xbar, scale_ratio=s, n_states=41
            )
            self.assertAlmostEqual(got, direct, delta=1e-9 * direct)

    def test_known_baseline_is_the_library_run_length(self) -> None:
        """With offset 0 and ratio 1 the conditional run length is ewma_arl."""
        self.assertEqual(
            ewma_baseline_conditional_arl(LAM, 2.7, n_states=61),
            ewma_arl(LAM, 2.7, n_states=61),
        )

    def test_run_length_falls_with_the_offset_and_rises_with_the_scale(self) -> None:
        """A biased baseline mean shortens the run; a larger scale lengthens it."""
        base = ewma_baseline_conditional_arl(LAM, 2.7, n_states=41)
        self.assertLess(
            ewma_baseline_conditional_arl(LAM, 2.7, baseline_offset=0.2, n_states=41),
            base,
        )
        self.assertGreater(
            ewma_baseline_conditional_arl(LAM, 2.7, scale_ratio=1.1, n_states=41), base
        )
        self.assertAlmostEqual(
            ewma_baseline_conditional_arl(LAM, 2.7, baseline_offset=-0.3, n_states=41),
            ewma_baseline_conditional_arl(LAM, 2.7, baseline_offset=0.3, n_states=41),
            delta=1e-9,
        )

    def test_width_for_arl_inverts_the_run_length(self) -> None:
        """The width solves ewma_arl = target, with and without a shift."""
        for shift in (0.0, 0.15):
            width = ewma_width_for_arl(LAM, 200.0, shift=shift, n_states=41)
            self.assertAlmostEqual(
                ewma_arl(LAM, width, shift=shift, n_states=41), 200.0, delta=1e-6
            )

    def test_errors(self) -> None:
        """Invalid inputs are rejected."""
        with self.assertRaises(ValueError):
            ewma_baseline_conditional_arl(LAM, 2.7, scale_ratio=0.0)
        with self.assertRaises(ValueError):
            ewma_baseline_conditional_arl(LAM, 2.7, n_states=40)
        with self.assertRaises(ValueError):
            ewma_width_for_arl(LAM, 1.0)
        with self.assertRaises(ValueError):
            ewma_width_for_arl(0.0, 100.0)


class TestAveragedRunLength(unittest.TestCase):
    """The run length averaged over the estimated baseline."""

    def test_oracle_simpson_mean_only_average(self) -> None:
        """ORACLE-SIMPSON: Gauss-Hermite over Z equals Simpson with the density."""
        m, big_l, cells = 25, 2.86, 21
        got = ewma_arl_estimated_baseline(
            LAM, big_l, m, estimate_scale=False, n_states=cells, n_mean=4
        )
        steps = 400
        top = 9.0
        h = top / steps
        total = 0.0
        for i in range(steps + 1):
            z = i * h
            weight = 1 if i in (0, steps) else (4 if i % 2 else 2)
            dens = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
            value = ewma_arl(LAM, big_l, shift=z / math.sqrt(m), n_states=cells)
            total += weight * dens * value
        simpson = 2.0 * total * h / 3.0
        self.assertAlmostEqual(got.arl, simpson, delta=1e-8 * simpson)
        self.assertAlmostEqual(got.missing_mass, 0.0, delta=1e-15)

    def test_quadrature_orders_agree(self) -> None:
        """The averaged run length does not move with the rule orders."""
        a = ewma_arl_estimated_baseline(
            LAM, 2.4, 40, n_states=21, n_mean=3, n_scale=4, tail=1e-10
        )
        b = ewma_arl_estimated_baseline(
            LAM, 2.4, 40, n_states=21, n_mean=4, n_scale=6, tail=1e-12
        )
        self.assertAlmostEqual(a.arl, b.arl, delta=2e-5 * b.arl)
        self.assertAlmostEqual(a.harmonic_arl, b.harmonic_arl, delta=2e-5 * b.arl)
        self.assertLess(abs(b.missing_mass), 1e-6)
        self.assertIsInstance(b, EstimatedBaselineRunLength)

    def test_oracle_mc_averages_of_the_conditional_run_length(self) -> None:
        """ORACLE-MC: draws of (Z, W) reproduce the mean rate and the exceedance."""
        m, big_l, tau, q, cells = 30, 2.86, 370.0, 0.9, 21
        limit = ewma_limit_estimated_baseline(LAM, m, tau, q, n_states=cells)
        rng = random.Random(derive_seed(5, "mc"))
        n_draw = 1000
        nu = m - 1
        rates = []
        hits = 0
        for _ in range(n_draw):
            z = rng.gauss(0.0, 1.0)
            w = math.sqrt(rng.gammavariate(0.5 * nu, 2.0) / nu)
            rates.append(
                1.0 / ewma_arl(LAM, big_l * w, shift=z / math.sqrt(m), n_states=cells)
            )
            hits += (
                ewma_arl(LAM, limit.width * w, shift=z / math.sqrt(m), n_states=cells)
                >= tau
            )
        mean_rate = sum(rates) / n_draw
        var = sum((r - mean_rate) ** 2 for r in rates) / (n_draw - 1)
        err = math.sqrt(var / n_draw)
        avg = ewma_arl_estimated_baseline(
            LAM, big_l, m, n_states=cells, n_mean=3, n_scale=5
        )
        self.assertLess(abs(1.0 / avg.harmonic_arl - mean_rate), 4.0 * err)
        frac = hits / n_draw
        binom = math.sqrt(q * (1.0 - q) / n_draw)
        self.assertLess(abs(frac - q), 4.0 * binom)

    def test_oracle_mc_whole_procedure_from_raw_baselines(self) -> None:
        """ORACLE-MC: baselines drawn as readings, chart run, against the average."""
        m, big_l, cells = 40, 2.4, 21
        study = ewma_estimated_baseline_study(
            LAM,
            big_l,
            m,
            n_baselines=1200,
            target_arl=110.0,
            n_states=cells,
            seed=3,
        )
        self.assertIsInstance(study, BaselineChartStudy)
        self.assertEqual(study.n_censored, 0)
        avg = ewma_arl_estimated_baseline(
            LAM, big_l, m, n_states=cells, n_mean=3, n_scale=4
        )
        # ewma_arl at 21 cells is within 2 percent of its limit, so add 3 percent
        self.assertLess(
            abs(study.mean_run_length - avg.arl),
            4.0 * study.standard_error + 0.03 * avg.arl,
        )
        prob = ewma_exceedance_probability(LAM, big_l, m, 110.0, n_states=cells)
        self.assertLess(
            abs(study.exceedance_fraction - prob), 4.0 * study.exceedance_standard_error
        )

    def test_estimating_the_baseline_lowers_the_rate_average(self) -> None:
        """A short baseline makes the harmonic run length shorter than the known one."""
        short = ewma_arl_estimated_baseline(
            LAM, 2.4, 20, n_states=21, n_mean=3, n_scale=4
        )
        long = ewma_arl_estimated_baseline(
            LAM, 2.4, 200, n_states=21, n_mean=3, n_scale=4
        )
        self.assertLess(short.harmonic_arl, long.harmonic_arl)
        self.assertLess(long.harmonic_arl, long.known_arl)
        self.assertAlmostEqual(short.known_arl, long.known_arl, delta=1e-12)

    def test_oracle_fd_the_arl_tends_to_the_known_value_at_rate_one_over_m(
        self,
    ) -> None:
        """ORACLE-FD: m (ARL_m - ARL_inf) tends to half the second derivative."""
        cells, big_l = 41, 2.86

        def arl_at(shift: float) -> float:
            """Return the known-baseline run length at a shift.

            References:
                [EQ-MEAS-QC-086]. Evaluates ``ARL(L, delta)``.

            """
            return ewma_arl(LAM, big_l, shift=shift, n_states=cells)

        const = 0.5 * richardson_second_derivative(arl_at, 0.02)
        scaled = []
        for m in (3200, 6400, 12800, 25600):
            r = ewma_arl_estimated_baseline(
                LAM, big_l, m, estimate_scale=False, n_states=cells, n_mean=3
            )
            scaled.append(m * (r.arl - r.known_arl))
        steps = [b - a for a, b in zip(scaled, scaled[1:], strict=False)]
        # c + d / m: successive differences halve
        for first, second in zip(steps, steps[1:], strict=False):
            self.assertAlmostEqual(second / first, 0.5, delta=0.05)
        # the extrapolated constant equals half the second derivative
        extrapolated = scaled[-1] + steps[-1]
        self.assertAlmostEqual(extrapolated, const, delta=0.01 * abs(const))

    def test_errors(self) -> None:
        """Invalid inputs are rejected."""
        with self.assertRaises(ValueError):
            ewma_arl_estimated_baseline(LAM, 2.7, 2)
        with self.assertRaises(ValueError):
            ewma_arl_estimated_baseline(0.0, 2.7, 30)
        with self.assertRaises(ValueError):
            ewma_arl_estimated_baseline(LAM, 2.7, 30, n_mean=0)
        with self.assertRaises(ValueError):
            ewma_arl_estimated_baseline(LAM, 2.7, 30, tail=0.5)
        with self.assertRaises(ValueError):
            ewma_estimated_baseline_study(LAM, 2.7, 30, n_baselines=1)
        with self.assertRaises(ValueError):
            ewma_estimated_baseline_study(LAM, 2.7, 30, target_arl=1.0)


class TestExceedanceLimit(unittest.TestCase):
    """The width that gives the conditional run length a stated chance."""

    def test_known_scale_limit_is_one_root(self) -> None:
        """With the scale known ARL(L, z_q / sqrt(m)) equals the target."""
        tau, q, m, cells = 370.0, 0.9, 50, 41
        limit = ewma_limit_estimated_baseline(
            LAM, m, tau, q, estimate_scale=False, n_states=cells
        )
        z_q = NORMAL.inv_cdf(0.5 * (1.0 + q))
        self.assertAlmostEqual(
            ewma_arl(LAM, limit.width, shift=z_q / math.sqrt(m), n_states=cells),
            tau,
            delta=1e-6,
        )
        self.assertAlmostEqual(
            ewma_arl(LAM, limit.known_width, n_states=cells), tau, delta=1e-6
        )
        prob = ewma_exceedance_probability(
            LAM, limit.width, m, tau, estimate_scale=False, n_states=cells
        )
        self.assertAlmostEqual(prob, q, delta=1e-8)

    def test_scale_estimated_limit_attains_the_probability(self) -> None:
        """The width solves P(CARL >= tau) = q, and a smaller width falls short."""
        tau, q, m, cells = 370.0, 0.9, 30, 21
        limit = ewma_limit_estimated_baseline(LAM, m, tau, q, n_states=cells, n_mean=4)
        prob = ewma_exceedance_probability(
            LAM, limit.width, m, tau, n_states=cells, n_mean=4
        )
        self.assertAlmostEqual(prob, q, delta=1e-8)
        below = ewma_exceedance_probability(
            LAM, limit.width - 0.1, m, tau, n_states=cells, n_mean=4
        )
        above = ewma_exceedance_probability(
            LAM, limit.width + 0.1, m, tau, n_states=cells, n_mean=4
        )
        self.assertLess(below, q)
        self.assertGreater(above, q)
        self.assertIsInstance(limit, EstimatedBaselineLimit)
        self.assertTrue(limit.estimate_scale)

    def test_exceedance_is_zero_below_the_known_width(self) -> None:
        """No baseline reaches the target when the width is below the known one."""
        tau, cells = 200.0, 41
        known = ewma_width_for_arl(LAM, tau, n_states=cells)
        self.assertEqual(
            ewma_exceedance_probability(
                LAM, known - 0.05, 40, tau, estimate_scale=False, n_states=cells
            ),
            0.0,
        )
        at_known = ewma_exceedance_probability(
            LAM, known, 40, tau, estimate_scale=False, n_states=cells
        )
        self.assertLess(at_known, 1e-6)

    def test_limit_exceeds_the_known_width_and_falls_with_m(self) -> None:
        """Both limits lie above L_0 and decrease towards it as the baseline grows."""
        tau, q, cells = 370.0, 0.9, 21
        for scale in (False, True):
            widths = [
                ewma_limit_estimated_baseline(
                    LAM, m, tau, q, estimate_scale=scale, n_states=cells, n_mean=3
                )
                for m in (20, 100, 1000)
            ]
            known = widths[0].known_width
            values = [w.width for w in widths]
            self.assertEqual(values, sorted(values, reverse=True))
            self.assertGreater(values[-1], known)
        # estimating the scale needs the larger width
        a = ewma_limit_estimated_baseline(LAM, 50, tau, q, n_states=cells, n_mean=3)
        b = ewma_limit_estimated_baseline(
            LAM, 50, tau, q, estimate_scale=False, n_states=cells
        )
        self.assertGreater(a.width, b.width)

    def test_oracle_fd_known_scale_limit_tends_to_known_at_rate_one_over_m(
        self,
    ) -> None:
        """ORACLE-FD: m (L_m - L_0) tends to -(z_q^2 / 2) ARL'' / ARL_L."""
        tau, q, cells = 370.0, 0.9, 41
        known = ewma_width_for_arl(LAM, tau, n_states=cells)

        def arl_at(shift: float) -> float:
            """Return the known-baseline run length at a shift.

            References:
                [EQ-MEAS-QC-086]. Evaluates ``ARL(L_0, delta)``.

            """
            return ewma_arl(LAM, known, shift=shift, n_states=cells)

        step = 1e-4
        d_width = (
            ewma_arl(LAM, known + step, n_states=cells)
            - ewma_arl(LAM, known - step, n_states=cells)
        ) / (2.0 * step)
        z_q = NORMAL.inv_cdf(0.5 * (1.0 + q))
        const = -0.5 * z_q**2 * richardson_second_derivative(arl_at, 0.02) / d_width
        scaled = []
        for m in (1600, 6400, 25600):
            lim = ewma_limit_estimated_baseline(
                LAM, m, tau, q, estimate_scale=False, n_states=cells
            )
            scaled.append(m * (lim.width - known))
        steps = [b - a for a, b in zip(scaled, scaled[1:], strict=False)]
        self.assertAlmostEqual(steps[1] / steps[0], 0.25, delta=0.03)
        self.assertAlmostEqual(scaled[-1], const, delta=0.01 * const)

    def test_scale_estimated_limit_tends_to_known_at_rate_one_over_root_m(self) -> None:
        """sqrt(m)(L_m - L_0) tends to L_0 z_q / sqrt(2) with an O(m^-1/2) gap."""
        tau, q, cells = 370.0, 0.9, 21
        known = ewma_width_for_arl(LAM, tau, n_states=cells)
        limit_const = known * NORMAL.inv_cdf(q) / math.sqrt(2.0)
        gaps = []
        remainders = []
        for m in (1600, 6400, 25600):
            lim = ewma_limit_estimated_baseline(
                LAM, m, tau, q, n_states=cells, n_mean=3
            )
            scaled = math.sqrt(m) * (lim.width - known)
            gaps.append(scaled - limit_const)
            remainders.append(gaps[-1] * math.sqrt(m))
        # the scaled gap shrinks to zero, so the rate is exactly m^(-1/2)
        self.assertGreater(gaps[0], gaps[1])
        self.assertGreater(gaps[1], gaps[2])
        self.assertGreater(gaps[2], 0.0)
        # and the remainder times sqrt(m) is roughly constant
        self.assertLess(max(remainders) / min(remainders), 1.25)
        self.assertLess(gaps[-1], 0.04 * limit_const)

    def test_errors(self) -> None:
        """Invalid inputs are rejected."""
        with self.assertRaises(ValueError):
            ewma_limit_estimated_baseline(LAM, 30, 370.0, 1.0)
        with self.assertRaises(ValueError):
            ewma_limit_estimated_baseline(LAM, 30, 1.0, 0.9)
        with self.assertRaises(ValueError):
            ewma_limit_estimated_baseline(LAM, 2, 370.0, 0.9)
        with self.assertRaises(ValueError):
            ewma_exceedance_probability(LAM, 0.0, 30, 370.0)
        with self.assertRaises(ValueError):
            ewma_exceedance_probability(LAM, 2.7, 30, 370.0, n_states=40)


if __name__ == "__main__":
    unittest.main()
