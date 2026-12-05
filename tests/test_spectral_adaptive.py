"""Tests for the Thomson adaptive weighting of the multitaper spectral estimate.

The oracle FX-10-PSD-WHITE (one-sided level ``2 sigma^2 / fs`` of white noise)
comes from the measurement roadmap. Every other expected number is a formula
recomputed here by a different route (a direct transform and an independent
iteration, a double sum over the taper and the autocovariance, the exact
integral of an AR spectrum, ``timeseries.arma_autocovariance``) or a seeded
simulation compared only within a few Monte Carlo standard errors.

References:
    [EQ-MEAS-SIG-019], [EQ-MEAS-SIG-090], [EQ-MEAS-SIG-091],
    [EQ-MEAS-SIG-092], [REF-THOMSON-1982].

"""

from __future__ import annotations

import cmath
import math
import random
import unittest

from uncertis.measurement import (
    adaptive_combine,
    adaptive_multitaper_psd,
    adaptive_weight_squares,
    ar_autocovariance,
    ar_spectrum,
    eigenspectrum_expectation,
    slepian_multitaper_psd,
    slepian_tapers,
)
from uncertis.stats.timeseries import arma_autocovariance

N = 128
BASIS = slepian_tapers(N, 4.0)
LAM = BASIS.eigenvalues
AR1 = (0.9,)
AR2 = (0.75, -0.5)
AR2_PEAK = (1.8, -0.95)


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


def simulate_ar(phi: tuple[float, ...], rng: random.Random, burn: int) -> list[float]:
    """Return ``N`` samples of an AR process with unit innovations.

    Args:
        phi: AR coefficients.
        rng: Seeded generator.
        burn: Burn-in length.

    Returns:
        The last ``N`` of ``N + burn`` samples.

    References:
        [EQ-MEAS-SIG-092]. No mathematical equation is evaluated.

    """
    x = [0.0] * len(phi)
    for _ in range(N + burn):
        x.append(sum(c * x[-1 - j] for j, c in enumerate(phi)) + rng.gauss(0.0, 1.0))
    return x[-N:]


def fixed_point(y: list[float], lam: tuple[float, ...], sigma2: float) -> float:
    """Return the Thomson fixed point by plain iteration with its own formulas.

    Args:
        y: Eigenspectra at one frequency.
        lam: Concentration eigenvalues.
        sigma2: Process variance.

    Returns:
        The converged ``S`` after at most 500 iterations to ``1e-15``.

    References:
        [EQ-MEAS-SIG-090]. No mathematical equation is evaluated.

    """
    s = 0.5 * (y[0] + y[1])
    for _ in range(500):
        d2 = [lk * s * s / (lk * s + (1.0 - lk) * sigma2) ** 2 for lk in lam]
        new = sum(a * b for a, b in zip(d2, y, strict=True)) / sum(d2)
        if abs(new - s) <= 1e-15 * new:
            return new
        s = new
    return s


def moments(values: list[float]) -> tuple[float, float, float, float]:
    """Return mean, standard error of the mean, variance and its standard error.

    Args:
        values: A sample.

    Returns:
        ``(mean, se_mean, variance, se_variance)`` with the standard error of
        the variance from the fourth central moment.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    n = len(values)
    m = math.fsum(values) / n
    v = math.fsum((a - m) ** 2 for a in values) / (n - 1)
    m4 = math.fsum((a - m) ** 4 for a in values) / n
    return m, math.sqrt(v / n), v, math.sqrt(max(m4 - v * v, 0.0) / n)


class WeightTests(unittest.TestCase):
    """The weights and the fixed point of one frequency."""

    def test_white_level_gives_eigenvalue_weights(self) -> None:
        """At ``S = sigma^2`` the squared weights are the eigenvalues."""
        d2 = adaptive_weight_squares(LAM, 0.09, 0.09)
        for got, want in zip(d2, LAM, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-15)
        self.assertEqual(adaptive_weight_squares(LAM, 0.0, 0.5), (0.0,) * len(LAM))

    def test_unit_eigenvalues_give_equal_weights(self) -> None:
        """For ``lambda_k = 1`` the weights are equal whatever the level."""
        d2 = adaptive_weight_squares((1.0, 1.0, 1.0), 3.0, 0.7)
        self.assertEqual(d2, (1.0, 1.0, 1.0))
        res = adaptive_combine((1.0, 2.0, 6.0), (1.0, 1.0, 1.0), 0.7)
        self.assertAlmostEqual(res.estimate, 3.0, delta=1e-12)
        self.assertAlmostEqual(res.dof, 6.0, delta=1e-12)

    def test_converged_white_weights_are_the_eigenvalue_average(self) -> None:
        """If the eigenvalue average equals ``sigma^2`` it is the fixed point."""
        sigma2 = 0.09
        y = [sigma2 * (1.0 + 0.3 * math.cos(k)) for k in range(len(LAM))]
        scale = math.fsum(lk * v for lk, v in zip(LAM, y, strict=True)) / math.fsum(LAM)
        y = [v * sigma2 / scale for v in y]
        res = adaptive_combine(y, LAM, sigma2)
        self.assertTrue(res.converged)
        self.assertAlmostEqual(res.estimate, sigma2, delta=1e-12 * sigma2)
        total = math.fsum(LAM)
        for got, lk in zip(res.weights, LAM, strict=True):
            self.assertAlmostEqual(got, lk / total, delta=1e-12)

    def test_fx_10_psd_white_population_level(self) -> None:
        """FX-10-PSD-WHITE: white noise (sigma 0.3, fs 100) has level 0.0018."""
        sigma, fs = 0.3, 100.0
        gamma = [sigma**2] + [0.0] * (N - 1)
        y = [eigenspectrum_expectation(gamma, v, 0.2) for v in BASIS.tapers]
        for value in y:
            self.assertAlmostEqual(value, sigma**2, delta=1e-12)
        res = adaptive_combine(y, LAM, sigma**2)
        density = 2.0 * res.estimate / fs
        self.assertLessEqual(abs(density - 0.0018), half_unit("0.0018"))
        self.assertAlmostEqual(density, 0.0018, delta=1e-15)
        total = math.fsum(LAM)
        for got, lk in zip(res.weights, LAM, strict=True):
            self.assertAlmostEqual(got, lk / total, delta=1e-12)

    def test_refusals(self) -> None:
        """Invalid eigenvalues, lengths, tolerances and options are refused."""
        with self.assertRaises(ValueError):
            adaptive_weight_squares((), 1.0, 1.0)
        with self.assertRaises(ValueError):
            adaptive_weight_squares((1.2,), 1.0, 1.0)
        with self.assertRaises(ValueError):
            adaptive_weight_squares((0.5,), -1.0, 1.0)
        with self.assertRaises(ValueError):
            adaptive_combine((1.0, 2.0), (0.9,), 1.0)
        with self.assertRaises(ValueError):
            adaptive_combine((1.0, -2.0), (0.9, 0.8), 1.0)
        with self.assertRaises(ValueError):
            adaptive_combine((1.0, 2.0), (0.9, 0.8), 1.0, tol=0.0)
        with self.assertRaises(ValueError):
            adaptive_combine((1.0, 2.0), (0.9, 0.8), 1.0, max_iter=0)
        with self.assertRaises(ValueError):
            adaptive_multitaper_psd([1.0, 1.0, 1.0, 1.0], 1.0, nw=1.5)
        with self.assertRaises(ValueError):
            adaptive_multitaper_psd([0.5] * 16, 1.0, nw=2.0, detrend="linear")
        with self.assertRaises(ValueError):
            adaptive_multitaper_psd([0.5] * 16, 1.0, nw=2.0)  # zero variance
        with self.assertRaises(ValueError):
            adaptive_multitaper_psd([0.5] * N, 1.0, tapers=slepian_tapers(64, 3.0))
        with self.assertRaises(ValueError):
            ar_autocovariance((), 1.0, 3)
        with self.assertRaises(ValueError):
            eigenspectrum_expectation((1.0, 0.5), BASIS.tapers[0], 0.1)


class RecordTests(unittest.TestCase):
    """The estimate of a simulated record."""

    def test_fixed_point_and_dof_of_every_bin(self) -> None:
        """Each bin satisfies the fixed-point equation and the dof formula."""
        rng = random.Random(7)
        x = [rng.gauss(0.0, 1.0) for _ in range(64)]
        basis = slepian_tapers(64, 3.0)
        res = adaptive_multitaper_psd(x, 2.0, tapers=basis)
        self.assertTrue(res.converged)
        sigma2 = math.fsum((v - math.fsum(x) / 64) ** 2 for v in x) / 64
        self.assertAlmostEqual(res.variance, sigma2, delta=1e-14)
        n_k = len(basis.tapers)
        for i, s in enumerate(res.per_sample):
            y = [res.eigenspectra[k][i] for k in range(n_k)]
            d2 = [
                lk * s * s / (lk * s + (1.0 - lk) * sigma2) ** 2
                for lk in basis.eigenvalues
            ]
            self.assertAlmostEqual(
                s,
                sum(a * b for a, b in zip(d2, y, strict=True)) / sum(d2),
                delta=1e-10 * s,
            )
            w = [res.weights[k][i] for k in range(n_k)]
            self.assertAlmostEqual(sum(w), 1.0, delta=1e-13)
            interior = 1 <= i <= 31
            nu = 2.0 * sum(d2) ** 2 / sum(a * a for a in d2)
            self.assertAlmostEqual(
                res.dof[i], nu if interior else 0.5 * nu, delta=1e-9 * nu
            )
            self.assertLessEqual(res.dof[i], 2.0 * n_k + 1e-9)

    def test_dense_iteration_with_a_direct_transform(self) -> None:
        """A plain iteration on direct-sum eigenspectra gives the same estimate."""
        rng = random.Random(11)
        n = 32
        x = [rng.gauss(0.0, 1.0) for _ in range(n)]
        mean = sum(x) / n
        x = [v - mean for v in x]
        basis = slepian_tapers(n, 3.0)
        sigma2 = sum(v * v for v in x) / n
        res = adaptive_multitaper_psd(x, 1.0, tapers=basis)
        for i in range(n // 2 + 1):
            y = []
            for taper in basis.tapers:
                z = sum(
                    taper[m] * x[m] * cmath.exp(-2j * math.pi * i * m / n)
                    for m in range(n)
                )
                y.append(abs(z) ** 2)
            want = fixed_point(y, basis.eigenvalues, sigma2)
            self.assertAlmostEqual(res.per_sample[i], want, delta=1e-9 * want)

    def test_eigenspectra_equal_the_existing_multitaper(self) -> None:
        """Eigenvalue-weighting the stored eigenspectra gives the existing density."""
        rng = random.Random(3)
        x = [rng.gauss(0.0, 0.3) for _ in range(N)]
        ours = adaptive_multitaper_psd(x, 100.0, tapers=BASIS)
        theirs = slepian_multitaper_psd(x, 100.0, weights="eigenvalue", tapers=BASIS)
        total = math.fsum(LAM)
        last_interior = (N - 1) // 2
        for i, want in enumerate(theirs.density):
            avg = (
                math.fsum(lk * ours.eigenspectra[k][i] for k, lk in enumerate(LAM))
                / total
            )
            scale = 2.0 if 1 <= i <= last_interior else 1.0
            self.assertAlmostEqual(scale * avg / 100.0, want, delta=1e-12 * want)
        # the adaptive estimate itself is a different, nearby average
        self.assertEqual(ours.frequencies, theirs.frequencies)
        ratio = math.fsum(ours.density) / math.fsum(theirs.density)
        self.assertAlmostEqual(ratio, 1.0, delta=0.1)

    def test_fx_10_psd_white_simulation(self) -> None:
        """FX-10-PSD-WHITE: simulated white noise has the level and the dof label."""
        sigma, fs, n, records = 0.3, 100.0, 256, 100
        basis = slepian_tapers(n, 4.0)
        rng = random.Random(20261203)
        levels = []
        per_bin: dict[int, list[float]] = {40: [], 80: [], 120: []}
        dofs = []
        for _ in range(records):
            x = [rng.gauss(0.0, sigma) for _ in range(n)]
            res = adaptive_multitaper_psd(x, fs, tapers=basis)
            interior = res.density[1 : (n - 1) // 2 + 1]
            levels.append(math.fsum(interior) / len(interior))
            for b in per_bin:
                per_bin[b].append(res.density[b])
            dofs.append(res.dof[80])
        mean, se, _, _ = moments(levels)
        self.assertLess(abs(mean - 0.0018) / se, 4.0)
        nu = math.fsum(dofs) / records
        for values in per_bin.values():
            m, _, v, sev = moments(values)
            self.assertLess(abs(v / m**2 - 2.0 / nu) / (sev / m**2), 4.0)


class AutoregressiveTests(unittest.TestCase):
    """Known AR(1) and AR(2) spectra."""

    def test_autocovariance_and_spectrum(self) -> None:
        """Yule-Walker equals the state-space route; the spectrum integrates to it."""
        for phi in (AR1, AR2, AR2_PEAK):
            mine = ar_autocovariance(phi, 1.7, 40)
            other = arma_autocovariance(phi, (), 40, variance=1.7)
            for a, b in zip(mine, other, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-10 * abs(mine[0]))
            m = 20000
            area = (
                math.fsum(ar_spectrum(phi, 1.7, (i + 0.5) / m - 0.5) for i in range(m))
                / m
            )
            self.assertAlmostEqual(area, mine[0], delta=1e-6 * mine[0])
        self.assertAlmostEqual(
            ar_autocovariance(AR1, 1.0, 1)[0], 1.0 / (1.0 - 0.81), delta=1e-13
        )

    def test_expectation_against_the_double_sum(self) -> None:
        """``E y`` equals the explicit double sum over the taper pairs."""
        basis = slepian_tapers(16, 2.0)
        gamma = ar_autocovariance(AR2, 1.0, 15)
        f = 0.173
        for taper in basis.tapers[:3]:
            brute = sum(
                taper[a]
                * taper[b]
                * gamma[abs(a - b)]
                * math.cos(2.0 * math.pi * f * (a - b))
                for a in range(16)
                for b in range(16)
            )
            got = eigenspectrum_expectation(gamma, taper, f)
            self.assertAlmostEqual(got, brute, delta=1e-12 * abs(brute))

    def test_population_estimate_reduces_the_leakage_bias(self) -> None:
        """For a spectrum of large dynamic range the adaptive estimate leaks less."""
        gamma = ar_autocovariance(AR2_PEAK, 1.0, N)
        for b in (48, 64):
            f = b / N
            truth = ar_spectrum(AR2_PEAK, 1.0, f)
            y = [eigenspectrum_expectation(gamma, v, f) for v in BASIS.tapers]
            adaptive = adaptive_combine(y, LAM, gamma[0]).estimate
            fixed = math.fsum(lk * v for lk, v in zip(LAM, y, strict=True)) / math.fsum(
                LAM
            )
            self.assertLess(abs(adaptive / truth - 1.0), 0.03)
            self.assertGreater(abs(fixed / truth - 1.0), 0.30)

    def _simulate(self, phi: tuple[float, ...], burn: int) -> None:
        """Compare simulated means and variances with the population fixed point.

        Args:
            phi: AR coefficients.
            burn: Burn-in length.

        References:
            [EQ-MEAS-SIG-090], [EQ-MEAS-SIG-092]. No equation is evaluated.

        """
        gamma = ar_autocovariance(phi, 1.0, N)
        rng = random.Random(20261203)
        records = 300
        bins = (8, 16, 24, 32, 48, 60)
        est: dict[int, list[float]] = {b: [] for b in bins}
        dof: dict[int, list[float]] = {b: [] for b in bins}
        for _ in range(records):
            x = simulate_ar(phi, rng, burn)
            res = adaptive_multitaper_psd(
                x, 1.0, tapers=BASIS, variance=gamma[0], detrend="none"
            )
            for b in bins:
                est[b].append(res.per_sample[b])
                dof[b].append(res.dof[b])
        for b in bins:
            y = [eigenspectrum_expectation(gamma, v, b / N) for v in BASIS.tapers]
            population = adaptive_combine(y, LAM, gamma[0]).estimate
            mean, se, var, se_var = moments(est[b])
            self.assertLess(abs(mean - population) / se, 4.0, msg=f"mean bin {b}")
            if b >= 24:
                nu = math.fsum(dof[b]) / records
                z = (var / mean**2 - 2.0 / nu) / (se_var / mean**2)
                self.assertLess(abs(z), 4.0, msg=f"variance bin {b}")

    def test_simulation_ar1(self) -> None:
        """AR(1) with 0.9: seeded mean and variance against the population values."""
        self._simulate(AR1, 400)

    def test_simulation_ar2(self) -> None:
        """AR(2) with (0.75, -0.5): seeded mean and variance."""
        self._simulate(AR2, 400)

    def test_simulation_ar2_with_a_sharp_peak(self) -> None:
        """AR(2) with (1.8, -0.95), dynamic range 4e4: seeded mean and variance."""
        self._simulate(AR2_PEAK, 2000)


if __name__ == "__main__":
    unittest.main()
