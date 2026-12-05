"""Tests for the harmonic F-test and the jackknife intervals of the multitaper.

No roadmap fixture prints values for these methods. Every expected number is
a formula recomputed here by a different route (the regression written out
with an explicit eigencoefficient sum and its orthogonality conditions, the
analytic eigencoefficients of a real sinusoid including its mirror term, the
closed forms of the noncentral law for two and three tapers, the delete-one
estimates formed by brute force, a hand-computed two-taper case,
``inference.f_sf``) or a seeded simulation compared only within a few Monte
Carlo standard errors.

References:
    [EQ-MEAS-SIG-100], [EQ-MEAS-SIG-101], [EQ-MEAS-SIG-102],
    [REF-THOMSON-1982].

"""

from __future__ import annotations

import cmath
import math
import random
import unittest

from uncertis.measurement import (
    ar_spectrum,
    harmonic_f_critical,
    harmonic_f_power,
    harmonic_f_pvalue,
    harmonic_f_test,
    harmonic_noncentrality,
    jackknife_log_estimate,
    jackknife_multitaper_psd,
    slepian_multitaper_psd,
    slepian_tapers,
)
from uncertis.stats.inference import f_sf, student_t_quantile

N = 128
BASIS = slepian_tapers(N, 4.0)
K = len(BASIS.tapers)
U = [math.fsum(t) for t in BASIS.tapers]
USQ = math.fsum(u * u for u in U)


def simulate_ar(phi: tuple[float, ...], rng: random.Random) -> list[float]:
    """Return one record of a unit-innovation autoregression.

    Args:
        phi: Autoregressive coefficients (empty for white noise).
        rng: Seeded generator.

    Returns:
        ``N`` samples after a burn-in of 300.

    References:
        [EQ-MEAS-SIG-092]. No mathematical equation is evaluated beyond the
        recursion.

    """
    if not phi:
        return [rng.gauss(0.0, 1.0) for _ in range(N)]
    hist = [0.0] * len(phi)
    for _ in range(N + 300):
        hist.append(
            rng.gauss(0.0, 1.0) + sum(c * hist[-1 - j] for j, c in enumerate(phi))
        )
    return hist[-N:]


def eigencoefficients(x: list[float], f: float) -> list[complex]:
    """Return ``y_k(f)`` by an explicit sum over the samples.

    Args:
        x: Record.
        f: Frequency in cycles per sample.

    Returns:
        One complex number per taper.

    References:
        [EQ-MEAS-SIG-100].

    """
    return [
        sum(
            v * a * cmath.exp(-2j * math.pi * f * n)
            for n, (v, a) in enumerate(zip(t, x, strict=True))
        )
        for t in BASIS.tapers
    ]


class HarmonicRegressionTests(unittest.TestCase):
    """Exact regression identities of the statistic."""

    def test_tapers_odd_sums_vanish(self) -> None:
        """The taper sums of the odd tapers are zero (even ones positive)."""
        for k, u in enumerate(U):
            if k % 2 == 1:
                self.assertLess(abs(u), 1e-12)
            else:
                self.assertGreater(u, 1.0)

    def test_regression_orthogonality_and_pythagoras(self) -> None:
        """mu_hat solves the normal equation and SSR is the Pythagoras gap."""
        rng = random.Random(7)
        x = simulate_ar((0.5,), rng)
        mean = math.fsum(x) / N
        xc = [v - mean for v in x]
        for f0 in (0.0831, 0.2, 0.317):
            res = harmonic_f_test(x, frequencies=[f0], tapers=BASIS)
            y = eigencoefficients(xc, f0)
            mu = res.coefficient[0]
            resid = [v - mu * u for u, v in zip(U, y, strict=True)]
            # normal equation: sum_k U_k conj(residual_k) = 0
            self.assertLess(
                abs(sum(u * r.conjugate() for u, r in zip(U, resid, strict=True))),
                1e-12,
            )
            ssr = sum(abs(r) ** 2 for r in resid)
            gap = sum(abs(v) ** 2 for v in y) - abs(mu) ** 2 * USQ
            self.assertAlmostEqual(ssr / gap, 1.0, delta=1e-10)
            f_val = (K - 1) * abs(mu) ** 2 * USQ / ssr
            self.assertAlmostEqual(res.f_statistic[0] / f_val, 1.0, delta=1e-12)
            self.assertAlmostEqual(
                res.noise_level[0] / (ssr / (K - 1)), 1.0, delta=1e-12
            )
            self.assertAlmostEqual(res.amplitude[0], 2.0 * abs(mu), delta=1e-15)
            self.assertAlmostEqual(res.phase[0], cmath.phase(mu), delta=1e-15)
            # any other coefficient has a larger residual
            for delta in (0.01 + 0.0j, 0.01j, -0.02 + 0.01j):
                worse = sum(
                    abs(v - (mu + delta) * u) ** 2 for u, v in zip(U, y, strict=True)
                )
                self.assertGreater(worse, ssr)

    def test_real_sinusoid_coefficient_with_mirror_term(self) -> None:
        """The coefficient of a sinusoid is exact including the mirror term."""
        for f0, a, phi in ((0.2, 3.0, 0.7), (0.3137, 1.5, -2.1), (0.12, 0.8, 3.0)):
            x = [a * math.cos(2 * math.pi * f0 * n + phi) for n in range(N)]
            # analytic eigencoefficients (no detrending)
            mirror = [
                sum(v * cmath.exp(-4j * math.pi * f0 * n) for n, v in enumerate(t))
                for t in BASIS.tapers
            ]
            y = [
                0.5 * a * cmath.exp(1j * phi) * u + 0.5 * a * cmath.exp(-1j * phi) * m
                for u, m in zip(U, mirror, strict=True)
            ]
            mu = sum(u * v for u, v in zip(U, y, strict=True)) / USQ
            ssr = sum(abs(v - mu * u) ** 2 for u, v in zip(U, y, strict=True))
            res = harmonic_f_test(x, frequencies=[f0], detrend="none", tapers=BASIS)
            self.assertLess(abs(res.coefficient[0] - mu), 1e-12)
            self.assertAlmostEqual(
                res.noise_level[0], ssr / (K - 1), delta=1e-12 * a * a
            )
            # the mirror term is small: the amplitude is a to well within 1 %
            self.assertAlmostEqual(res.amplitude[0] / a, 1.0, delta=0.01)
            dphi = cmath.phase(cmath.exp(1j * (res.phase[0] - phi)))
            self.assertLess(abs(dphi), 0.01)
            self.assertGreater(res.f_statistic[0], 1e4)
            self.assertLess(res.p_value[0], 1e-15)

    def test_bin_grid_equals_explicit_frequencies(self) -> None:
        """The DFT-bin route and the direct-sum route agree to 1e-12."""
        rng = random.Random(3)
        x = simulate_ar((0.5,), rng)
        grid = harmonic_f_test(x, fs=2.0, tapers=BASIS)
        self.assertEqual(len(grid.frequencies), (N - 1) // 2)
        sel = [3, 17, 40, 63]
        direct = harmonic_f_test(
            x, fs=2.0, frequencies=[grid.frequencies[i - 1] for i in sel], tapers=BASIS
        )
        for j, i in enumerate(sel):
            self.assertLess(abs(direct.coefficient[j] - grid.coefficient[i - 1]), 1e-12)
            self.assertAlmostEqual(
                direct.f_statistic[j] / grid.f_statistic[i - 1], 1.0, delta=1e-10
            )

    def test_scale_and_offset_invariance(self) -> None:
        """F is unchanged by scaling and by the mean; the amplitude scales."""
        rng = random.Random(21)
        x = simulate_ar((0.5,), rng)
        base = harmonic_f_test(x, frequencies=[0.21], tapers=BASIS)
        scaled = harmonic_f_test(
            [-3.0 * v + 5.0 for v in x], frequencies=[0.21], tapers=BASIS
        )
        self.assertAlmostEqual(
            scaled.f_statistic[0] / base.f_statistic[0], 1.0, delta=1e-10
        )
        self.assertAlmostEqual(
            scaled.amplitude[0] / base.amplitude[0], 3.0, delta=1e-10
        )

    def test_pvalue_closed_form_and_critical_value(self) -> None:
        """The tail (1 + f/(K-1))^-(K-1) equals f_sf(f, 2, 2K-2) to 1e-12."""
        for k in range(2, 10):
            for f in (0.0, 0.3, 1.0, 4.0, 25.0):
                got = harmonic_f_pvalue(f, k)
                want = f_sf(f, 2.0, 2.0 * k - 2.0)
                self.assertAlmostEqual(got / want, 1.0, delta=1e-12)
            for level in (0.001, 0.01, 0.05, 0.3):
                crit = harmonic_f_critical(k, level)
                self.assertAlmostEqual(
                    harmonic_f_pvalue(crit, k) / level, 1.0, delta=1e-12
                )
        self.assertEqual(harmonic_f_pvalue(math.inf, 7), 0.0)

    def test_arguments_are_refused(self) -> None:
        """Invalid options raise ValueError."""
        x = [0.0, 1.0] * 64
        with self.assertRaises(ValueError):
            harmonic_f_test(x, n_tapers=1)
        with self.assertRaises(ValueError):
            harmonic_f_test(x, frequencies=[0.0])
        with self.assertRaises(ValueError):
            harmonic_f_test(x, frequencies=[0.5])
        with self.assertRaises(ValueError):
            harmonic_f_test(x, detrend="linear")
        with self.assertRaises(ValueError):
            harmonic_f_test(x[:100], tapers=BASIS)
        with self.assertRaises(ValueError):
            harmonic_f_pvalue(-1.0, 7)
        with self.assertRaises(ValueError):
            harmonic_f_pvalue(1.0, 1)
        with self.assertRaises(ValueError):
            harmonic_f_critical(7, 1.0)
        with self.assertRaises(ValueError):
            harmonic_f_power(7, -1.0, 0.05)
        with self.assertRaises(ValueError):
            harmonic_noncentrality(1.0, U, 0.0)


class HarmonicSizeAndPowerTests(unittest.TestCase):
    """Null distribution, power and the estimated line."""

    def test_size_in_white_and_coloured_noise(self) -> None:
        """Rejection rates at 0.01, 0.05 and 0.10 are within 3.5 MCSE."""
        records = 1000
        freqs = (0.0951, 0.2137, 0.3412)
        levels = (0.01, 0.05, 0.10)
        crit = [harmonic_f_critical(K, a) for a in levels]
        for phi in ((), (0.5,)):
            rng = random.Random(1234 + len(phi))
            rej = [[0] * len(levels) for _ in freqs]
            for _ in range(records):
                x = simulate_ar(phi, rng)
                res = harmonic_f_test(x, frequencies=freqs, tapers=BASIS)
                for fi, stat in enumerate(res.f_statistic):
                    for li, c in enumerate(crit):
                        rej[fi][li] += stat > c
            for fi in range(len(freqs)):
                for li, a in enumerate(levels):
                    mcse = math.sqrt(a * (1.0 - a) / records)
                    z = (rej[fi][li] / records - a) / mcse
                    self.assertLess(abs(z), 3.5, (phi, freqs[fi], a, z))

    def test_power_of_a_sinusoid_in_ar1_noise(self) -> None:
        """The power equals the noncentral-F value from the true spectrum."""
        f0 = 0.2137
        phi = (0.5,)
        spectrum = ar_spectrum(phi, 1.0, f0)
        records = 1000
        crit = harmonic_f_critical(K, 0.05)
        for amp in (0.3, 0.45):
            delta = harmonic_noncentrality(amp, U, spectrum)
            expected = harmonic_f_power(K, delta, 0.05)
            rng = random.Random(55)
            rej = 0
            for _ in range(records):
                ph = rng.uniform(0.0, 2.0 * math.pi)
                x = [
                    v + amp * math.cos(2.0 * math.pi * f0 * n + ph)
                    for n, v in enumerate(simulate_ar(phi, rng))
                ]
                rej += (
                    harmonic_f_test(x, frequencies=[f0], tapers=BASIS).f_statistic[0]
                    > crit
                )
            mcse = math.sqrt(expected * (1.0 - expected) / records)
            self.assertLess(abs(rej / records - expected) / mcse, 3.5, (amp, rej))

    def test_line_estimate_is_centred_on_the_truth(self) -> None:
        """The mean of mu_hat is (a/2) e^(i phi) within 4 standard errors."""
        f0, amp, phi0 = 0.2137, 0.8, 0.7
        rng = random.Random(8)
        mus = []
        for _ in range(400):
            x = [
                v + amp * math.cos(2.0 * math.pi * f0 * n + phi0)
                for n, v in enumerate(simulate_ar((0.5,), rng))
            ]
            mus.append(
                harmonic_f_test(x, frequencies=[f0], tapers=BASIS).coefficient[0]
            )
        mean = sum(mus) / len(mus)
        var = sum(abs(m - mean) ** 2 for m in mus) / (len(mus) - 1)
        se = math.sqrt(var / len(mus))
        truth = 0.5 * amp * cmath.exp(1j * phi0)
        self.assertLess(abs(mean - truth) / se, 4.0 * math.sqrt(2.0))
        # the estimated variance of mu_hat is S / sum U^2 (population value)
        spectrum = ar_spectrum((0.5,), 1.0, f0)
        self.assertAlmostEqual(var / (spectrum / USQ), 1.0, delta=0.2)

    def test_power_closed_forms_for_two_and_three_tapers(self) -> None:
        """The Poisson-binomial series equals the closed forms to 1e-12."""
        for delta in (0.0, 0.7, 5.0, 30.0):
            for level in (0.01, 0.05):
                # K = 2: 1 - c/(1+c) exp(-delta / (2 (1 + c)))
                c = harmonic_f_critical(2, level)
                want = 1.0 - c / (1.0 + c) * math.exp(-delta / (2.0 * (1.0 + c)))
                self.assertAlmostEqual(
                    harmonic_f_power(2, delta, level), want, delta=1e-12
                )
                # K = 3: 1 - M(s) + s M'(s) with s = 2 / c and
                # M = exp(-(d/2) s / (1+s)) / (1+s)
                c3 = harmonic_f_critical(3, level)
                s = 2.0 / c3
                m = math.exp(-0.5 * delta * s / (1.0 + s)) / (1.0 + s)
                dm = m * (1.0 / (1.0 + s) + 0.5 * delta / (1.0 + s) ** 2)
                want3 = 1.0 - m - s * dm
                self.assertAlmostEqual(
                    harmonic_f_power(3, delta, level), want3, delta=1e-12
                )
        self.assertAlmostEqual(harmonic_f_power(7, 0.0, 0.05), 0.05, delta=1e-14)

    def test_power_series_against_seeded_noncentral_simulation(self) -> None:
        """K = 7 power equals the simulated noncentral F within 3.5 MCSE."""
        rng = random.Random(99)
        delta = 9.0
        draws = 20000
        crit = harmonic_f_critical(K, 0.05)
        hit = 0
        for _ in range(draws):
            a = (
                (rng.gauss(0.0, 1.0) + math.sqrt(delta)) ** 2 + rng.gauss(0.0, 1.0) ** 2
            ) / 2.0
            b = sum(rng.gauss(0.0, 1.0) ** 2 for _ in range(2 * K - 2)) / 2.0
            hit += (K - 1) * a / b > crit
        p = harmonic_f_power(K, delta, 0.05)
        mcse = math.sqrt(p * (1.0 - p) / draws)
        self.assertLess(abs(hit / draws - p) / mcse, 3.5)

    def test_noncentrality_formula(self) -> None:
        """The value a^2 sum U^2 / (2 S) equals 2 |mu|^2 sum U^2 / S."""
        a, s = 0.6, 1.7
        self.assertAlmostEqual(
            harmonic_noncentrality(a, U, s) / (2.0 * (a / 2.0) ** 2 * USQ / s),
            1.0,
            delta=1e-14,
        )


class JackknifeTests(unittest.TestCase):
    """The delete-one-taper jackknife of the log estimate."""

    def test_two_taper_hand_case(self) -> None:
        """For y = (1, 3): l_J = 2 ln 2 - ln 3 / 2 and Var = (ln 3)^2 / 4."""
        est = jackknife_log_estimate([1.0, 3.0])
        self.assertAlmostEqual(est.estimate, 2.0, delta=1e-15)
        self.assertEqual(est.delete_one, (3.0, 1.0))
        self.assertAlmostEqual(
            est.log_jackknife, 2.0 * math.log(2.0) - 0.5 * math.log(3.0), delta=1e-14
        )
        self.assertAlmostEqual(est.log_variance, 0.25 * math.log(3.0) ** 2, delta=1e-14)
        self.assertEqual(est.dof, 1)

    def test_delete_one_and_pseudo_value_identities(self) -> None:
        """Delete-one by brute force, the shortcut, and the pseudo-value form."""
        rng = random.Random(4)
        y = [rng.expovariate(1.0) for _ in range(7)]
        k = len(y)
        est = jackknife_log_estimate(y)
        for j in range(k):
            rest = [v for i, v in enumerate(y) if i != j]
            self.assertAlmostEqual(est.delete_one[j], sum(rest) / (k - 1), delta=1e-14)
            self.assertAlmostEqual(
                est.delete_one[j], (k * est.estimate - y[j]) / (k - 1), delta=1e-14
            )
        full = math.log(sum(y) / k)
        pseudo = [k * full - (k - 1) * math.log(d) for d in est.delete_one]
        mean_pv = sum(pseudo) / k
        var_pv = sum((p - mean_pv) ** 2 for p in pseudo) / (k * (k - 1))
        self.assertAlmostEqual(est.log_jackknife, mean_pv, delta=1e-13)
        self.assertAlmostEqual(est.log_variance / var_pv, 1.0, delta=1e-12)

    def test_weighted_delete_one_by_brute_force(self) -> None:
        """Eigenvalue weights: S_(j) renormalizes the remaining weights."""
        y = [2.0, 0.5, 1.5, 3.0, 0.8]
        w = [0.9, 0.8, 0.7, 0.6, 0.5]
        est = jackknife_log_estimate(y, w)
        for j in range(len(y)):
            num = sum(w[i] * y[i] for i in range(len(y)) if i != j)
            den = sum(w[i] for i in range(len(y)) if i != j)
            self.assertAlmostEqual(est.delete_one[j], num / den, delta=1e-14)
        self.assertAlmostEqual(
            est.estimate,
            sum(a * b for a, b in zip(w, y, strict=True)) / sum(w),
            delta=1e-14,
        )

    def test_constant_and_scaled_eigenspectra(self) -> None:
        """Equal values give zero variance; scaling shifts only the log."""
        est = jackknife_log_estimate([2.5] * 6)
        self.assertAlmostEqual(est.log_jackknife, math.log(2.5), delta=1e-14)
        self.assertAlmostEqual(est.log_variance, 0.0, delta=1e-28)
        base = jackknife_log_estimate([1.0, 2.0, 4.0, 0.5])
        scaled = jackknife_log_estimate([10.0, 20.0, 40.0, 5.0])
        self.assertAlmostEqual(
            scaled.log_jackknife - base.log_jackknife, math.log(10.0), delta=1e-13
        )
        self.assertAlmostEqual(scaled.log_variance, base.log_variance, delta=1e-14)

    def test_spectrum_matches_multitaper_density(self) -> None:
        """The density equals slepian_multitaper_psd and the interval is t-based."""
        rng = random.Random(12)
        x = simulate_ar((0.5,), rng)
        for wt in ("equal", "eigenvalue"):
            jk = jackknife_multitaper_psd(x, 100.0, weights=wt, level=0.9, tapers=BASIS)
            ref = slepian_multitaper_psd(x, 100.0, weights=wt, tapers=BASIS)
            for a, b in zip(jk.density, ref.density, strict=True):
                self.assertAlmostEqual(a / b, 1.0, delta=1e-12)
            self.assertEqual(jk.dof, K - 1)
            t = student_t_quantile(0.95, K - 1)
            for i in range(len(jk.density)):
                self.assertLess(jk.lower[i], jk.jackknife_density[i])
                self.assertLess(jk.jackknife_density[i], jk.upper[i])
                half = 0.5 * math.log(jk.upper[i] / jk.lower[i])
                self.assertAlmostEqual(
                    half / (t * math.sqrt(jk.log_variance[i])), 1.0, delta=1e-12
                )

    def test_coverage_of_true_spectrum_ar1_and_ar2(self) -> None:
        """Seeded coverage of the true spectrum is near the nominal 95 %."""
        records = 300
        bins = (16, 24, 32, 40, 48, 56)
        for phi in ((0.5,), (0.75, -0.5), (0.9,)):
            rng = random.Random(3)
            hit = 0
            for _ in range(records):
                jk = jackknife_multitaper_psd(simulate_ar(phi, rng), 1.0, tapers=BASIS)
                for i in bins:
                    truth = 2.0 * ar_spectrum(phi, 1.0, i / N)
                    hit += jk.lower[i] <= truth <= jk.upper[i]
            cover = hit / (records * len(bins))
            mcse = math.sqrt(0.95 * 0.05 / (records * len(bins)))
            # the t interval of a log estimate is approximate (bias of the
            # multitaper, finite K), so a 0.02 allowance is added to 3 MCSE
            self.assertLess(abs(cover - 0.95), 3.0 * mcse + 0.02, (phi, cover))

    def test_arguments_are_refused(self) -> None:
        """Invalid inputs raise ValueError."""
        with self.assertRaises(ValueError):
            jackknife_log_estimate([1.0])
        with self.assertRaises(ValueError):
            jackknife_log_estimate([1.0, -1.0])
        with self.assertRaises(ValueError):
            jackknife_log_estimate([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            jackknife_log_estimate([0.0, 0.0, 1.0])
        with self.assertRaises(ValueError):
            jackknife_log_estimate([1.0, 2.0], [0.0, 0.0])
        x = [0.0, 1.0] * 64
        with self.assertRaises(ValueError):
            jackknife_multitaper_psd(x, 1.0, weights="x")
        with self.assertRaises(ValueError):
            jackknife_multitaper_psd(x, 1.0, level=1.0)
        with self.assertRaises(ValueError):
            jackknife_multitaper_psd(x, 1.0, n_tapers=1)


if __name__ == "__main__":
    unittest.main()
