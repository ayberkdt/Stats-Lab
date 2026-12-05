"""Tests for Slepian tapers, the Slepian multitaper PSD and deviation intervals.

Every expected number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with its ID in
the test name, or from a formula recomputed here by a different route
(direct integration, a dense eigen solver, a hand-built quadratic form).
Monte Carlo is only an independent check within a few standard errors, with
a fixed seed.

References:
    [EQ-MEAS-SIG-018], [EQ-MEAS-SIG-019], [EQ-MEAS-SIG-020],
    [REF-PERCIVAL-WALDEN-1993], [REF-RILEY-2008], [REF-SATTERTHWAITE-1946].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.measurement import (
    allan_edf,
    deviation_edf,
    deviation_interval,
    slepian_concentration,
    slepian_multitaper_psd,
    slepian_tapers,
    stability_estimate,
)
from uncertis.numerics.linalg import symmetric_eigen
from uncertis.stats.distributions import ChiSquare

NBS = (892.0, 809.0, 823.0, 798.0, 671.0, 644.0, 883.0, 903.0, 677.0)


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


def suite_1000() -> list[float]:
    """Return the 1000-point SP 1065 data set of FX-10-SP1065-SUITES.

    Returns:
        ``y_i = n_i / 2147483647`` with ``n_0 = 1234567890`` and
        ``n_(i+1) = 16807 n_i mod 2147483647``.

    References:
        [REF-RILEY-2008]. No mathematical equation is evaluated.

    """
    n = 1234567890
    out = []
    for _ in range(1000):
        out.append(n / 2147483647)
        n = 16807 * n % 2147483647
    return out


def toeplitz_apply(vec: tuple[float, ...], w: float) -> list[float]:
    """Apply the band-limiting matrix ``A`` of the half bandwidth ``w``.

    Args:
        vec: Vector of length ``N``.
        w: Half bandwidth in cycles per sample.

    Returns:
        ``A vec`` with ``A_mn = sin(2 pi w (m - n)) / (pi (m - n))`` and
        ``A_nn = 2 w``.

    References:
        [EQ-MEAS-SIG-018]. No mathematical equation is evaluated.

    """
    n = len(vec)
    out = []
    for m in range(n):
        acc = 0.0
        for k in range(n):
            d = m - k
            a = 2.0 * w if d == 0 else math.sin(2.0 * math.pi * w * d) / (math.pi * d)
            acc += a * vec[k]
        out.append(acc)
    return out


class SlepianTaperTests(unittest.TestCase):
    """The tapers of the tridiagonal matrix and their concentrations."""

    @classmethod
    def setUpClass(cls) -> None:
        """Compute the tapers shared by the tests.

        References:
            [EQ-MEAS-SIG-018]. No mathematical equation is evaluated.

        """
        cls.basis = slepian_tapers(64, 4.0)

    def test_default_count_and_orthonormality(self) -> None:
        """EQ-MEAS-SIG-018: floor(2 NW) - 1 tapers, orthonormal to 1e-12."""
        b = self.basis
        self.assertEqual(len(b.tapers), 7)
        for i, u in enumerate(b.tapers):
            for j, v in enumerate(b.tapers):
                dot = math.fsum(x * y for x, y in zip(u, v, strict=True))
                self.assertAlmostEqual(dot, 1.0 if i == j else 0.0, delta=1e-12)

    def test_eigenvalue_ordering(self) -> None:
        """EQ-MEAS-SIG-018: both eigenvalue lists decrease and stay in (0, 1)."""
        b = self.basis
        for series in (b.eigenvalues, b.tridiagonal_eigenvalues):
            self.assertTrue(
                all(x > y for x, y in zip(series, series[1:], strict=False))
            )
        self.assertTrue(all(0.0 < x < 1.0 for x in b.eigenvalues))
        self.assertGreater(b.eigenvalues[0], 0.999999)
        self.assertLess(b.max_residual, 1e-9)

    def test_parity_and_sign_convention(self) -> None:
        """EQ-MEAS-SIG-018: even tapers symmetric, odd antisymmetric, signs fixed."""
        n = 64
        for k, taper in enumerate(self.basis.tapers):
            parity = 1.0 if k % 2 == 0 else -1.0
            for i in range(n):
                self.assertAlmostEqual(taper[i], parity * taper[n - 1 - i], delta=1e-11)
            if k % 2 == 0:
                self.assertGreater(math.fsum(taper), 0.0)
            else:
                self.assertGreater(
                    math.fsum((i - 0.5 * (n - 1)) * a for i, a in enumerate(taper)),
                    0.0,
                )

    def test_tapers_are_eigenvectors_of_the_band_limiting_matrix(self) -> None:
        """EQ-MEAS-SIG-018: ``A v = lambda v`` with ``A`` the sinc Toeplitz matrix."""
        b = self.basis
        for taper, lam in zip(b.tapers, b.eigenvalues, strict=True):
            applied = toeplitz_apply(taper, b.half_bandwidth)
            worst = max(abs(a - lam * v) for a, v in zip(applied, taper, strict=True))
            self.assertLess(worst, 1e-12)

    def test_concentration_equals_the_spectral_integral(self) -> None:
        """EQ-MEAS-SIG-018: lambda = integral of |V(f)|^2 over (-W, W), by Simpson."""
        b = slepian_tapers(32, 3.0, 4)
        w = b.half_bandwidth
        steps = 2000
        h = 2.0 * w / steps
        for taper, lam in zip(b.tapers, b.eigenvalues, strict=True):
            total = 0.0
            for s in range(steps + 1):
                f = -w + s * h
                re = math.fsum(
                    a * math.cos(2 * math.pi * f * i) for i, a in enumerate(taper)
                )
                im = math.fsum(
                    a * math.sin(2 * math.pi * f * i) for i, a in enumerate(taper)
                )
                weight = 1.0 if s in (0, steps) else (4.0 if s % 2 else 2.0)
                total += weight * (re * re + im * im)
            self.assertAlmostEqual(total * h / 3.0, lam, delta=1e-9)

    def test_dense_jacobi_eigenvectors_agree(self) -> None:
        """EQ-MEAS-SIG-018: the dense Jacobi solver finds the same vectors."""
        n, nw = 24, 3.0
        w = nw / n
        t = [[0.0] * n for _ in range(n)]
        for i in range(n):
            t[i][i] = ((n - 1 - 2 * i) / 2.0) ** 2 * math.cos(2.0 * math.pi * w)
            if i:
                t[i][i - 1] = t[i - 1][i] = i * (n - i) / 2.0
        values, vectors = symmetric_eigen(t)
        basis = slepian_tapers(n, nw, 5)
        for k in range(5):
            column = [vectors[r][n - 1 - k] for r in range(n)]
            dot = math.fsum(a * b for a, b in zip(column, basis.tapers[k], strict=True))
            self.assertAlmostEqual(abs(dot), 1.0, delta=1e-10)
            self.assertAlmostEqual(
                values[n - 1 - k], basis.tridiagonal_eigenvalues[k], delta=1e-9
            )

    def test_long_record_converges(self) -> None:
        """EQ-MEAS-SIG-018: N = 1000 stays orthonormal, with the residual small."""
        b = slepian_tapers(1000, 4.0)
        self.assertLess(b.max_residual, 1e-8)
        dot = math.fsum(x * y for x, y in zip(b.tapers[0], b.tapers[2], strict=True))
        self.assertAlmostEqual(dot, 0.0, delta=1e-11)
        self.assertAlmostEqual(
            slepian_concentration(b.tapers[1], b.half_bandwidth),
            b.eigenvalues[1],
            delta=1e-14,
        )

    def test_invalid_arguments(self) -> None:
        """EQ-MEAS-SIG-018: bad lengths, bandwidths and counts are refused."""
        with self.assertRaises(ValueError):
            slepian_tapers(3, 1.0)
        with self.assertRaises(ValueError):
            slepian_tapers(16, 4.0)
        with self.assertRaises(ValueError):
            slepian_tapers(32, 2.0, 40)
        with self.assertRaises(ValueError):
            slepian_concentration([], 0.1)


class SlepianMultitaperTests(unittest.TestCase):
    """The multitaper density."""

    def test_fx_10_psd_white_level(self) -> None:
        """FX-10-PSD-WHITE: white noise (sigma 0.3, fs 100) has level 0.0018."""
        sigma, fs, n, records = 0.3, 100.0, 256, 120
        rng = random.Random(20261202)
        basis = slepian_tapers(n, 4.0)
        for mode in ("equal", "eigenvalue"):
            levels = []
            for _ in range(records):
                x = [rng.gauss(0.0, sigma) for _ in range(n)]
                s = slepian_multitaper_psd(x, fs, weights=mode, tapers=basis)
                interior = s.density[1 : (n - 1) // 2 + 1]
                levels.append(math.fsum(interior) / len(interior))
            mean = math.fsum(levels) / records
            var = math.fsum((v - mean) ** 2 for v in levels) / (records - 1)
            mcse = math.sqrt(var / records)
            self.assertLess(abs(mean - 2 * sigma**2 / fs), 4.0 * mcse, msg=mode)

    def test_fx_10_psd_white_integral_is_the_variance(self) -> None:
        """FX-10-PSD-WHITE: the density integrates to roughly the variance 0.09."""
        sigma, fs, n = 0.3, 100.0, 256
        rng = random.Random(7)
        total = 0.0
        records = 60
        basis = slepian_tapers(n, 3.0)
        for _ in range(records):
            x = [rng.gauss(0.0, sigma) for _ in range(n)]
            s = slepian_multitaper_psd(x, fs, tapers=basis)
            df = s.frequencies[1]
            total += math.fsum(s.density) * df
        self.assertAlmostEqual(total / records, sigma**2, delta=0.05 * sigma**2)

    def test_single_taper_tone_is_localized(self) -> None:
        """EQ-MEAS-SIG-019: a tone in the band dominates the density at its bin."""
        n, fs = 128, 128.0
        x = [math.sin(2.0 * math.pi * 16.0 * i / fs) for i in range(n)]
        s = slepian_multitaper_psd(x, fs, nw=3.0, detrend="none")
        peak = max(range(len(s.density)), key=lambda k: s.density[k])
        self.assertEqual(peak, 16)
        self.assertGreater(s.density[16], 1e4 * s.density[40])

    def test_metadata(self) -> None:
        """EQ-MEAS-SIG-019: resolution 2 W fs, weights sum to one, dof label."""
        x = [math.sin(0.3 * i) for i in range(100)]
        s = slepian_multitaper_psd(x, 10.0, nw=4.0, n_tapers=5, weights="eigenvalue")
        self.assertAlmostEqual(s.resolution_hz, 2.0 * 4.0 / 100.0 * 10.0, delta=1e-12)
        self.assertAlmostEqual(math.fsum(s.weights), 1.0, delta=1e-14)
        self.assertEqual(s.n_tapers, 5)
        self.assertLessEqual(s.dof, 10.0)
        equal = slepian_multitaper_psd(x, 10.0, nw=4.0, n_tapers=5)
        self.assertAlmostEqual(equal.dof, 10.0, delta=1e-12)

    def test_invalid_options(self) -> None:
        """EQ-MEAS-SIG-019: unknown options and non-positive rates are refused."""
        x = [float(i % 5) for i in range(64)]
        with self.assertRaises(ValueError):
            slepian_multitaper_psd(x, 1.0, weights="adaptive")
        with self.assertRaises(ValueError):
            slepian_multitaper_psd(x, 1.0, detrend="linear")
        with self.assertRaises(ValueError):
            slepian_multitaper_psd(x, 0.0)
        with self.assertRaises(ValueError):
            slepian_multitaper_psd(x, 1.0, tapers=slepian_tapers(32, 3.0))


class DeviationIntervalTests(unittest.TestCase):
    """Moment-matched degrees of freedom and intervals."""

    def test_hand_built_quadratic_form(self) -> None:
        """EQ-MEAS-SIG-020: three data and m = 1 give edf = 1/0.625 = 1.6.

        ``V = ((y2 - y1)^2 + (y3 - y2)^2) / 4`` has ``Q = [[1, -1, 0],
        [-1, 2, -1], [0, -1, 1]] / 4``, ``tr Q = 1`` and ``tr Q^2 = 10/16``.
        """
        self.assertAlmostEqual(deviation_edf(3, 1, "avar"), 1.6, delta=1e-12)

    def test_quadratic_form_reproduces_the_estimator(self) -> None:
        """EQ-MEAS-SIG-020: the identity covariance gives a scale-free value."""
        edf = deviation_edf(30, 3, "mvar")
        scaled = deviation_edf(
            30,
            3,
            "mvar",
            covariance=[[4.0 if i == j else 0.0 for j in range(30)] for i in range(30)],
        )
        self.assertAlmostEqual(edf, scaled, delta=1e-9)

    def test_agrees_with_the_overlapping_allan_table_for_white_fm(self) -> None:
        """EQ-MEAS-SIG-020: overlapping Allan, white FM, near Table 5."""
        for n, m in ((60, 1), (60, 4), (100, 5)):
            exact = deviation_edf(n, m, "oavar")
            table = allan_edf(n + 1, m, 0)
            self.assertLess(abs(exact / table - 1.0), 0.03, msg=f"n={n} m={m}")

    def test_m1_estimators_coincide(self) -> None:
        """FX-10-SP1065-SUITES: at m = 1 the Allan, modified and total forms agree."""
        base = deviation_edf(25, 1, "oavar")
        for name in ("avar", "mvar", "totvar"):
            self.assertAlmostEqual(deviation_edf(25, 1, name), base, delta=1e-9)
        self.assertAlmostEqual(
            deviation_edf(25, 1, "hvar"), deviation_edf(25, 1, "ohvar"), delta=1e-9
        )

    def test_monte_carlo_variance_of_the_estimate(self) -> None:
        """EQ-MEAS-SIG-020: 2 mean^2 / var of simulated variances matches the edf."""
        rng = random.Random(5)
        reps = 6000
        for name, n, m in (("mvar", 24, 2), ("ohvar", 24, 2), ("totvar", 24, 3)):
            vals = []
            for _ in range(reps):
                y = [rng.gauss(0.0, 1.0) for _ in range(n)]
                vals.append(stability_estimate(y, 1.0, m, name).variance)
            mean = math.fsum(vals) / reps
            var = math.fsum((v - mean) ** 2 for v in vals) / (reps - 1)
            empirical = 2.0 * mean * mean / var
            edf = deviation_edf(n, m, name)
            # standard error of a sample variance of roughly chi-square data
            rel = math.sqrt(2.0 / (reps - 1)) * (1.0 + 4.0 / edf) ** 0.5
            self.assertLess(abs(empirical / edf - 1.0), 4.0 * rel, msg=name)

    def test_correlated_covariance_changes_the_edf(self) -> None:
        """EQ-MEAS-SIG-020: an AR(1) covariance changes the edf."""
        n = 30
        phi = 0.8
        cov = [[phi ** abs(i - j) for j in range(n)] for i in range(n)]
        white = deviation_edf(n, 2, "mvar")
        correlated = deviation_edf(n, 2, "mvar", covariance=cov)
        self.assertNotAlmostEqual(white, correlated, delta=0.5)
        self.assertGreater(correlated, 0.0)

    def test_fx_10_sp1065_suites_interval_on_the_nbs_set(self) -> None:
        """FX-10-SP1065-SUITES: the NBS deviations bracket their own intervals."""
        stored = {
            ("mvar", 2): "74.788493",
            ("ohvar", 2): "85.614872",
            ("totvar", 2): "93.903791",
            ("hvar", 1): "70.806073",
        }
        for (name, m), text in stored.items():
            r = deviation_interval(NBS, 1.0, m, name)
            self.assertLessEqual(abs(r.deviation - float(text)), half_unit(text))
            self.assertLess(r.lower, r.deviation)
            self.assertGreater(r.upper, r.deviation)
            self.assertEqual(r.edf_source, "moment-matched")
            self.assertEqual(r.noise_model, "white FM")
            self.assertAlmostEqual(r.edf, deviation_edf(len(NBS), m, name), delta=1e-12)

    def test_fx_10_sp1065_suites_interval_with_supplied_edf(self) -> None:
        """FX-10-SP1065-SUITES: m = 10 MDEV 0.061723764 and chi-square limits."""
        y = suite_1000()
        edf = 80.0
        r = deviation_interval(y, 1.0, 10, "mvar", edf=edf)
        self.assertLessEqual(abs(r.deviation - 0.061723764), half_unit("0.061723764"))
        law = ChiSquare(edf)
        c = r.confidence
        lo = r.deviation * math.sqrt(edf / law.quantile(0.5 * (1.0 + c)))
        hi = r.deviation * math.sqrt(edf / law.quantile(0.5 * (1.0 - c)))
        self.assertAlmostEqual(r.lower, lo, delta=1e-12 * lo)
        self.assertAlmostEqual(r.upper, hi, delta=1e-12 * hi)
        self.assertEqual(r.edf_source, "supplied")
        self.assertEqual(r.noise_model, "unspecified")

    def test_invalid_arguments(self) -> None:
        """EQ-MEAS-SIG-020: unknown estimators, sizes and covariances are refused."""
        with self.assertRaises(ValueError):
            deviation_edf(10, 1, "tdev")
        with self.assertRaises(ValueError):
            deviation_edf(400, 1, "mvar")
        with self.assertRaises(ValueError):
            deviation_edf(10, 1, "mvar", covariance=[[1.0]])
        with self.assertRaises(ValueError):
            deviation_interval(NBS, 1.0, 1, "mvar", edf=-1.0)


if __name__ == "__main__":
    unittest.main()
