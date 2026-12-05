"""Tests for the log bin mass, censored and truncated readings (ADR-0357).

Expected values come from independent routes: 40-digit mpmath references
stored by ``tools/oracles/generate_quantized_tail_oracles.py`` (bins at 0, 5,
20, 40 and 1000 standard deviations, saturation bins, narrow bins, straddling
bins, converter codes), closed forms recomputed in the test with ``math.erf``
and ``math.erfc``, exact sums over all codes of a converter, central
differences of the log mass and a frozen copy of the previous algorithms for
the bit-for-bit statements. Nothing is compared with the routine under test.

References:
    [EQ-MEAS-DES-137], [EQ-MEAS-DES-138], [EQ-MEAS-DES-139].

"""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

from uncertis.measurement.design import (
    HeteroscedasticModel,
    Quantizer,
    bin_probabilities,
    censored_log_likelihood,
    code_log_bin_mass,
    log_bin_mass,
    quantized_score,
    truncated_log_likelihood,
)
from uncertis.measurement.design.metrology.budgeted_sequential import (
    quantized_gaussian_fisher_information,
)
from uncertis.measurement.signal.instruments import Quantizer as InstrumentQuantizer
from uncertis.stats.distributions import Normal

DATA = json.loads(
    (Path(__file__).parent / "data" / "quantized_tail_oracles.json").read_text(
        encoding="utf-8"
    )
)
RECORDS: list[dict[str, str]] = DATA["records"]
INF = math.inf
SQRT2 = math.sqrt(2.0)


def lookup(a: float, b: float, mu: float, sigma: float) -> dict[str, str]:
    """Return the stored record of ``(a, b, mu, sigma)``.

    References:
        [EQ-MEAS-DES-137]. No mathematical equation is evaluated.

    """
    for record in RECORDS:
        key = tuple(float(record[k]) for k in ("a", "b", "mu", "sigma"))
        if key == (a, b, mu, sigma):
            return record
    raise KeyError((a, b, mu, sigma))


def num(record: dict[str, str], name: str) -> float:
    """Return a stored reference number as a float.

    References:
        [EQ-MEAS-DES-137]. No mathematical equation is evaluated.

    """
    return float(record[name])


def log_sum_exp(values: list[float]) -> float:
    """Return ``log(sum(exp(v)))`` without overflow.

    References:
        [REF-PYTHON-MATH]. No probability equation is evaluated.

    """
    peak = max(values)
    return peak + math.log(math.fsum(math.exp(v - peak) for v in values))


def phi(z: float) -> float:
    """Return the standard normal density.

    References:
        [EQ-MEAS-DES-137].

    """
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def big_phi(z: float) -> float:
    """Return the standard normal distribution function.

    References:
        [EQ-MEAS-DES-137].

    """
    return 0.5 * math.erfc(-z / SQRT2)


def old_log_upper_tail(z: float) -> float:
    """Return the frozen previous ``_log_upper_tail`` of the instruments.

    References:
        [EQ-MEAS-INST-001]. This is a frozen copy of the previous route.

    """
    if z == INF:
        return -INF
    if z < 25.0:
        return math.log(0.5 * math.erfc(z / SQRT2))
    inv = 1.0 / (z * z)
    series = 1.0 - inv + 3.0 * inv**2 - 15.0 * inv**3 + 105.0 * inv**4
    return -0.5 * z * z - math.log(z) - 0.5 * math.log(2.0 * math.pi) + math.log(series)


def old_log_bin_probability(lo: float, hi: float) -> float:
    """Return the frozen previous ``_log_bin_probability`` of the instruments.

    References:
        [EQ-MEAS-INST-001]. This is a frozen copy of the previous route.

    """
    if lo >= 0.0:
        a, b = old_log_upper_tail(lo), old_log_upper_tail(hi)
    elif hi <= 0.0:
        a, b = old_log_upper_tail(-hi), old_log_upper_tail(-lo)
    else:
        upper = 0.5 * math.erfc(-lo / SQRT2) + 0.5 * math.erfc(hi / SQRT2)
        return math.log1p(-upper)
    if b == -INF:
        return a
    return a + math.log1p(-math.exp(b - a))


def close(testcase: unittest.TestCase, got: float, ref: float, rel: float) -> None:
    """Assert a relative agreement, with an absolute floor at a zero crossing.

    References:
        [EQ-MEAS-DES-137]. No mathematical equation is evaluated.

    """
    floor = 4e-16 if 1e-18 < abs(ref) < 1e-15 else 0.0
    testcase.assertLessEqual(abs(got - ref), max(rel * abs(ref), floor), (got, ref))


class LogBinMassOracleTests(unittest.TestCase):
    """The kernel against the 40-digit references."""

    def test_every_stored_record(self) -> None:
        """Value and both derivatives agree to 3e-14 relative (all 200+ bins).

        References:
            [EQ-MEAS-DES-137].

        """
        self.assertGreater(len(RECORDS), 200)
        for record in RECORDS:
            a, b, mu, sigma = (float(record[k]) for k in ("a", "b", "mu", "sigma"))
            got = log_bin_mass(a, b, mu, sigma)
            if math.isinf(num(record, "log_mass")):
                # The reference is below the smallest double: explicit status.
                self.assertEqual(got.status, "unrepresentable", record)
                self.assertEqual(got.log_mass, -INF)
                continue
            self.assertEqual(got.status, "ok", record)
            for name, value in (
                ("log_mass", got.log_mass),
                ("d_mu", got.d_mu),
                ("d_sigma", got.d_sigma),
            ):
                # Centre bins whose outer edge lies beyond 35 sigma form the
                # ratio from a logarithm: A^2/2 ulp (docstring of the kernel).
                tolerance = 3e-13 if a == -6.82e-149 else 3e-14
                if math.isinf(num(record, name)):
                    self.assertEqual(value, num(record, name), record)
                    continue
                close(self, value, num(record, name), tolerance)

    def test_named_distances(self) -> None:
        """Bins at 0, 5, 20, 40 and 1000 sigma on both sides are present.

        References:
            [EQ-MEAS-DES-137].

        """
        for d in (0.0, 5.0, 20.0, 40.0, 1000.0):
            upper = lookup(d, d + 1.0, 0.0, 1.0)
            lower = lookup(-d - 1.0, -d, 0.0, 1.0)
            got_u = log_bin_mass(d, d + 1.0, 0.0, 1.0)
            got_l = log_bin_mass(-d - 1.0, -d, 0.0, 1.0)
            close(self, got_u.log_mass, num(upper, "log_mass"), 3e-14)
            close(self, got_l.log_mass, num(lower, "log_mass"), 3e-14)
            self.assertEqual(got_u.d_sigma, got_l.d_sigma)
            self.assertEqual(got_u.d_mu, -got_l.d_mu)
        self.assertLess(log_bin_mass(1000.0, 1001.0, 0.0, 1.0).log_mass, -4.9e5)

    def test_saturation_bins_have_infinite_edges(self) -> None:
        """Half-line bins agree with the references and with ``Normal``.

        References:
            [EQ-MEAS-DES-137], [EQ-DIST-TN-004].

        """
        for mu, sigma in ((0.0, 1.0), (0.7, 0.3)):
            law = Normal(mu, sigma)
            for d in (0.0, 5.0, 20.0, 40.0, 1000.0):
                upper_edge = mu + d * sigma
                got = log_bin_mass(upper_edge, INF, mu, sigma)
                close(
                    self,
                    got.log_mass,
                    num(lookup(upper_edge, INF, mu, sigma), "log_mass"),
                    3e-14,
                )
                close(self, got.log_mass, law.log_sf(upper_edge), 3e-14)
                lower_edge = mu - d * sigma
                got = log_bin_mass(-INF, lower_edge, mu, sigma)
                close(self, got.log_mass, law.log_cdf(lower_edge), 3e-14)
        whole = log_bin_mass(-INF, INF, 0.0, 1.0)
        self.assertEqual((whole.log_mass, whole.d_mu, whole.d_sigma), (0.0, 0.0, 0.0))

    def test_mirror_symmetry_is_exact(self) -> None:
        """The reflected bin has the same mass, opposite ``d_mu``.

        References:
            [EQ-MEAS-DES-137].

        """
        for a, b in ((3.0, 4.5), (0.2, 0.9), (-0.5, 7.0), (-INF, -2.0)):
            left = log_bin_mass(a, b, 0.0, 1.0)
            right = log_bin_mass(-b, -a, 0.0, 1.0)
            self.assertEqual(left.log_mass, right.log_mass)
            self.assertEqual(left.d_mu, -right.d_mu)
            self.assertEqual(left.d_sigma, right.d_sigma)

    def test_central_differences_of_the_log_mass(self) -> None:
        """The derivatives equal central differences of the log mass.

        References:
            [EQ-MEAS-DES-137].

        """
        cases = [
            (1.0, 2.0, 0.3, 1.1),
            (-0.4, 0.6, 0.0, 0.8),
            (40.0, 41.0, 0.0, 1.0),
            (-INF, -30.0, 0.5, 0.9),
            (2.0, INF, 0.1, 1.3),
            (-2.0, 9.0, 0.5, 2.0),
        ]
        for a, b, mu, sigma in cases:
            got = log_bin_mass(a, b, mu, sigma)
            h = 1e-3

            def f_mu(m: float, a: float = a, b: float = b, s: float = sigma) -> float:
                """Return the log mass as a function of ``mu``.

                References:
                    [EQ-MEAS-DES-137].

                """
                return log_bin_mass(a, b, m, s).log_mass

            def f_sigma(s: float, a: float = a, b: float = b, m: float = mu) -> float:
                """Return the log mass as a function of ``sigma``.

                References:
                    [EQ-MEAS-DES-137].

                """
                return log_bin_mass(a, b, m, s).log_mass

            for f, x, ref in ((f_mu, mu, got.d_mu), (f_sigma, sigma, got.d_sigma)):
                # Four-point stencil, error O(h^4).
                fd = (
                    8.0 * (f(x + h) - f(x - h)) - (f(x + 2.0 * h) - f(x - 2.0 * h))
                ) / (12.0 * h)
                self.assertLess(
                    abs(fd - ref), 1e-6 * max(1.0, abs(ref)), (a, b, ref, fd)
                )

    def test_empty_and_unrepresentable_are_explicit(self) -> None:
        """Zero width and an underflowing log mass are reported, not hidden.

        References:
            [EQ-MEAS-DES-137].

        """
        empty = log_bin_mass(2.0, 2.0, 0.0, 1.0)
        self.assertEqual(empty.status, "empty")
        self.assertFalse(empty.in_support)
        self.assertEqual(empty.log_mass, -INF)
        self.assertTrue(math.isnan(empty.d_mu))
        self.assertEqual(empty.mass, 0.0)
        far = log_bin_mass(1e200, 1e200 * 1.5, 0.0, 1.0)
        self.assertEqual(far.status, "unrepresentable")
        self.assertEqual(far.log_mass, -INF)
        # A bin 1000 sigma away is in the support although its mass underflows.
        deep = log_bin_mass(1000.0, 1001.0, 0.0, 1.0)
        self.assertTrue(deep.in_support)
        self.assertEqual(deep.mass, 0.0)
        self.assertTrue(math.isfinite(deep.log_mass))

    def test_refusals(self) -> None:
        """Invalid input raises ``ValueError``.

        References:
            [EQ-MEAS-DES-137].

        """
        nan = math.nan
        bad = [
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, -1.0),
            (0.0, 1.0, 0.0, nan),
            (0.0, 1.0, 0.0, INF),
            (0.0, 1.0, nan, 1.0),
            (0.0, 1.0, INF, 1.0),
            (nan, 1.0, 0.0, 1.0),
            (0.0, nan, 0.0, 1.0),
            (2.0, 1.0, 0.0, 1.0),
            (INF, 1.0, 0.0, 1.0),
            (0.0, -INF, 0.0, 1.0),
        ]
        for args in bad:
            with self.assertRaises(ValueError, msg=str(args)):
                log_bin_mass(*args)


class CodeBinTests(unittest.TestCase):
    """Converter codes: sums, scores and information over all bins."""

    def codes(self, k_min: int, k_max: int) -> range:
        """Return all codes of a clipped converter.

        References:
            [EQ-MEAS-DES-137]. No mathematical equation is evaluated.

        """
        return range(k_min, k_max + 1)

    def test_masses_sum_to_one_in_log_space(self) -> None:
        """The log masses of all codes of a clipped converter sum to one.

        References:
            [EQ-MEAS-DES-137].

        """
        for mu, sigma, step in (
            (0.2, 0.37, 0.25),
            (-3.0, 1.3, 0.7),
            (0.0, 1e-3, 0.1),
            (40.0, 1.0, 1.0),
            (-900.0, 2.0, 0.5),
        ):
            logs = [
                code_log_bin_mass(
                    k, mu, sigma, step, code_min=-12, code_max=12
                ).log_mass
                for k in self.codes(-12, 12)
            ]
            self.assertLess(abs(log_sum_exp(logs)), 4e-16 * 5)

    def test_score_has_zero_expectation_and_information_identity(self) -> None:
        """``sum p d = 0`` and ``sum p d^2`` equals three other routes.

        The expectation of the normalised score is zero, and the Fisher
        information equals ``sum (dp/dmu)^2 / p`` with ``dp/dmu`` and ``p``
        formed here from ``erfc`` and ``exp`` (no log space), the
        instrument's own information and the stored 40-digit sums.

        References:
            [EQ-MEAS-DES-137].

        """
        for mu, sigma, step, k_min, k_max in (
            (0.4, 1.3, 0.7, -9, 9),
            (2.7, 0.5, 1.0, -3, 3),
            (0.3, 1.0, 0.25, -60, 60),
        ):
            terms_m: list[float] = []
            terms_s: list[float] = []
            info = 0.0
            info_ref = 0.0
            for k in range(k_min, k_max + 1):
                res = code_log_bin_mass(
                    k, mu, sigma, step, code_min=k_min, code_max=k_max
                )
                p = math.exp(res.log_mass)
                terms_m.append(p * res.d_mu)
                terms_s.append(p * res.d_sigma)
                info += p * res.d_mu * res.d_mu
                lo = -INF if k == k_min else ((k - 0.5) * step - mu) / sigma
                hi = INF if k == k_max else ((k + 0.5) * step - mu) / sigma
                mass = (1.0 if hi == INF else big_phi(hi)) - (
                    0.0 if lo == -INF else big_phi(lo)
                )
                dens_hi = 0.0 if hi == INF else phi(hi)
                dens_lo = 0.0 if lo == -INF else phi(lo)
                dmass = -(dens_hi - dens_lo) / sigma
                if mass > 1e-290:
                    info_ref += dmass * dmass / mass
            scale = math.fsum(abs(t) for t in terms_m) + 1e-300
            self.assertLess(abs(math.fsum(terms_m)), 1e-14 * max(scale, 1e-3))
            scale = math.fsum(abs(t) for t in terms_s) + 1e-300
            self.assertLess(abs(math.fsum(terms_s)), 1e-14 * max(scale, 1e-3))
            self.assertLess(abs(info - info_ref), 1e-12 * info_ref)
            quantizer = InstrumentQuantizer(step=step, code_min=k_min, code_max=k_max)
            ours = quantizer.fisher_information(mu, sigma)
            self.assertLess(abs(ours - info), 1e-12 * info)

    def test_stored_information_sums(self) -> None:
        """Instrument and design information equal the 40-digit sums.

        The narrow steps (0.01, 0.005) have bins in the regime of the bin
        repair; the information sum was already exact there (errors of ``p``
        and ``dp`` cancel) and must stay so.

        References:
            [EQ-MEAS-DES-137], [EQ-MEAS-DES-139].

        """
        for row in DATA["information"]:
            mu, sigma, step = (float(row[k]) for k in ("mu", "sigma", "step"))
            ref = float(row["information"])
            quantizer = InstrumentQuantizer(
                step=step, code_min=row["code_min"], code_max=row["code_max"]
            )
            self.assertLess(
                abs(quantizer.fisher_information(mu, sigma) - ref), 2e-13 * ref, row
            )
            k_lo = math.floor((mu - 45.0 * sigma) / step)
            k_hi = math.ceil((mu + 45.0 * sigma) / step)
            if row["code_min"] is not None:
                k_lo = max(k_lo, row["code_min"])
            if row["code_max"] is not None:
                k_hi = min(k_hi, row["code_max"])
            kernel_sum = math.fsum(
                math.exp(res.log_mass) * res.d_mu * res.d_mu
                for res in (
                    code_log_bin_mass(
                        k,
                        mu,
                        sigma,
                        step,
                        code_min=row["code_min"],
                        code_max=row["code_max"],
                    )
                    for k in range(k_lo, k_hi + 1)
                )
            )
            self.assertLess(abs(kernel_sum - ref), 5e-16 * ref, row)
            if row["code_min"] is None and step >= 0.1:
                design = quantized_gaussian_fisher_information(mu, sigma, step)
                self.assertLess(abs(design.information - ref), 2e-13 * ref, row)

    def test_code_bin_edges_and_refusals(self) -> None:
        """Saturation codes have infinite edges; bad arguments are refused.

        References:
            [EQ-MEAS-DES-137].

        """
        top = code_log_bin_mass(3, 0.0, 1.0, 2.0, code_max=3)
        close(self, top.log_mass, num(lookup(5.0, INF, 0.0, 1.0), "log_mass"), 3e-14)
        bottom = code_log_bin_mass(-3, 0.0, 1.0, 2.0, code_min=-3)
        close(self, bottom.log_mass, top.log_mass, 1e-15)
        single = code_log_bin_mass(0, 0.5, 1.0, 1.0, code_min=0, code_max=0)
        self.assertEqual(single.log_mass, 0.0)
        offset = code_log_bin_mass(2, 0.0, 1.0, 0.5, offset=10.0)
        close(
            self,
            offset.log_mass,
            log_bin_mass(10.75, 11.25, 0.0, 1.0).log_mass,
            1e-15,
        )
        with self.assertRaises(ValueError):
            code_log_bin_mass(4, 0.0, 1.0, 1.0, code_max=3)
        with self.assertRaises(ValueError):
            code_log_bin_mass(-4, 0.0, 1.0, 1.0, code_min=-3)
        with self.assertRaises(ValueError):
            code_log_bin_mass(0, 0.0, 1.0, 0.0)
        with self.assertRaises(ValueError):
            code_log_bin_mass(0, 0.0, 1.0, 1.0, code_min=2, code_max=1)
        with self.assertRaises(TypeError):
            code_log_bin_mass(0.5, 0.0, 1.0, 1.0)  # type: ignore[arg-type]


class CensoredTruncatedTests(unittest.TestCase):
    """Censoring renormalises nothing, truncation divides by the selection."""

    def test_closed_form_example(self) -> None:
        """A bin (0, 1) of N(0, 1): censored and truncated at 0 differ by log 2.

        References:
            [EQ-MEAS-DES-138].

        """
        mass = 0.5 * math.erf(1.0 / SQRT2)
        censored = censored_log_likelihood([(0.0, 1.0)], 0.0, 1.0)
        truncated = truncated_log_likelihood([(0.0, 1.0)], (0.0, INF), 0.0, 1.0)
        close(self, censored.log_likelihood, math.log(mass), 4e-16)
        close(self, truncated.log_likelihood, math.log(2.0 * mass), 4e-16)
        self.assertAlmostEqual(
            truncated.log_likelihood - censored.log_likelihood, math.log(2.0), 14
        )
        d_mu = -(phi(1.0) - phi(0.0)) / mass
        d_sigma = -(1.0 * phi(1.0)) / mass
        close(self, censored.d_mu, d_mu, 1e-14)
        close(self, censored.d_sigma, d_sigma, 1e-14)
        # d/dmu log P(Y > 0) = phi(0)/sigma / (1/2); d/dsigma of it is 0.
        close(self, truncated.d_mu, d_mu - 2.0 * phi(0.0), 1e-14)
        self.assertLess(abs(truncated.d_sigma - d_sigma), 1e-14 * abs(d_sigma))

    def test_n_times_the_selection_term(self) -> None:
        """For n readings in one window the likelihoods differ by n log P(S).

        References:
            [EQ-MEAS-DES-138].

        """
        sample = [(0.2, 0.4), (0.4, 0.6), (1.0, 1.0), (0.5, 3.0)]
        window = (0.1, 4.0)
        mu, sigma = 0.35, 0.9
        c = censored_log_likelihood(sample, mu, sigma)
        t = truncated_log_likelihood(sample, window, mu, sigma)
        p_window = big_phi((4.0 - mu) / sigma) - big_phi((0.1 - mu) / sigma)
        self.assertEqual((c.n_exact, c.n_interval), (1, 3))
        self.assertAlmostEqual(
            c.log_likelihood - t.log_likelihood, 4.0 * math.log(p_window), 13
        )
        # Gradient of log P(S): closed form from the normal density.
        z_lo, z_hi = (0.1 - mu) / sigma, (4.0 - mu) / sigma
        g_mu = -(phi(z_hi) - phi(z_lo)) / (sigma * p_window)
        g_sigma = -(z_hi * phi(z_hi) - z_lo * phi(z_lo)) / (sigma * p_window)
        self.assertAlmostEqual(c.d_mu - t.d_mu, 4.0 * g_mu, 12)
        self.assertAlmostEqual(c.d_sigma - t.d_sigma, 4.0 * g_sigma, 12)

    def test_exact_and_censored_closed_forms(self) -> None:
        """Right censoring is log sf; a truncated exact reading is a ratio.

        References:
            [EQ-MEAS-DES-138].

        """
        mu, sigma, c = 0.5, 2.0, 3.0
        z = (c - mu) / sigma
        right = censored_log_likelihood([(c, INF)], mu, sigma)
        close(self, right.log_likelihood, math.log(0.5 * math.erfc(z / SQRT2)), 4e-16)
        x = 4.5
        exact = truncated_log_likelihood([(x, x)], (c, INF), mu, sigma)
        zx = (x - mu) / sigma
        expected = (
            -0.5 * zx * zx
            - math.log(sigma * math.sqrt(2.0 * math.pi))
            - math.log(0.5 * math.erfc(z / SQRT2))
        )
        close(self, exact.log_likelihood, expected, 1e-14)
        self.assertEqual((exact.n_exact, exact.n_interval), (1, 0))

    def test_far_tail_selection_against_oracle(self) -> None:
        """A bin 40 sigma out, selected at 40 sigma: stored 40-digit values.

        References:
            [EQ-MEAS-DES-137], [EQ-MEAS-DES-138].

        """
        bin_ref = lookup(40.0, 41.0, 0.0, 1.0)
        sel_ref = lookup(40.0, INF, 0.0, 1.0)
        t = truncated_log_likelihood([(40.0, 41.0)], (40.0, INF), 0.0, 1.0)
        c = censored_log_likelihood([(40.0, 41.0)], 0.0, 1.0)
        close(self, c.log_likelihood, num(bin_ref, "log_mass"), 3e-14)
        want = num(bin_ref, "log_mass") - num(sel_ref, "log_mass")
        self.assertLess(abs(t.log_likelihood - want), 1e-13)
        self.assertLess(
            abs(t.d_mu - (num(bin_ref, "d_mu") - num(sel_ref, "d_mu"))), 1e-12
        )
        self.assertLess(
            abs(t.d_sigma - (num(bin_ref, "d_sigma") - num(sel_ref, "d_sigma"))),
            1e-10,
        )

    def test_not_representable_observation_gives_minus_infinity(self) -> None:
        """An observation with no representable mass is -inf with NaN gradient.

        References:
            [EQ-MEAS-DES-138].

        """
        res = censored_log_likelihood([(0.0, 1.0), (1e200, 2e200)], 0.0, 1.0)
        self.assertEqual(res.log_likelihood, -INF)
        self.assertEqual(res.status, "unrepresentable")
        self.assertTrue(math.isnan(res.d_mu))

    def test_refusals(self) -> None:
        """Invalid samples, windows and parameters raise ``ValueError``.

        References:
            [EQ-MEAS-DES-138].

        """
        nan = math.nan
        with self.assertRaises(ValueError):
            censored_log_likelihood([], 0.0, 1.0)
        with self.assertRaises(ValueError):
            censored_log_likelihood([(1.0, 0.0)], 0.0, 1.0)
        with self.assertRaises(ValueError):
            censored_log_likelihood([(nan, 1.0)], 0.0, 1.0)
        with self.assertRaises(ValueError):
            censored_log_likelihood([(INF, INF)], 0.0, 1.0)
        with self.assertRaises(ValueError):
            censored_log_likelihood([(0.0, 1.0)], 0.0, 0.0)
        with self.assertRaises(ValueError):
            censored_log_likelihood([(0.0, 1.0)], nan, 1.0)
        with self.assertRaises(ValueError):
            censored_log_likelihood([(0.5, 0.5)], 0.0, -1.0)
        with self.assertRaises(ValueError):
            truncated_log_likelihood([(0.0, 1.0)], (1.0, 1.0), 0.0, 1.0)
        with self.assertRaises(ValueError):
            truncated_log_likelihood([(0.0, 1.0)], (2.0, 1.0), 0.0, 1.0)
        with self.assertRaises(ValueError):
            truncated_log_likelihood([(0.0, 1.0)], (nan, 1.0), 0.0, 1.0)
        with self.assertRaises(ValueError):
            truncated_log_likelihood([(0.0, 1.0)], (0.5, 2.0), 0.0, 1.0)
        with self.assertRaises(ValueError):
            truncated_log_likelihood([(0.0, 1.0)], (-1.0, 0.5), 0.0, 1.0)


class RepairedRegimeTests(unittest.TestCase):
    """Far-tail and narrow-bin repairs of the existing quantizer code."""

    def test_instrument_log_likelihood_far_and_narrow(self) -> None:
        """Instrument log-likelihoods match the references in the repaired regime.

        Before the repair the series beyond 25 sigma was off by up to 9e-12
        and a bin of width 1e-6 sigma had a relative error of 5e-12.

        References:
            [EQ-MEAS-DES-139].

        """
        quantizer = InstrumentQuantizer(step=1.0)
        for sigma in (1.0, 0.5):
            for k in (24, 26, 30, 36, 40, 1000, -26, -30, -36, -40, -1000):
                ref = num(lookup(k - 0.5, k + 0.5, 0.3, sigma), "log_mass")
                got = quantizer.log_likelihood([k], 0.3, sigma)
                self.assertLessEqual(
                    abs(got - ref), 4e-16 * abs(ref) + 2e-14, (k, sigma)
                )
        for step, k in ((1e-2, 31), (1e-3, 302), (1e-6, 300007), (1e-6, 5000000)):
            edges = ((k - 0.5) * step, (k + 0.5) * step)
            ref = num(lookup(edges[0], edges[1], 0.3, 1.0), "log_mass")
            got = InstrumentQuantizer(step=step).log_likelihood([k], 0.3, 1.0)
            self.assertLessEqual(abs(got - ref), 1e-15 * abs(ref) + 1e-15, (step, k))

    def test_wide_bins_and_extreme_scales(self) -> None:
        """Valid wide bins and tiny scales give finite values (no overflow).

        Before the fix these raised ``OverflowError`` (``width**2``) or gave
        NaN with status ``"ok"``.

        References:
            [EQ-MEAS-DES-137].

        """
        half = log_bin_mass(0.0, 1.0, 0.0, 1e-300)
        self.assertEqual(half.status, "ok")
        close(self, half.log_mass, -math.log(2.0), 4e-16)
        close(self, half.d_mu, 2.0 * phi(0.0) / 1e-300, 1e-14)
        far = log_bin_mass(5.0, 1e308, 0.0, 1.0)
        close(self, far.log_mass, Normal(0.0, 1.0).log_sf(5.0), 3e-15)
        close(self, far.log_mass, -15.064998393988725, 3e-15)
        wide = log_bin_mass(0.0, 1e308, 0.0, 1e-10)
        self.assertEqual(wide.status, "ok")
        close(self, wide.log_mass, -math.log(2.0), 4e-16)
        close(self, wide.d_mu, 2.0 * phi(0.0) / 1e-10, 1e-14)
        for sigma in (0.5, 1.0, 1e-3):
            whole = log_bin_mass(-1e308, 1e308, 0.0, sigma)
            self.assertEqual(
                (whole.log_mass, whole.d_mu, whole.d_sigma), (0.0, 0.0, 0.0)
            )
        # Selection windows with a large finite limit.
        window = (0.0, 1e300)
        trunc = truncated_log_likelihood([(1.0, 2.0)], window, 0.0, 1.0)
        cens = censored_log_likelihood([(5.0, 1e308)], 0.0, 1.0)
        mass = big_phi(2.0) - big_phi(1.0)
        close(self, trunc.log_likelihood, math.log(mass) + math.log(2.0), 1e-14)
        close(self, cens.log_likelihood, -15.064998393988725, 3e-15)
        # A bin with a standardized edge between 1e150 and 1.8e154 is still
        # representable; beyond it the status says so.
        self.assertEqual(log_bin_mass(1e154, 2e154, 0.0, 1.0).status, "ok")
        # Base value kept: the log mass is -A^2/2 to ten digits at A = 1.1e154.
        edge = InstrumentQuantizer(step=2.2e154).log_likelihood([1], 0.0, 1.0)
        close(self, edge, -0.5 * 1.1e154 * 1.1e154, 1e-10)
        self.assertEqual(log_bin_mass(1e155, 2e155, 0.0, 1.0).status, "unrepresentable")

    def test_instrument_overflowing_standardized_edge(self) -> None:
        """A scale of 1e-160 no longer overflows the instrument likelihood.

        The base value is ``-1.5407439555097885e287``; the first version of
        the repair raised ``OverflowError`` here.

        References:
            [EQ-MEAS-DES-139].

        """
        mu = math.nextafter(0.5, 0.0)
        ref = num(lookup(0.5, 1.5, mu, 1e-160), "log_mass")
        got = InstrumentQuantizer(step=1.0).log_likelihood([1], mu, 1e-160)
        close(self, got, ref, 1e-15)
        close(self, got, -1.5407439555097885e287, 1e-15)

    def test_instrument_far_edge_beyond_25(self) -> None:
        """Bins with the nearer edge below 25 and the farther one above it.

        The old route evaluates its asymptotic series at the far edge and the
        narrow bin amplifies it: 3.8e-10 absolute at step 0.001, code 25000.

        References:
            [EQ-MEAS-DES-139].

        """
        for step, code in ((1e-3, 25000), (5e-4, 50000), (1e-3, -25000)):
            lo, hi = (code - 0.5) * step, (code + 0.5) * step
            ref = num(lookup(lo, hi, 0.0, 1.0), "log_mass")
            quantizer = InstrumentQuantizer(step=step)
            got = quantizer.log_likelihood([code], 0.0, 1.0)
            self.assertLessEqual(abs(got - ref), 4e-16 * abs(ref) + 2e-14, (step, code))
            p = quantizer.code_probabilities(0.0, 1.0)[code]
            close(self, p, math.exp(ref), 1e-12)

    def test_instrument_values_outside_the_regime_are_unchanged(self) -> None:
        """Bins that are neither far nor narrow keep the previous bits.

        References:
            [EQ-MEAS-DES-139].

        """
        checked = 0
        for step in (1.0, 0.25, 0.05):
            quantizer = InstrumentQuantizer(step=step, code_min=-80, code_max=80)
            for mu, sigma in ((0.3, 1.0), (-1.7, 0.4), (2.0, 3.0), (0.0, 12.0)):
                for k in range(-80, 81):
                    lo, hi = quantizer.edges(k)
                    zl, zh = (lo - mu) / sigma, (hi - mu) / sigma
                    one_tail = not zl < 0.0 < zh
                    near = min(abs(zl), abs(zh)) if one_tail else 0.0
                    far = max(abs(zl), abs(zh))
                    if one_tail and (near >= 25.0 or 25.0 <= far < INF):
                        continue
                    if (zh - zl) * (near + (zh - zl)) <= 1e-2:
                        continue
                    old = old_log_bin_probability(zl, zh)
                    self.assertEqual(quantizer.log_likelihood([k], mu, sigma), old)
                    self.assertEqual(
                        quantizer.code_probabilities(mu, sigma).get(k, math.exp(old)),
                        math.exp(old),
                    )
                    checked += 1
        self.assertGreater(checked, 1000)

    def test_score_far_bins_where_the_probability_underflows(self) -> None:
        """A bin at 38 sigma and beyond has a score, equal to the reference.

        Before the repair the call raised ``ValueError`` (zero probability)
        for these bins although the log mass is an ordinary double.

        References:
            [EQ-MEAS-DES-139].

        """
        model = HeteroscedasticModel(
            mean=lambda t, d: t[0],
            noise_sd=lambda t, d: t[1],
            dimension=2,
            mean_gradient=lambda t, d: (1.0, 0.0),
            noise_gradient=lambda t, d: (0.0, 1.0),
        )
        quantizer = Quantizer(step=1.0)
        for sigma in (1.0, 0.5):
            for k in (5, 20, 30, 38, 40, 1000, -38, -40, -1000):
                ref = lookup(k - 0.5, k + 0.5, 0.3, sigma)
                got = quantized_score(model, (0.3, sigma), (0.0,), (k,), quantizer)
                close(self, got[0], num(ref, "d_mu"), 3e-14)
                close(self, got[1], num(ref, "d_sigma"), 3e-14)

    def test_score_narrow_bins(self) -> None:
        """A converter step of 1e-6 sigma: score from the stored references.

        References:
            [EQ-MEAS-DES-139].

        """
        model = HeteroscedasticModel(
            mean=lambda t, d: t[0],
            noise_sd=lambda t, d: t[1],
            dimension=2,
            mean_gradient=lambda t, d: (1.0, 0.0),
            noise_gradient=lambda t, d: (0.0, 1.0),
        )
        for step, k in ((1e-2, 31), (1e-3, 302), (1e-6, 300007)):
            ref = lookup((k - 0.5) * step, (k + 0.5) * step, 0.3, 1.0)
            got = quantized_score(model, (0.3, 1.0), (0.0,), (k,), Quantizer(step=step))
            close(self, got[0], num(ref, "d_mu"), 1e-13)
            close(self, got[1], num(ref, "d_sigma"), 1e-13)

    def test_score_outside_the_regime_is_unchanged(self) -> None:
        """Bins within 10 sigma that are not narrow keep the previous bits.

        The previous algorithm is replayed from the public bin law.

        References:
            [EQ-MEAS-DES-139].

        """
        model = HeteroscedasticModel(
            mean=lambda t, d: t[0],
            noise_sd=lambda t, d: t[1],
            dimension=2,
            mean_gradient=lambda t, d: (1.0, 0.0),
            noise_gradient=lambda t, d: (0.0, 1.0),
        )
        checked = 0
        for step in (1.0, 0.5):
            quantizer = Quantizer(step=step)
            for mu, sigma in ((0.3, 1.0), (-1.1, 0.6), (2.0, 2.5)):
                law = bin_probabilities(mu, sigma, quantizer, tail=9.0)
                for k, p, d_m, d_s in zip(
                    law.indices, law.probabilities, law.d_mean, law.d_sd, strict=True
                ):
                    z_lo = ((k - 0.5) * step - mu) / sigma
                    z_hi = ((k + 0.5) * step - mu) / sigma
                    near = 0.0 if z_lo < 0.0 < z_hi else min(abs(z_lo), abs(z_hi))
                    if near >= 10.0 or (z_hi - z_lo) * (near + z_hi - z_lo) <= 1e-2:
                        continue
                    got = quantized_score(model, (mu, sigma), (0.0,), (k,), quantizer)
                    self.assertEqual(
                        got, ((d_m * 1.0 + d_s * 0.0) / p, (d_m * 0.0 + d_s * 1.0) / p)
                    )
                    checked += 1
        self.assertGreater(checked, 40)

    def test_score_with_dither_is_untouched(self) -> None:
        """The dithered scores keep taking the old route.

        References:
            [EQ-MEAS-DES-139].

        """
        model = HeteroscedasticModel(
            mean=lambda t, d: t[0],
            noise_sd=lambda t, d: t[1],
            dimension=2,
            mean_gradient=lambda t, d: (1.0, 0.0),
            noise_gradient=lambda t, d: (0.0, 1.0),
        )
        quantizer = Quantizer(step=1.0, dither="non_subtractive", width=0.7)
        law = bin_probabilities(0.3, 1.0, quantizer)
        k = law.indices[len(law.indices) // 2]
        i = law.indices.index(k)
        got = quantized_score(model, (0.3, 1.0), (0.0,), (k,), quantizer)
        p = law.probabilities[i]
        self.assertEqual(
            got,
            (
                (law.d_mean[i] * 1.0 + law.d_sd[i] * 0.0) / p,
                (law.d_mean[i] * 0.0 + law.d_sd[i] * 1.0) / p,
            ),
        )


if __name__ == "__main__":
    unittest.main()
