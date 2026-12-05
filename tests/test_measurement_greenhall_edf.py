"""Tests for the Greenhall-Riley degrees of freedom of stability variances.

Every expected number is printed in the sources, recomputed here from an
independent route, or an analytic identity, with its origin in the test
name or docstring:

- ``GR2004-P274`` is the example table of Greenhall and Riley (2004), Section
  4 (printed p. 274): overlapped Allan variance, white FM, 1025 phase data;
- ``NIST1436-T1`` and ``NIST1436-T4`` are Table 1 and Table 4 of the NIST
  publication on the modified Allan and time variances (white PM, N = 5 to
  1025), read from page images; ``NIST1436-T5`` to ``NIST1436-T8`` are the
  N = 1025 rows of Tables 5 to 8 (flicker PM, white, flicker and random-walk
  FM);
- the coefficient Tables 1 and 2 of the paper are recomputed by numerical
  integration of the paper's own definition (Appendix, p. 275), Table 3 from
  the asymptote ``s_z(0) ~ b0 + b1 ln m``;
- white PM is also computed from the covariance matrix of the filtered
  phase samples (an independent route) and the white-FM nonoverlapped Allan
  case from the lag-1 correlation -1/2.

No fixture of the roadmap oracle file covers this algorithm; the sources
above are the oracle.

References:
    [REF-GREENHALL-RILEY-2004], [REF-WEISS-NIST1436],
    [EQ-MEAS-SIG-040], [EQ-MEAS-SIG-041], [EQ-MEAS-SIG-042],
    [EQ-MEAS-SIG-043], [EQ-MEAS-SIG-044].

"""

from __future__ import annotations

import math
import unittest

import uncertis.measurement.signal.greenhall_edf as greenhall_module
from uncertis.measurement import (
    GREENHALL_KINDS,
    GreenhallEdf,
    allan_edf,
    greenhall_riley_edf,
    greenhall_sw,
    greenhall_sx,
    greenhall_sz,
    stability_variance_edf,
)


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-GREENHALL-RILEY-2004]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


class StoredValueMixin(unittest.TestCase):
    """Assertion against a printed decimal."""

    def assertStored(self, actual: float, text: str, extra: float = 0.0) -> None:
        """Assert ``actual`` equals ``text`` to half a unit of its last digit.

        Args:
            actual: Computed value.
            text: Printed value.
            extra: Additional absolute allowance (zero for the half-unit rule).

        References:
            [REF-GREENHALL-RILEY-2004]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)),
            half_unit(text) + extra,
            msg=f"{actual} vs {text}",
        )


# Section 4 of the paper (p. 274), "new edf" row: overlapped Allan variance,
# white FM, N = 1025, m = 1, 2, 4, ..., 512.
GR_NEW_EDF = ("801", "554", "314", "170.0", "88.5", "44.4", "21.8", "9.83", "4.00", "1")
GR_OLD_EDF = ("682", "584", "354", "186.3", "93.4", "45.8", "21.8", "9.83", "4.01", "1")

# NIST 1436 Table 1 (theoretical columns), N = 1025, m = 1, 2, ..., 256.
NIST_T1_WHPM = ("526.4", "477.4", "298.7", "158.2", "78.96", "38.15", "17.62")
NIST_T1_WHPM += ("7.40", "2.85")
NIST_T1_FLPM = ("589.9", "497.0", "263.1", "128.4", "62.33", "29.85", "13.73")
NIST_T1_FLPM += ("5.74", "2.07")

# NIST 1436 Table 4 (white PM, MDEV and TDEV): (N, m, edf).
NIST_T4 = (
    (5, 1, "1.862"),
    (9, 1, "3.885"),
    (9, 2, "2.636"),
    (17, 1, "7.988"),
    (17, 2, "6.216"),
    (17, 4, "2.951"),
    (33, 1, "16.21"),
    (33, 2, "13.66"),
    (33, 4, "7.293"),
    (33, 8, "3.011"),
    (65, 1, "32.67"),
    (65, 2, "28.61"),
    (65, 4, "16.64"),
    (65, 8, "7.508"),
    (65, 16, "2.970"),
    (129, 1, "65.58"),
    (129, 2, "58.53"),
    (129, 4, "35.43"),
    (129, 8, "17.49"),
    (129, 16, "7.488"),
    (129, 32, "2.920"),
    (257, 1, "131.4"),
    (257, 2, "118.4"),
    (257, 4, "73.04"),
    (257, 8, "37.57"),
    (257, 16, "17.64"),
    (257, 32, "7.444"),
    (257, 64, "2.885"),
    (513, 1, "263.1"),
    (513, 2, "238.1"),
    (513, 4, "148.3"),
    (513, 8, "77.76"),
    (513, 16, "38.07"),
    (513, 32, "17.64"),
    (513, 64, "7.414"),
    (513, 128, "2.864"),
    (1025, 1, "526.4"),
    (1025, 2, "477.4"),
    (1025, 4, "298.7"),
    (1025, 8, "158.2"),
    (1025, 16, "78.96"),
    (1025, 32, "38.15"),
    (1025, 64, "17.62"),
    (1025, 128, "7.396"),
    (1025, 256, "2.854"),
)

# NIST 1436 Tables 5 to 8, N = 1025, m = 1, 2, 4, ..., 256: flicker PM, white
# FM, flicker FM and random-walk FM.
NIST_N1025 = {
    1: ("589.9", "497", "263.1", "128.4", "62.33", "29.85", "13.73", "5.740", "2.073"),
    0: (
        "682.2",
        "515.7",
        "252.5",
        "122.7",
        "59.85",
        "28.72",
        "13.21",
        "5.498",
        "1.807",
    ),
    -1: (
        "829.4",
        "524.1",
        "246.2",
        "119.8",
        "58.46",
        "28.04",
        "12.87",
        "5.318",
        "1.564",
    ),
    -2: (
        "1023",
        "441.8",
        "200.5",
        "97.16",
        "47.34",
        "22.65",
        "10.33",
        "4.196",
        "1.288",
    ),
}
POWERS = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def simpson(fun, lo: float, hi: float, n: int = 400) -> float:  # type: ignore[no-untyped-def]
    """Return the composite Simpson integral of ``fun`` on ``[lo, hi]``.

    Args:
        fun: Integrand.
        lo: Lower limit.
        hi: Upper limit.
        n: Even number of panels.

    Returns:
        The integral.

    References:
        [REF-GREENHALL-RILEY-2004]. No mathematical equation is evaluated.

    """
    h = (hi - lo) / n
    total = fun(lo) + fun(hi)
    for i in range(1, n):
        total += fun(lo + i * h) * (4.0 if i % 2 else 2.0)
    return total * h / 3.0


def white_pm_edf(d: int, m: int, n: int, modified: bool, overlapped: bool) -> float:
    """Return the degrees of freedom of white PM from the filter covariance.

    The phase samples are independent with unit variance; ``z`` is the
    d-th difference (stride ``m`` samples) of the sample or, for the
    modified variance, of the ``m``-sample sum. Then ``E V = sum c^2`` and
    ``var V = 2 / M^2 sum cov(z_a, z_b)^2`` for Gaussian samples, the
    definition (1) of the paper, evaluated without Eq. (6).

    Args:
        d: Order of the difference.
        m: Averaging factor.
        n: Number of phase data.
        modified: Use the averaged-phase filter.
        overlapped: Use stride one sample instead of ``m``.

    Returns:
        ``2 (E V)^2 / var V``.

    References:
        [REF-GREENHALL-RILEY-2004]. No mathematical equation is evaluated.

    """
    width = m if modified else 1
    taps: dict[int, float] = {}
    for k in range(d + 1):
        sign = (-1.0) ** k * math.comb(d, k)
        for i in range(width):
            taps[k * m + i] = taps.get(k * m + i, 0.0) + sign
    length = max(taps) + 1
    stride = 1 if overlapped else m
    count = 1 + (n - length) // stride
    shift_cov = {}
    for shift in range(-length, length + 1):
        shift_cov[shift] = sum(c * taps.get(i + shift, 0.0) for i, c in taps.items())
    var_sum = 0.0
    for a in range(count):
        for b in range(count):
            var_sum += shift_cov.get((b - a) * stride, 0.0) ** 2
    var_v = 2.0 * var_sum / count**2
    return 2.0 * shift_cov[0] ** 2 / var_v


class PrintedExampleTests(StoredValueMixin):
    """Section 4 of the paper (p. 274)."""

    def test_gr2004_p274_new_edf_row(self) -> None:
        """GR2004-P274: overlapped Allan, white FM, N = 1025, ten m values."""
        for i, text in enumerate(GR_NEW_EDF):
            m = 2**i
            with self.subTest(m=m):
                value = greenhall_riley_edf(0, 2, m, 1025).edf
                # m = 4: the paper prints 314, the algorithm gives 313.4749
                # (it rounds to 313); every other entry is within half a unit.
                self.assertStored(value, text, extra=0.03 if m == 4 else 0.0)

    def test_gr2004_p274_m4_entry_is_not_reproduced_to_the_print(self) -> None:
        """GR2004-P274: the printed 314 is 0.525 above the computed value."""
        value = greenhall_riley_edf(0, 2, 4, 1025).edf
        self.assertAlmostEqual(value, 313.4748673498737, places=9)
        self.assertGreater(abs(value - 314.0), 0.5)

    def test_gr2004_p274_branches(self) -> None:
        """The large-m entries come from Table 2, the last from M = 1."""
        self.assertEqual(greenhall_riley_edf(0, 2, 64, 1025).branch, "case 2: table")
        self.assertEqual(greenhall_riley_edf(0, 2, 512, 1025).n_terms, 1)
        self.assertEqual(greenhall_riley_edf(0, 2, 512, 1025).edf, 1.0)

    def test_gr2004_p274_old_row_and_sp1065_table5(self) -> None:
        """The printed old row agrees with the SP 1065 Table 5 formula.

        The old results are from Greenhall (1991), not from the handbook, so
        the comparison is to 0.5 % for ``m <= 32``; larger ``m`` differ more
        and are left out.
        """
        for i, text in enumerate(GR_OLD_EDF[:6]):
            m = 2**i
            with self.subTest(m=m):
                value = allan_edf(1025, m, 0)
                self.assertLess(abs(value / float(text) - 1.0), 0.005)

    def test_gr2004_new_edf_differs_from_sp1065_at_m1(self) -> None:
        """The paper says the new and old edf differ for small m (p. 274)."""
        new = greenhall_riley_edf(0, 2, 1, 1025).edf
        self.assertGreater(new / allan_edf(1025, 1, 0), 1.15)


class Nist1436Tests(StoredValueMixin):
    """NIST 1436 values for the modified Allan and time variances."""

    def test_nist1436_t1_white_pm_theoretical(self) -> None:
        """NIST1436-T1: white PM, N = 1025, to the printed digits."""
        for m, text in zip(POWERS, NIST_T1_WHPM, strict=True):
            with self.subTest(m=m):
                value = greenhall_riley_edf(2, 2, m, 1025, modified=True).edf
                self.assertStored(value, text, extra=1e-3)

    def test_nist1436_t4_white_pm_all_rows(self) -> None:
        """NIST1436-T4: 45 rows, N = 5 to 1025, with the exact sum.

        With ``j_max = 1000`` the full version sums every term and matches the
        printed four significant digits to half a unit (plus 1e-4 for the
        last rounding of 2.8535).
        """
        for n, m, text in NIST_T4:
            with self.subTest(n=n, m=m):
                value = greenhall_riley_edf(2, 2, m, n, modified=True, j_max=1000).edf
                self.assertStored(value, text, extra=1e-4)

    def test_nist1436_t4_default_j_max_within_five_in_ten_thousand(self) -> None:
        """NIST1436-T4 with ``J_max = 100``: tables cost at most 3.5e-4."""
        for n, m, text in NIST_T4:
            with self.subTest(n=n, m=m):
                value = greenhall_riley_edf(2, 2, m, n, modified=True).edf
                self.assertLess(abs(value / float(text) - 1.0), 5e-4)

    def test_nist1436_t1_flicker_pm_large_m(self) -> None:
        """NIST1436-T1: flicker PM agrees to 1 % for m >= 16, not below."""
        for m, text in zip(POWERS, NIST_T1_FLPM, strict=True):
            value = greenhall_riley_edf(1, 2, m, 1025, modified=True).edf
            if m >= 16:
                with self.subTest(m=m):
                    self.assertLess(abs(value / float(text) - 1.0), 0.01)
        small = greenhall_riley_edf(1, 2, 1, 1025, modified=True).edf
        self.assertGreater(abs(small / 589.9 - 1.0), 0.05)

    def test_nist1436_t5_to_t8_n1025_large_m(self) -> None:
        """NIST1436-T5 to T8: N = 1025 rows agree to 1 % for m >= 16.

        The model of the paper (p. 274) differs from the older one used for
        the NIST tables at small m for the noises other than white PM.
        """
        for alpha, texts in NIST_N1025.items():
            for m, text in zip(POWERS, texts, strict=True):
                if m < 16:
                    continue
                with self.subTest(alpha=alpha, m=m):
                    value = greenhall_riley_edf(alpha, 2, m, 1025, modified=True).edf
                    self.assertLess(abs(value / float(text) - 1.0), 0.01)

    def test_tvar_has_the_edf_of_mvar(self) -> None:
        """NIST1436 gives MDEV and TDEV one table: TVAR = tau^2 MVAR / 3."""
        for alpha in (2, 0, -2):
            tvar = stability_variance_edf("tvar", alpha, 8, 600)
            mvar = stability_variance_edf("mvar", alpha, 8, 600)
            self.assertEqual(tvar.edf, mvar.edf)


class IndependentWhitePmTests(unittest.TestCase):
    """White PM from the covariance of the filtered phase samples."""

    def test_white_pm_covariance_route_all_estimators(self) -> None:
        """Exact agreement, relative 1e-9, for d = 1, 2, 3 and both strides."""
        cases = 0
        for d in (1, 2, 3):
            for m in (2, 3, 4):
                for modified in (False, True):
                    for overlapped in (False, True):
                        length = (m if modified else 1) + m * d
                        for n in (length, length + 1, length + 7, length + 40):
                            expected = white_pm_edf(d, m, n, modified, overlapped)
                            got = greenhall_riley_edf(
                                2, d, m, n, modified=modified, overlapped=overlapped
                            ).edf
                            cases += 1
                            self.assertAlmostEqual(got / expected, 1.0, delta=1e-9)
        self.assertEqual(cases, 144)

    def test_white_pm_simplified_equals_full(self) -> None:
        """For white PM the truncated sum is exact when J is not cut."""
        for modified in (False, True):
            full = greenhall_riley_edf(2, 2, 3, 60, modified=modified)
            simple = greenhall_riley_edf(
                2, 2, 3, 60, modified=modified, version="simplified"
            )
            self.assertAlmostEqual(full.edf / simple.edf, 1.0, delta=1e-9)

    def test_case4_closed_form_equals_a0_a1_form_for_large_r(self) -> None:
        """Section 3.6.4: the sum to d reproduces ``(a0 - a1 / r) / M``."""
        for d in (1, 2, 3):
            c2 = math.comb(2 * d, d) ** 2
            a0 = math.comb(4 * d, 2 * d) / c2
            a1 = d / 2.0
            self.assertAlmostEqual(a0, {1: 1.5, 2: 35 / 18, 3: 2.31}[d], places=12)
            self.assertAlmostEqual(a1, {1: 0.5, 2: 1.0, 3: 1.5}[d], places=12)
            for r in (d + 0.5, d + 3.0, 20.0):
                acc = sum(
                    (1.0 - k / r) * math.comb(2 * d, d - k) ** 2
                    for k in range(1, d + 1)
                )
                self.assertAlmostEqual(
                    1.0 + 2.0 / c2 * acc, a0 - a1 / r, delta=1e-12 * a0
                )


class AnalyticWhiteFmTests(unittest.TestCase):
    """White FM, nonoverlapped Allan variance, from the lag-1 correlation."""

    def test_white_fm_noe_allan_matches_two_m_squared_formula(self) -> None:
        """Eq. (6) with ``rho(1) = -1/2`` gives ``edf = 2 M^2 / (3 M - 1)``.

        The correlation is read from ``s_z`` itself (``s_z(1) / s_z(0) =
        -1/2`` and ``s_z(2) = 0`` for ``F = inf``); the closed form is then
        recomputed here from Eq. (6).
        """
        self.assertAlmostEqual(
            greenhall_sz(1.0, math.inf, 0, 2) / greenhall_sz(0.0, math.inf, 0, 2),
            -0.5,
            delta=1e-14,
        )
        self.assertEqual(greenhall_sz(2.0, math.inf, 0, 2), 0.0)
        for m, n in ((64, 1409), (100, 901), (64, 321)):
            got = greenhall_riley_edf(0, 2, m, n, overlapped=False)
            terms = got.n_terms
            inverse = (1.0 / terms) * (1.0 + 2.0 * 0.25 * (1.0 - 1.0 / terms))
            self.assertAlmostEqual(got.edf, 1.0 / inverse, delta=1e-12 * got.edf)
            self.assertAlmostEqual(
                got.edf, 2.0 * terms**2 / (3.0 * terms - 1.0), delta=1e-12 * got.edf
            )


class CoefficientTableTests(unittest.TestCase):
    """Tables 1 to 3 against the paper's own definition (Appendix, p. 275)."""

    @staticmethod
    def _a_pair(f: float, alpha: int, d: int) -> tuple[float, float]:
        """Return ``(a0, a1)`` by integrating ``s_z^2 / s_z^2(0)`` on [0, d+1].

        Args:
            f: Filter factor (1 or ``math.inf``).
            alpha: Frequency-noise exponent.
            d: Order of the difference.

        Returns:
            ``2 int s^2 dt / s0^2`` and ``2 int t s^2 dt / s0^2``.

        References:
            [REF-GREENHALL-RILEY-2004]. No mathematical equation is evaluated.

        """
        s0 = greenhall_sz(0.0, f, alpha, d) ** 2
        a0 = a1 = 0.0
        for k in range(d + 1):
            a0 += simpson(lambda t: greenhall_sz(t, f, alpha, d) ** 2, k, k + 1)
            a1 += simpson(lambda t: t * greenhall_sz(t, f, alpha, d) ** 2, k, k + 1)
        return 2.0 * a0 / s0, 2.0 * a1 / s0

    def test_table1_modified_variances(self) -> None:
        """Table 1: all 15 printed pairs, to half a unit of the last digit."""
        table = greenhall_module._TABLE_1
        self.assertEqual(len(table), 15)
        for (alpha, d), (p0, p1) in table.items():
            a0, a1 = self._a_pair(1.0, alpha, d)
            with self.subTest(alpha=alpha, d=d):
                self.assertAlmostEqual(a0, p0, delta=5.0e-4)
                self.assertAlmostEqual(a1, p1, delta=5.0e-4)

    def test_table2_unmodified_fm_variances(self) -> None:
        """Table 2, ``alpha <= 0``: the ``F = inf`` limit gives the pairs."""
        table = greenhall_module._TABLE_2
        count = 0
        for (alpha, d), (p0, p1) in table.items():
            if alpha > 0:
                continue
            a0, a1 = self._a_pair(math.inf, alpha, d)
            count += 1
            with self.subTest(alpha=alpha, d=d):
                self.assertAlmostEqual(a0, p0, delta=5.0e-4)
                self.assertAlmostEqual(a1, p1, delta=5.0e-4)
        self.assertEqual(count, 9)

    def test_table2_white_pm_is_the_closed_form(self) -> None:
        """Table 2, ``alpha = 2``: ``a0 = C(4d, 2d) / C(2d, d)^2``, ``a1 = d/2``."""
        for d in (1, 2, 3):
            a0, a1 = greenhall_module._TABLE_2[(2, d)]
            c2 = math.comb(2 * d, d) ** 2
            self.assertAlmostEqual(a0, math.comb(4 * d, 2 * d) / c2, places=12)
            self.assertAlmostEqual(a1, d / 2.0, places=12)

    def test_table3_log_asymptote_of_flicker_pm(self) -> None:
        """Table 3: ``s_z(0, m, 1, d) = b0 + b1 ln m`` to 0.02 % at m = 1000.

        The caption prints "FLFM (alpha = 1)"; the exponent is flicker PM.
        """
        for d, (b0, b1) in greenhall_module._TABLE_3.items():
            for m in (100, 1000, 10000):
                value = greenhall_sz(0.0, float(m), 1, d)
                with self.subTest(d=d, m=m):
                    self.assertAlmostEqual(
                        value / (b0 + b1 * math.log(m)), 1.0, delta=2e-4
                    )

    def test_full_version_close_to_the_truncated_sum(self) -> None:
        """Section 6: the tables cost "a few percent" at most (here 2 %)."""
        worst = 0.0
        for alpha in (2, 1, 0, -1, -2, -3, -4):
            for d in (1, 2, 3):
                if alpha + 2 * d <= 1:
                    continue
                for modified in (False, True):
                    for m, n in ((64, 3000), (200, 3000), (200, 1500)):
                        full = greenhall_riley_edf(alpha, d, m, n, modified=modified)
                        simple = greenhall_riley_edf(
                            alpha, d, m, n, modified=modified, version="simplified"
                        )
                        worst = max(worst, abs(full.edf / simple.edf - 1.0))
        self.assertLess(worst, 0.02)


class FunctionTests(unittest.TestCase):
    """Eq. (7) to Eq. (9) and the validation of inputs."""

    def test_sw_values_of_eq7(self) -> None:
        """Eq. (7) at t = -3, 0 and 2 for the seven exponents."""
        for alpha, f in (
            (2, lambda t: -abs(t)),
            (1, lambda t: t * t * math.log(abs(t))),
            (0, lambda t: abs(t) ** 3),
            (-1, lambda t: -(t**4) * math.log(abs(t))),
            (-2, lambda t: -(abs(t) ** 5)),
            (-3, lambda t: t**6 * math.log(abs(t))),
            (-4, lambda t: abs(t) ** 7),
        ):
            for t in (-3.0, 2.0):
                self.assertEqual(greenhall_sw(t, alpha), f(t))
            self.assertEqual(greenhall_sw(0.0, alpha), 0.0)

    def test_sz_printed_expansions_equal_the_binomial_form(self) -> None:
        """Eq. (9): the printed weights are ``(-1)^k C(2d, d + k)``."""
        for d in (1, 2, 3):
            for f in (1.0, 3.0, math.inf):
                t = 0.37
                binomial = sum(
                    (-1.0) ** k * math.comb(2 * d, d + k) * greenhall_sx(t + k, f, 0)
                    for k in range(-d, d + 1)
                )
                self.assertAlmostEqual(
                    greenhall_sz(t, f, 0, d),
                    binomial,
                    delta=1e-12 * (1 + abs(binomial)),
                )

    def test_sx_limit_is_the_second_difference_limit(self) -> None:
        """Eq. (8): ``s_x(t, F, alpha) / c -> s_w(t, alpha + 2)`` as F grows.

        ``-s_w''`` of ``-|t|^5`` is ``20 |t|^3``, so the constant is 20 and
        ``s_x(t, F, -2) / 20`` tends to ``s_w(t, 0) = |t|^3``.
        """
        t = 1.3
        self.assertEqual(greenhall_sx(t, math.inf, -2), greenhall_sw(t, 0))
        self.assertAlmostEqual(
            greenhall_sx(t, 1.0e3, -2) / 20.0 / abs(t) ** 3, 1.0, delta=1e-5
        )

    def test_m_and_j_of_eqs_11_and_12(self) -> None:
        """Eq. (11) and (12): ``M = 1 + floor(S (N - L) / m)``."""
        got = greenhall_riley_edf(0, 2, 8, 1025)
        self.assertEqual((got.n_terms, got.j_terms), (1 + (1025 - 17), 24))
        got = greenhall_riley_edf(0, 2, 8, 1025, overlapped=False)
        self.assertEqual((got.n_terms, got.j_terms), (1 + (1025 - 17) // 8, 3))
        got = greenhall_riley_edf(0, 2, 8, 1025, modified=True)
        self.assertEqual(got.n_terms, 1 + (1025 - 24))

    def test_named_kinds_map_to_d_and_filter(self) -> None:
        """AVAR d=2, HVAR d=3, MVAR and MHVAR use the averaged filter."""
        self.assertEqual(
            GREENHALL_KINDS, ("d1var", "avar", "hvar", "mvar", "tvar", "mhvar")
        )
        a = stability_variance_edf("avar", 0, 4, 200)
        self.assertEqual(a.edf, greenhall_riley_edf(0, 2, 4, 200).edf)
        h = stability_variance_edf("hvar", -2, 4, 200)
        self.assertEqual(h.edf, greenhall_riley_edf(-2, 3, 4, 200).edf)
        mh = stability_variance_edf("mhvar", 0, 4, 200, overlapped=False)
        self.assertEqual(
            mh.edf,
            greenhall_riley_edf(0, 3, 4, 200, modified=True, overlapped=False).edf,
        )
        self.assertIsInstance(a, GreenhallEdf)
        self.assertEqual(a.noise, "WHFM")

    def test_refusals(self) -> None:
        """Inputs outside the paper's domain raise ``ValueError``."""
        bad = (
            lambda: greenhall_riley_edf(3, 2, 2, 100),
            lambda: greenhall_riley_edf(0, 4, 2, 100),
            lambda: greenhall_riley_edf(-1, 1, 2, 100),  # alpha + 2 d = 1
            lambda: greenhall_riley_edf(0, 2, 0, 100),
            lambda: greenhall_riley_edf(0, 2, 10, 20),  # N < L
            lambda: greenhall_riley_edf(0, 2, 2, 100, version="x"),
            lambda: greenhall_riley_edf(0, 2, 2, 100, j_max=3),
            lambda: stability_variance_edf("theo1", 0, 2, 100),
            lambda: greenhall_sx(0.0, -1.0, 0),
            lambda: greenhall_sx(0.0, math.inf, 1),
            lambda: greenhall_sz(0.0, 1.0, 0, 4),
            lambda: greenhall_sw(0.0, 5),
            lambda: greenhall_riley_edf(2, 1, True, 100),  # type: ignore[arg-type]
        )
        for call in bad:
            with self.assertRaises(ValueError):
                call()

    def test_empty_table_cell_is_refused(self) -> None:
        """Table 1 prints no entry for d = 1, alpha = -1 (alpha + 2d = 1)."""
        with self.assertRaises(ValueError):
            greenhall_module._table_pair(greenhall_module._TABLE_1, -1, 1, "Table 1")


if __name__ == "__main__":
    unittest.main()
