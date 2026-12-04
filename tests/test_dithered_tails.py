"""Tests for the dithered quantizer in the far tails (ADR-0375).

Expected values come from independent routes: 40-digit mpmath references
stored by ``tools/oracles/generate_dithered_tail_oracles.py`` (the closed form
of the box-smoothed normal law at two precisions, a quadrature of its density
and a numerical derivative), exact sums over all codes of a quantizer, the
normalisation of the bin masses in log space, a frozen copy of the base closed
form for the bit-for-bit statements and stored ``float.hex`` literals of the
base results. Nothing is compared with the routine under test except where a
test says it is a consistency check.

References:
    [EQ-MEAS-DES-131], [EQ-MEAS-DES-134], [EQ-MEAS-DES-142].

"""

from __future__ import annotations

import json
import math
import unittest
from functools import cache
from pathlib import Path
from typing import Any

from probstat.design import (
    HeteroscedasticModel,
    Quantizer,
    bin_probabilities,
    quantized_point_information,
    quantized_score,
)

DATA = json.loads(
    (Path(__file__).parent / "data" / "dithered_tail_oracles.json").read_text(
        encoding="utf-8"
    )
)
RECORDS: list[dict[str, str]] = DATA["records"]
INFORMATION: list[dict[str, str]] = DATA["information"]
# A dithered bin is evaluated by the box integrals when its nearer corner
# is at least four standard deviations from the mean and the closed form has
# lost at least two digits: ``(1 - exp(-a Q)) (1 - exp(-a W)) <= 1e-2 a^2`` for
# the distance ``a``, the box side ``Q`` and the dither width ``W`` in standard
# units. The bin law of ``bin_probabilities`` uses them only from ten standard
# deviations (a fine quantizer has thousands of bins between four and ten).
# Every other bin keeps the base expression.
MIN_CORNER = 4.0
FAR_CORNER = 10.0
LOSS = 1e-2

MODEL = HeteroscedasticModel(
    mean=lambda t, d: t[0],
    noise_sd=lambda t, d: t[1],
    dimension=2,
    mean_gradient=lambda t, d: (1.0, 0.0),
    noise_gradient=lambda t, d: (0.0, 1.0),
)


def num(record: dict[str, str], key: str) -> float:
    """Return a stored decimal string as a float.

    References:
        [EQ-MEAS-DES-142]. No mathematical equation is evaluated.

    """
    return float(record[key])


def rel(got: float, ref: float) -> float:
    """Return the relative error of ``got`` against ``ref``.

    References:
        [EQ-MEAS-DES-142]. No mathematical equation is evaluated.

    """
    if ref == 0.0:
        return abs(got)
    return abs(got - ref) / abs(ref)


def corner(lo: float, hi: float, w: float, mu: float, sigma: float) -> float:
    """Return the standardized corner nearest to the mean (after reflection).

    References:
        [EQ-MEAS-DES-142]. No mathematical equation is evaluated.

    """
    if 0.5 * lo + 0.5 * hi > mu:
        hi, mu = -lo, -mu
    return ((hi - mu) + 0.5 * w) / sigma


def in_regime(lo: float, hi: float, w: float, mu: float, sigma: float) -> bool:
    """Return whether the box integrals are used (the rule of the ADR).

    References:
        [EQ-MEAS-DES-142].

    """
    a = -corner(lo, hi, w, mu, sigma)
    if a < MIN_CORNER:
        return False
    box = -math.expm1(-a * (hi - lo) / sigma) * -math.expm1(-a * w / sigma)
    return box <= LOSS * a * a


def old_bin(
    mean: float, sd: float, q: float, w: float, k: int
) -> tuple[float, float, float]:
    """Return the closed form of the base route for bin ``k``.

    A frozen copy of the base ``_bin_arrays`` for a dithered quantizer: the
    bin is reflected so that its centre is not above the mean, and the mass
    is ``sd/w`` times the signed sum of ``Psi`` at the four corners.

    References:
        [EQ-MEAS-DES-131].

    """
    inv = 1.0 / math.sqrt(2.0 * math.pi)

    def cdf(x: float) -> float:
        """Return the standard normal distribution function.

        References:
            [EQ-MEAS-DES-130].

        """
        return 0.5 * math.erfc(-x / math.sqrt(2.0))

    def pdf(x: float) -> float:
        """Return the standard normal density.

        References:
            [EQ-MEAS-DES-130].

        """
        return inv * math.exp(-0.5 * x * x)

    mirror = k * q > mean
    kk = -k if mirror else k
    mm = -mean if mirror else mean
    lo = (kk - 0.5) * q
    hi = (kk + 0.5) * q
    h = 0.5 * w
    xs = [(c - mm) / sd for c in (hi + h, hi - h, lo + h, lo - h)]
    signs = (1.0, -1.0, -1.0, 1.0)
    p = (
        sd
        * math.fsum(s * (x * cdf(x) + pdf(x)) for s, x in zip(signs, xs, strict=True))
        / w
    )
    d_m = math.fsum(-s * cdf(x) for s, x in zip(signs, xs, strict=True)) / w
    d_s = math.fsum(s * pdf(x) for s, x in zip(signs, xs, strict=True)) / w
    if mirror:
        d_m = -d_m
    return p, d_m, d_s


# Base results (``float.hex``) of ordinary bins, all with the nearer corner
# within nine standard deviations: (mu, sd, step, width, k, p, d p/d mu,
# d p/d sigma). They come from the base commit's ``bin_probabilities``; the
# mass and the derivatives use ``erfc`` and ``exp`` of the C library, so they
# are compared at 1e-12 (the base closed form itself has lost about two digits
# at the farthest of them) and not bit for bit.
BASE_BINS = (
    (
        0.3,
        1.0,
        1.0,
        1.0,
        -9,
        "0x1.c21d190d90a62p-58",
        "-0x1.dfffe124eccd2p-55",
        "0x1.f9042f4116637p-52",
    ),
    (
        0.3,
        1.0,
        1.0,
        1.0,
        -3,
        "0x1.bece5a57a7ad5p-9",
        "-0x1.40017b562ccb1p-7",
        "0x1.984be1657dd46p-6",
    ),
    (
        0.3,
        1.0,
        1.0,
        1.0,
        4,
        "0x1.086091925cc9fp-10",
        "0x1.aa55aabb66652p-9",
        "0x1.39d7f0d614f2fp-7",
    ),
    (
        0.3,
        1.0,
        1.0,
        1.0,
        10,
        "0x1.b71ce7e1f09e8p-63",
        "0x1.e9af840819041p-60",
        "0x1.0db109ed35e61p-56",
    ),
    (
        -0.4,
        0.7,
        0.5,
        2.0,
        -15,
        "0x1.81d704b5115bap-60",
        "-0x1.27c8ca970c91dp-56",
        "0x1.393f3391bdf2ep-53",
    ),
    (
        -0.4,
        0.7,
        0.5,
        2.0,
        -5,
        "0x1.fb1233935dc44p-7",
        "-0x1.5dd162cacd104p-5",
        "0x1.0777d99815412p-4",
    ),
    (
        -0.4,
        0.7,
        0.5,
        2.0,
        5,
        "0x1.009acba8d041ap-10",
        "0x1.0ad2ca3e6e2d8p-8",
        "0x1.5bd29fd70b1dbp-7",
    ),
    (
        -0.4,
        0.7,
        0.5,
        2.0,
        14,
        "0x1.1cd1564e3f903p-65",
        "0x1.c9f6babcf73b2p-62",
        "0x1.fd3e9e1f3dfd9p-59",
    ),
    (
        1.1,
        2.5,
        0.25,
        0.25,
        -86,
        "0x1.69c4ece677760p-64",
        "-0x1.4680911e8661ap-62",
        "0x1.6bd39c43f8729p-59",
    ),
    (
        1.1,
        2.5,
        0.25,
        0.25,
        -26,
        "0x1.9eaa84eb76740p-12",
        "-0x1.f76555e8f48f8p-12",
        "0x1.548c0a17530f8p-10",
    ),
    (
        1.1,
        2.5,
        0.25,
        0.25,
        35,
        "0x1.862ac3f3f28a0p-12",
        "0x1.dcc54c2ade860p-12",
        "0x1.452bd9e92d208p-10",
    ),
    (
        1.1,
        2.5,
        0.25,
        0.25,
        95,
        "0x1.2df67a48a3718p-64",
        "0x1.1121038ac1d18p-62",
        "0x1.310ac0e467128p-59",
    ),
    (
        0.0,
        1.0,
        3.0,
        0.5,
        -3,
        "0x1.e96200625cea0p-45",
        "-0x1.cae59f2dfff1cp-42",
        "0x1.a6e0164de9f4ep-39",
    ),
    (
        0.0,
        1.0,
        3.0,
        0.5,
        -1,
        "0x1.19e50e305813bp-4",
        "-0x1.0c9e9af906b2dp-3",
        "0x1.8a905bd3acd36p-3",
    ),
    (
        0.0,
        1.0,
        3.0,
        0.5,
        2,
        "0x1.190eab5f65ce5p-18",
        "0x1.44850e9863502p-16",
        "0x1.661a342ba6a64p-14",
    ),
    (
        0.0,
        1.0,
        3.0,
        0.5,
        3,
        "0x1.e96200625cea0p-45",
        "0x1.cae59f2dfff1cp-42",
        "0x1.a6e0164de9f4ep-39",
    ),
    (
        0.2,
        0.4,
        0.05,
        0.2,
        -70,
        "0x1.164b04b04dd41p-65",
        "-0x1.8b5df194cd171p-61",
        "0x1.bbf99af969f0bp-58",
    ),
    (
        0.2,
        0.4,
        0.05,
        0.2,
        -21,
        "0x1.b32f1d61080f9p-12",
        "-0x1.a001949855125p-9",
        "0x1.1cced4a3d40d9p-7",
    ),
    (
        0.2,
        0.4,
        0.05,
        0.2,
        29,
        "0x1.b32f1d6108178p-12",
        "0x1.a00194985513bp-9",
        "0x1.1cced4a3d40efp-7",
    ),
    (
        0.2,
        0.4,
        0.05,
        0.2,
        78,
        "0x1.164b04b04e4c6p-65",
        "0x1.8b5df194cd1e8p-61",
        "0x1.bbf99af969fb2p-58",
    ),
)


def far_records() -> list[dict[str, str]]:
    """Return the stored records whose code is a bin of a quantizer.

    References:
        [EQ-MEAS-DES-142]. No mathematical equation is evaluated.

    """
    return [r for r in RECORDS if r["k"] is not None]


@cache
def cached_law(mu: float, sigma: float, step: float, w: float) -> Any:
    """Return the bin law of a non-subtractive quantizer, computed once.

    Args:
        mu: Mean of the Gaussian.
        sigma: Standard deviation of the Gaussian.
        step: Quantizer step.
        w: Dither width.

    Returns:
        The ``bin_probabilities`` result for these parameters.

    References:
        [EQ-MEAS-DES-142].

    """
    quantizer = Quantizer(step=step, dither="non_subtractive", width=w)
    return bin_probabilities(mu, sigma, quantizer)


class DefectOnTheBase(unittest.TestCase):
    """Statements about the public routines that fail on the base commit."""

    def test_score_of_a_far_observed_bin_exists(self) -> None:
        """The score of a bin 38, 40 and 1000 sigma away has the stored value.

        The base raised ``ValueError`` (zero probability) from 38 sigma on
        although the log mass is an ordinary double.

        References:
            [EQ-MEAS-DES-142].

        """
        checked = 0
        for record in far_records():
            k = record["k"]
            assert k is not None
            mu, sigma = float(record["mu"]), float(record["sigma"])
            step, w = float(record["step"]), float(record["w"])
            if corner(float(record["lo"]), float(record["hi"]), w, mu, sigma) > -38.0:
                continue
            quantizer = Quantizer(step=step, dither="non_subtractive", width=w)
            got = quantized_score(MODEL, (mu, sigma), (0.0,), (int(k),), quantizer)
            self.assertLess(rel(got[0], num(record, "d_mu")), 2e-14)
            self.assertLess(rel(got[1], num(record, "d_sigma")), 2e-14)
            checked += 1
        self.assertGreater(checked, 100)

    def test_bin_law_far_from_the_mean_has_the_stored_masses(self) -> None:
        """The mass and derivatives of a bin 15 to 36 sigma away are accurate.

        The base closed form loses five digits there (``1.6e-11`` at 20
        standard deviations for step and width one).

        References:
            [EQ-MEAS-DES-142].

        """
        checked = 0
        for record in far_records():
            k = int(record["k"] or 0)
            mu, sigma = float(record["mu"]), float(record["sigma"])
            step, w = float(record["step"]), float(record["w"])
            c = corner(float(record["lo"]), float(record["hi"]), w, mu, sigma)
            if not -37.0 < c <= -15.0:
                continue
            law = cached_law(mu, sigma, step, w)
            if k not in law.indices:
                continue
            i = law.indices.index(k)
            mass = num(record, "mass")
            self.assertLess(rel(law.probabilities[i], mass), 3e-14)
            self.assertLess(rel(law.d_mean[i], mass * num(record, "d_mu")), 3e-14)
            self.assertLess(rel(law.d_sd[i], mass * num(record, "d_sigma")), 3e-14)
            checked += 1
        # Only 15..36 sigma bins inside the law's 9 sigma + box reach qualify.
        self.assertGreaterEqual(checked, 8)

    def test_the_stated_losses_of_the_old_route(self) -> None:
        """Document the loss of the closed form (it is not a test of the code).

        The frozen base closed form is compared with the stored references: it
        keeps about nine digits at 20 standard deviations and about six at 36.

        References:
            [EQ-MEAS-DES-131], [EQ-MEAS-DES-142].

        """
        for record in far_records():
            k = int(record["k"] or 0)
            mu, sigma = float(record["mu"]), float(record["sigma"])
            step, w = float(record["step"]), float(record["w"])
            if (mu, sigma, step, w) != (0.0, 1.0, 1.0, 1.0):
                continue
            c = corner(float(record["lo"]), float(record["hi"]), w, mu, sigma)
            if -37.0 < c <= -15.0:
                old = old_bin(mu, sigma, step, w, k)[0]
                self.assertGreater(rel(old, num(record, "mass")), 1e-14)


class KernelAgainstReferences(unittest.TestCase):
    """The box-integral kernel against the stored 40-digit references."""

    def test_every_stored_record(self) -> None:
        """Log mass, mass and both derivatives of every record.

        References:
            [EQ-MEAS-DES-142].

        """
        from probstat.distributions._interval_mass import (
            log_dithered_interval_mass,
        )

        worst = [0.0, 0.0, 0.0, 0.0]
        for record in RECORDS:
            lo, hi, w = (float(record[key]) for key in ("lo", "hi", "w"))
            mu, sigma = float(record["mu"]), float(record["sigma"])
            got = log_dithered_interval_mass(lo, hi, w, mu, sigma)
            self.assertEqual(got.status, "ok")
            worst[0] = max(worst[0], rel(got.log_mass, num(record, "log_mass")))
            worst[1] = max(worst[1], rel(got.d_mu, num(record, "d_mu")))
            worst[2] = max(worst[2], rel(got.d_sigma, num(record, "d_sigma")))
            mass = num(record, "mass")
            if mass > 1e-290:
                worst[3] = max(worst[3], rel(got.mass, mass))
        # The log mass is a sum of a large exponent and a small logarithm and
        # carries the rounding of the large part (a relative 1e-16). A mass
        # beyond 35 standard deviations is the exponential of the logarithm
        # and carries ``|log mass|`` times that, up to 1.5e-13 at 38.
        self.assertLess(worst[0], 1e-15)
        self.assertLess(worst[1], 3e-15)
        self.assertLess(worst[2], 3e-15)
        self.assertLess(worst[3], 3e-13)

    def test_mass_below_35_standard_deviations_has_no_exponential_error(self) -> None:
        """A bin within 35 standard deviations has the mass to a few ulp.

        References:
            [EQ-MEAS-DES-142].

        """
        from probstat.distributions._interval_mass import (
            log_dithered_interval_mass,
        )

        worst = 0.0
        count = 0
        for record in RECORDS:
            lo, hi, w = (float(record[key]) for key in ("lo", "hi", "w"))
            mu, sigma = float(record["mu"]), float(record["sigma"])
            if corner(lo, hi, w, mu, sigma) < -34.0:
                continue
            got = log_dithered_interval_mass(lo, hi, w, mu, sigma)
            worst = max(worst, rel(got.mass, num(record, "mass")))
            count += 1
        self.assertGreater(count, 150)
        self.assertLess(worst, 3e-15)

    def test_reflection(self) -> None:
        """The mirror image of a bin has the same mass and the opposite slope.

        References:
            [EQ-MEAS-DES-142].

        """
        from probstat.distributions._interval_mass import (
            log_dithered_interval_mass,
        )

        for lo, hi, w, mu, sigma in (
            (-20.5, -19.5, 1.0, 0.0, 1.0),
            (-12.0, -9.0, 0.3, 0.4, 0.5),
            (-1001.0, -999.0, 5.0, 3.0, 2.0),
        ):
            below = log_dithered_interval_mass(lo, hi, w, mu, sigma)
            above = log_dithered_interval_mass(-hi, -lo, w, -mu, sigma)
            self.assertEqual(below.log_mass, above.log_mass)
            self.assertEqual(below.d_mu, -above.d_mu)
            self.assertEqual(below.d_sigma, above.d_sigma)

    def test_beyond_the_largest_representable_distance(self) -> None:
        """The log mass is finite to 1.7e154 and flagged beyond 1.8e154.

        At a distance ``a`` with the box much wider than ``1/a`` the mass is
        ``phi(x1) / (a^2 W)`` (the box integral is ``1/a^2``, a closed form
        recomputed here), with ``W`` the standardized dither width.

        References:
            [EQ-MEAS-DES-142].

        """
        from probstat.distributions._interval_mass import (
            log_dithered_interval_mass,
        )

        a = 1.7e154
        lo, hi, w = -a - 1e140, -a, 1e140
        got = log_dithered_interval_mass(lo, hi, w, 0.0, 1.0)
        x1 = -a + 0.5 * w
        expected = (
            -0.5 * x1 * x1
            - math.log(math.sqrt(2.0 * math.pi))
            - 2.0 * math.log(a)
            - math.log(w)
        )
        self.assertEqual(got.status, "ok")
        self.assertLess(rel(got.log_mass, expected), 1e-14)
        self.assertEqual(got.mass, 0.0)
        # d log m / d mu is about a, finite; d log m / d sigma is about a^2,
        # which is above the largest double here and is reported as inf.
        self.assertTrue(math.isfinite(got.d_mu))
        self.assertFalse(math.isnan(got.d_sigma))
        beyond = log_dithered_interval_mass(-2e154 - 1e140, -2e154, 1e140, 0.0, 1.0)
        self.assertEqual(beyond.status, "unrepresentable")
        self.assertEqual(beyond.log_mass, -math.inf)
        self.assertTrue(math.isnan(beyond.d_mu))

    def test_standardized_sizes_that_are_not_doubles(self) -> None:
        """A box below the smallest double in standard units is flagged.

        References:
            [EQ-MEAS-DES-142].

        """
        from probstat.distributions._interval_mass import (
            log_dithered_interval_mass,
        )

        got = log_dithered_interval_mass(-1.0001e11, -1e11, 1e-320, 0.0, 1e10)
        self.assertEqual(got.status, "unrepresentable")
        self.assertEqual(got.mass, 0.0)

    def test_refusals(self) -> None:
        """Invalid arguments and bins that are not far are refused.

        References:
            [EQ-MEAS-DES-142].

        """
        from probstat.distributions._interval_mass import (
            dithered_nearer_corner,
            log_dithered_interval_mass,
        )

        bad = (
            (-21.0, -20.0, 1.0, 0.0, 0.0),
            (-21.0, -20.0, 1.0, 0.0, -1.0),
            (-21.0, -20.0, 0.0, 0.0, 1.0),
            (-21.0, -20.0, -1.0, 0.0, 1.0),
            (-20.0, -20.0, 1.0, 0.0, 1.0),
            (-20.0, -21.0, 1.0, 0.0, 1.0),
            (math.nan, -20.0, 1.0, 0.0, 1.0),
            (-21.0, math.inf, 1.0, 0.0, 1.0),
            (-21.0, -20.0, math.inf, 0.0, 1.0),
            (-21.0, -20.0, 1.0, math.nan, 1.0),
            (-21.0, -20.0, 1.0, 0.0, math.inf),
            (-4.0, -3.0, 1.0, 0.0, 1.0),  # nearer corner -2.5
            (0.0, 1.0, 1.0, 0.0, 1.0),  # at the mean
            (-5.0, -4.0, 1.0, 0.0, 1.0),  # nearer corner -3.5
        )
        for args in bad:
            with self.subTest(args=args), self.assertRaises(ValueError):
                log_dithered_interval_mass(*args)
        self.assertAlmostEqual(
            dithered_nearer_corner(-21.0, -20.0, 1.0, 0.0, 1.0), -19.5
        )
        self.assertAlmostEqual(dithered_nearer_corner(20.0, 21.0, 1.0, 0.0, 1.0), -19.5)
        # The smallest accepted distance is four standard deviations.
        near = log_dithered_interval_mass(-5.5, -4.5, 1.0, 0.0, 1.0)
        self.assertEqual(near.status, "ok")


class QuantizerRoutes(unittest.TestCase):
    """The public routes of a dithered quantizer against the references."""

    def test_log_mass_of_every_stored_code(self) -> None:
        """``quantizer_log_bin_mass`` equals the stored log mass and slopes.

        References:
            [EQ-MEAS-DES-142].

        """
        from probstat.design import quantizer_log_bin_mass

        checked = 0
        for record in far_records():
            k = int(record["k"] or 0)
            mu, sigma = float(record["mu"]), float(record["sigma"])
            quantizer = Quantizer(
                step=float(record["step"]),
                dither="non_subtractive",
                width=float(record["w"]),
            )
            far = in_regime(
                float(record["lo"]),
                float(record["hi"]),
                quantizer.dither_width,
                mu,
                sigma,
            )
            got = quantizer_log_bin_mass(k, mu, sigma, quantizer)
            self.assertTrue(got.in_support)
            # Outside the regime the closed form has lost up to 1e-12.
            tol = 3e-15 if far else 2e-12
            self.assertLess(rel(got.log_mass, num(record, "log_mass")), tol)
            self.assertLess(rel(got.d_mu, num(record, "d_mu")), tol)
            self.assertLess(rel(got.d_sigma, num(record, "d_sigma")), tol)
            checked += 1
        self.assertGreater(checked, 300)

    def test_bin_law_of_every_far_code(self) -> None:
        """``bin_probabilities`` has the stored mass and derivatives per bin.

        The law drops bins beyond nine standard deviations plus the box and
        bins whose mass is not above ``1e-300``.

        References:
            [EQ-MEAS-DES-142].

        """
        checked = 0
        for record in far_records():
            k = int(record["k"] or 0)
            mu, sigma = float(record["mu"]), float(record["sigma"])
            step, w = float(record["step"]), float(record["w"])
            lo, hi = float(record["lo"]), float(record["hi"])
            if corner(lo, hi, w, mu, sigma) > -FAR_CORNER:
                continue
            law = cached_law(mu, sigma, step, w)
            if k not in law.indices:
                continue
            i = law.indices.index(k)
            mass = num(record, "mass")
            self.assertLess(rel(law.probabilities[i], mass), 3e-13)
            self.assertLess(rel(law.d_mean[i], mass * num(record, "d_mu")), 3e-13)
            self.assertLess(rel(law.d_sd[i], mass * num(record, "d_sigma")), 3e-13)
            checked += 1
        # The law keeps only bins within 9 sigma + box, so few records qualify.
        self.assertGreaterEqual(checked, 18)

    def test_score_of_every_stored_code(self) -> None:
        """``quantized_score`` equals the stored log-mass slopes.

        References:
            [EQ-MEAS-DES-134], [EQ-MEAS-DES-142].

        """
        for record in far_records():
            k = int(record["k"] or 0)
            mu, sigma = float(record["mu"]), float(record["sigma"])
            quantizer = Quantizer(
                step=float(record["step"]),
                dither="non_subtractive",
                width=float(record["w"]),
            )
            far = in_regime(
                float(record["lo"]), float(record["hi"]), float(record["w"]), mu, sigma
            )
            got = quantized_score(MODEL, (mu, sigma), (0.0,), (k,), quantizer)
            tol = 3e-15 if far else 2e-12
            self.assertLess(rel(got[0], num(record, "d_mu")), tol)
            self.assertLess(rel(got[1], num(record, "d_sigma")), tol)

    def test_bins_that_sum_to_one_in_log_space(self) -> None:
        """The log masses of all codes have a log-sum-exp of zero.

        References:
            [EQ-MEAS-DES-142].

        """
        from probstat.design import quantizer_log_bin_mass

        for mu, sigma, step, w in (
            (0.3, 1.0, 1.0, 1.0),
            (-0.4, 0.7, 0.5, 2.0),
            (0.0, 1.0, 12.0, 12.0),
            (0.3, 0.2, 3.0, 0.5),
            (5.0, 2.0, 0.5, 0.5),
        ):
            quantizer = Quantizer(step=step, dither="non_subtractive", width=w)
            reach = 45.0 * sigma + step + w
            lo = math.floor((mu - reach) / step)
            hi = math.ceil((mu + reach) / step)
            logs = [
                quantizer_log_bin_mass(k, mu, sigma, quantizer).log_mass
                for k in range(lo, hi + 1)
            ]
            top = max(logs)
            total = top + math.log(math.fsum(math.exp(v - top) for v in logs))
            self.assertLess(abs(total), 4e-15, (mu, sigma, step, w))

    def test_score_has_zero_expectation_and_information_matches(self) -> None:
        """``sum p score`` is zero and ``sum p score^2`` is the stored sum.

        References:
            [EQ-MEAS-DES-134], [EQ-MEAS-DES-142].

        """
        from probstat.design import quantizer_log_bin_mass

        for row in INFORMATION:
            mu, sigma = float(row["mu"]), float(row["sigma"])
            step, w = float(row["step"]), float(row["w"])
            quantizer = Quantizer(step=step, dither="non_subtractive", width=w)
            reach = 45.0 * sigma + step + w
            first = 0.0
            second = 0.0
            scale = 0.0
            terms: list[tuple[float, float, float]] = []
            for k in range(
                math.floor((mu - reach) / step), math.ceil((mu + reach) / step) + 1
            ):
                law = quantizer_log_bin_mass(k, mu, sigma, quantizer)
                p = math.exp(law.log_mass)
                terms.append((p * law.d_mu, p * law.d_mu**2, p * abs(law.d_mu)))
            first = math.fsum(t[0] for t in terms)
            second = math.fsum(t[1] for t in terms)
            scale = math.fsum(t[2] for t in terms)
            self.assertLess(abs(first), 3e-15 * scale + 1e-300)
            self.assertLess(rel(second, float(row["i_mm"])), 3e-13)

    def test_information_against_exact_sums(self) -> None:
        """The information of one reading equals the stored 40-digit sums.

        The sums run over all codes within 45 standard deviations; the bin law
        stops at nine, which leaves a mass below ``1e-18`` aside.

        References:
            [EQ-MEAS-DES-131], [EQ-MEAS-DES-142].

        """
        for row in INFORMATION:
            mu, sigma = float(row["mu"]), float(row["sigma"])
            quantizer = Quantizer(
                step=float(row["step"]), dither="non_subtractive", width=float(row["w"])
            )
            info = quantized_point_information(mu, sigma, quantizer)
            self.assertLess(rel(info[0][0], float(row["i_mm"])), 1e-13)
            self.assertLess(rel(info[1][1], float(row["i_ss"])), 1e-13)
            self.assertLess(
                abs(info[0][1] - float(row["i_ms"])),
                1e-13 * math.sqrt(float(row["i_mm"]) * float(row["i_ss"])),
            )
            self.assertLess(abs(float(row["total_mass"]) - 1.0), 1e-30)

    def test_refusals(self) -> None:
        """Invalid arguments of the public log mass.

        References:
            [EQ-MEAS-DES-142].

        """
        from probstat.design import quantizer_log_bin_mass

        dithered = Quantizer(step=1.0, dither="non_subtractive", width=1.0)
        with self.assertRaises(ValueError):
            quantizer_log_bin_mass(
                3, 0.0, 1.0, Quantizer(step=1.0, dither="subtractive")
            )
        with self.assertRaises(TypeError):
            quantizer_log_bin_mass(3.0, 0.0, 1.0, dithered)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            quantizer_log_bin_mass(True, 0.0, 1.0, dithered)
        for sigma in (0.0, -1.0, math.nan, math.inf):
            with self.subTest(sigma=sigma), self.assertRaises(ValueError):
                quantizer_log_bin_mass(3, 0.0, sigma, dithered)
        with self.assertRaises(ValueError):
            quantizer_log_bin_mass(3, math.inf, 1.0, dithered)

    def test_undithered_quantizer_is_the_code_log_mass(self) -> None:
        """An undithered quantizer gives exactly ``code_log_bin_mass``.

        References:
            [EQ-MEAS-DES-137], [EQ-MEAS-DES-142].

        """
        from probstat.design import code_log_bin_mass, quantizer_log_bin_mass

        for k in (-1000, -40, 0, 7, 30):
            self.assertEqual(
                quantizer_log_bin_mass(k, 0.3, 1.0, Quantizer(step=0.5)),
                code_log_bin_mass(k, 0.3, 1.0, 0.5),
            )

    def test_score_beyond_the_largest_distance_is_refused_with_its_reason(self) -> None:
        """A bin whose log probability is below the smallest double is refused.

        References:
            [EQ-MEAS-DES-142].

        """
        quantizer = Quantizer(step=1e150, dither="non_subtractive", width=1e150)
        k = 20000
        with self.assertRaisesRegex(ValueError, "below the smallest double"):
            quantized_score(MODEL, (0.0, 1.0), (0.0,), (-k,), quantizer)


class OutsideTheRegime(unittest.TestCase):
    """Bins within ten standard deviations keep the base results."""

    def test_bit_identity_with_the_frozen_base_closed_form(self) -> None:
        """The bin law equals the frozen base expression bit for bit.

        References:
            [EQ-MEAS-DES-131].

        """
        checked = 0
        for mu, sigma, step, w in (
            (0.3, 1.0, 1.0, 1.0),
            (-0.4, 0.7, 0.5, 2.0),
            (1.1, 2.5, 0.25, 0.25),
            (0.0, 1.0, 3.0, 0.5),
            (0.2, 0.4, 0.05, 0.2),
            (2.0, 0.1, 0.01, 0.01),
            (0.0, 1.0, 8.0, 8.0),
        ):
            quantizer = Quantizer(step=step, dither="non_subtractive", width=w)
            law = bin_probabilities(mu, sigma, quantizer)
            for i, k in enumerate(law.indices):
                lo, hi = (k - 0.5) * step, (k + 0.5) * step
                if corner(lo, hi, w, mu, sigma) <= -FAR_CORNER:
                    continue
                old = old_bin(mu, sigma, step, w, k)
                got = (law.probabilities[i], law.d_mean[i], law.d_sd[i])
                self.assertEqual(got, old)
                checked += 1
        self.assertGreater(checked, 500)

    def test_stored_base_results(self) -> None:
        """Ordinary bins equal the stored hex literals of the base results.

        The literals come from the base commit. ``erfc`` and ``exp`` of the C
        library differ by an ulp between platforms and the base closed form has
        lost up to two digits at corners near nine standard deviations, so the
        comparison is at 1e-12 and the bit statement is the one above.

        References:
            [EQ-MEAS-DES-131].

        """
        for mu, sigma, step, w, k, p, d_m, d_s in BASE_BINS:
            quantizer = Quantizer(step=step, dither="non_subtractive", width=w)
            law = bin_probabilities(mu, sigma, quantizer)
            i = law.indices.index(k)
            lo, hi = (k - 0.5) * step, (k + 0.5) * step
            self.assertGreater(corner(lo, hi, w, mu, sigma), -FAR_CORNER)
            self.assertLess(rel(law.probabilities[i], float.fromhex(p)), 1e-12)
            self.assertLess(rel(law.d_mean[i], float.fromhex(d_m)), 1e-12)
            self.assertLess(rel(law.d_sd[i], float.fromhex(d_s)), 1e-12)

    def test_score_outside_the_regime_is_unchanged(self) -> None:
        """The score of a bin within ten standard deviations is the base one.

        References:
            [EQ-MEAS-DES-134].

        """
        checked = 0
        for mu, sigma, step, w in ((0.3, 1.0, 1.0, 0.7), (-1.1, 0.6, 0.5, 0.5)):
            quantizer = Quantizer(step=step, dither="non_subtractive", width=w)
            law = bin_probabilities(mu, sigma, quantizer)
            for k, p, d_m, d_s in zip(
                law.indices, law.probabilities, law.d_mean, law.d_sd, strict=True
            ):
                lo, hi = (k - 0.5) * step, (k + 0.5) * step
                if in_regime(lo, hi, w, mu, sigma):
                    continue
                got = quantized_score(MODEL, (mu, sigma), (0.0,), (k,), quantizer)
                self.assertEqual(
                    got, ((d_m * 1.0 + d_s * 0.0) / p, (d_m * 0.0 + d_s * 1.0) / p)
                )
                checked += 1
        self.assertGreater(checked, 40)

    def test_other_schemes_are_untouched(self) -> None:
        """An undithered quantizer keeps its bin law (the base closed form).

        References:
            [EQ-MEAS-DES-130].

        """
        quantizer = Quantizer(step=0.5)
        law = bin_probabilities(0.3, 1.0, quantizer)
        k = law.indices[len(law.indices) // 2]
        i = law.indices.index(k)
        p = (
            math.erfc(-((k + 0.5) * 0.5 - 0.3) / math.sqrt(2.0))
            - math.erfc(-((k - 0.5) * 0.5 - 0.3) / math.sqrt(2.0))
        ) / 2.0
        self.assertLess(rel(law.probabilities[i], p), 1e-14)


if __name__ == "__main__":
    unittest.main()
