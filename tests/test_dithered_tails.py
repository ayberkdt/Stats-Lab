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
from decimal import Decimal, localcontext
from functools import cache
from importlib import import_module
from pathlib import Path
from typing import Any

from uncertis.measurement.design import (
    HeteroscedasticModel,
    Quantizer,
    bin_probabilities,
    quantized_point_information,
    quantized_score,
)

qi = import_module("uncertis.measurement.design.information.quantized")

DATA = json.loads(
    (Path(__file__).parent / "data" / "dithered_tail_oracles.json").read_text(
        encoding="utf-8"
    )
)
RECORDS: list[dict[str, str]] = DATA["records"]
INFORMATION: list[dict[str, str]] = DATA["information"]
# A dithered bin is evaluated by the box integrals when its nearer corner
# is at least ten standard deviations from the mean, or at any distance when
# the closed form has lost at least two digits: ``(1 - exp(-a Q)) (1 - exp(-a
# W)) <= 1e-2 a^2`` for ``a = max(distance, 1)``, the box side ``Q`` and the
# dither width ``W`` in standard units. The bin law of ``bin_probabilities``
# uses them only from ten standard deviations (a fine quantizer has thousands
# of bins nearer than ten). Every other bin keeps the base expression. The
# kernel integrates in ``alpha c`` from ``MIN_CORNER`` on and in ``c`` nearer.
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
    if a >= FAR_CORNER:
        return True
    a = max(a, 1.0)
    box = -math.expm1(-a * (hi - lo) / sigma) * -math.expm1(-a * w / sigma)
    return box <= LOSS * a * a


def cancellation_tolerance(
    lo: float, hi: float, w: float, mu: float, sigma: float
) -> float:
    """Return the tolerance for a closed-form value on two platforms.

    The closed form multiplies the one-ulp difference of ``erfc`` and ``exp``
    between C libraries by about ``a^2`` for the distance ``a`` of the nearer
    corner and by ``1 / (Q W)`` for the standardized box side ``Q`` and dither
    width ``W``; the tolerance is eight times that product's sum with one.

    References:
        [EQ-MEAS-DES-131]. No mathematical equation is evaluated.

    """
    a = corner(lo, hi, w, mu, sigma)
    return 8.0 * 2.0**-52 * (1.0 + a * a + sigma * sigma / ((hi - lo) * w))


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
# d p/d sigma). They come from ``bin_probabilities`` of the base commit 6edb7b12; the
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


# Scores ``(mu, sd, step, width, k, d_mu, d_sigma)`` of bins outside the regime as
# computed by ``quantized_score`` of the base commit 6edb7b12 (``float.hex``).
BASE_SCORES = (
    (0.3, 1.0, 1.0, 0.7, 0, "-0x1.1013fe83be669p-2", "-0x1.a16fd9ebb6bccp-1"),
    (0.3, 1.0, 1.0, 0.7, 1, "0x1.3d9bc9ed5a94ep-1", "-0x1.0158360b555d2p-1"),
    (0.3, 1.0, 1.0, 0.7, -3, "-0x1.7b17df8d26538p+1", "0x1.f6a4df1965f25p+2"),
    (0.3, 1.0, 1.0, 0.7, 4, "0x1.aa3a0e3058b02p+1", "0x1.45456a0615423p+3"),
    (0.3, 1.0, 1.0, 0.7, 6, "0x1.4d0d1db422293p+2", "0x1.a21ac2e151c97p+4"),
    (0.3, 1.0, 1.0, 0.7, -8, "-0x1.ecfa911871da0p+2", "0x1.d2e5f9e33a360p+5"),
    (-1.1, 0.6, 0.5, 0.5, -2, "0x1.fc20300fda1dep-3", "-0x1.73a999d01c422p+0"),
    (-1.1, 0.6, 0.5, 0.5, 0, "0x1.5e93a7f75353ap+1", "0x1.7f9406fefc1bap+1"),
    (-1.1, 0.6, 0.5, 0.5, 3, "0x1.a3d320db2a38dp+2", "0x1.8437d20a44c3ep+4"),
    (-1.1, 0.6, 0.5, 0.5, -9, "-0x1.14d1f66f7b272p+3", "0x1.5a8d8f15b05c5p+5"),
    (-1.1, 0.6, 0.5, 0.5, 8, "0x1.a614887a79ef9p+3", "0x1.9b10cb712c37ep+6"),
    (0.3, 1.0, 1.0, 1.0, 2, "0x1.74aee6e555d8ep+0", "0x1.40e2f9204fc33p+0"),
    (0.3, 1.0, 1.0, 1.0, -6, "-0x1.68fc5b60cf4bcp+2", "0x1.edd71caf9f52fp+4"),
    (0.3, 1.0, 1.0, 1.0, 9, "0x1.fca405f074e6ep+2", "0x1.f18921099bcc3p+5"),
    (0.3, 1.0, 12.0, 12.0, 0, "-0x1.5a02c1d0eb17ep-6", "-0x1.17cb9efd2b1cbp-4"),
    (0.3, 1.0, 12.0, 12.0, 1, "0x1.171a9f1786131p+0", "0x1.5889a08b7c5b0p-1"),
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
            # The mass beyond 35 standard deviations is the exponential of the
            # log mass and carries ``|log mass|`` times the rounding.
            tol = 3e-15 if c > -35.0 else 3e-13
            self.assertLess(rel(law.probabilities[i], mass), tol)
            self.assertLess(rel(law.d_mean[i], mass * num(record, "d_mu")), tol)
            self.assertLess(rel(law.d_sd[i], mass * num(record, "d_sigma")), tol)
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

        The slope ``d_sigma`` of a box nearer than four standard deviations
        has a weight ``(alpha + c)^2 - 1`` of both signs; its integral loses
        about ``eps`` over the size of the net value, so the worst stored
        case (box ``1e-3`` and dither width 10 with the corner at the mean)
        is allowed 1e-12.

        References:
            [EQ-MEAS-DES-142].

        """
        from uncertis.stats.distributions._interval_mass import (
            log_dithered_interval_mass,
        )

        worst = {name: [0.0] * 4 for name in ("far", "near")}
        for record in RECORDS:
            lo, hi, w = (float(record[key]) for key in ("lo", "hi", "w"))
            mu, sigma = float(record["mu"]), float(record["sigma"])
            got = log_dithered_interval_mass(lo, hi, w, mu, sigma)
            self.assertEqual(got.status, "ok")
            group = worst[
                "far" if corner(lo, hi, w, mu, sigma) <= -MIN_CORNER else "near"
            ]
            group[0] = max(group[0], rel(got.log_mass, num(record, "log_mass")))
            group[1] = max(group[1], rel(got.d_mu, num(record, "d_mu")))
            group[2] = max(group[2], rel(got.d_sigma, num(record, "d_sigma")))
            mass = num(record, "mass")
            if mass > 1e-290:
                group[3] = max(group[3], rel(got.mass, mass))
        # The log mass is a sum of a large exponent and a small logarithm and
        # carries the rounding of the large part (a relative 1e-16). A mass
        # beyond 35 standard deviations is the exponential of the logarithm
        # and carries ``|log mass|`` times that, up to 1.5e-13 at 38.
        far, near = worst["far"], worst["near"]
        self.assertLess(far[0], 1e-15)
        self.assertLess(far[1], 3e-15)
        self.assertLess(far[2], 3e-15)
        self.assertLess(far[3], 3e-13)
        self.assertLess(near[0], 1e-15)
        self.assertLess(near[1], 3e-15)
        self.assertLess(near[2], 1e-12)
        self.assertLess(near[3], 3e-15)

    def test_mass_below_35_standard_deviations_has_no_exponential_error(self) -> None:
        """A bin within 35 standard deviations has the mass to a few ulp.

        References:
            [EQ-MEAS-DES-142].

        """
        from uncertis.stats.distributions._interval_mass import (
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

    def test_stored_bins_lie_on_both_sides_of_the_mean(self) -> None:
        """The references cover bins below and above the mean.

        The stored values come from a route that reflects the bin by its own
        code, so the sign of ``d_mu`` and its size on the two sides is
        checked against the references and not against a second call of the
        mirroring of the kernel.

        References:
            [EQ-MEAS-DES-142].

        """
        from uncertis.stats.distributions._interval_mass import (
            log_dithered_interval_mass,
        )

        sides = {-1: 0, 1: 0}
        for record in RECORDS:
            lo, hi, w = (float(record[key]) for key in ("lo", "hi", "w"))
            mu, sigma = float(record["mu"]), float(record["sigma"])
            if corner(lo, hi, w, mu, sigma) > -MIN_CORNER:
                continue
            side = 1 if 0.5 * lo + 0.5 * hi > mu else -1
            sides[side] += 1
            got = log_dithered_interval_mass(lo, hi, w, mu, sigma)
            self.assertEqual(math.copysign(1.0, got.d_mu), side)
            self.assertEqual(math.copysign(1.0, num(record, "d_mu")), side)
        self.assertGreater(sides[-1], 100)
        self.assertGreater(sides[1], 100)

    def test_beyond_the_largest_representable_distance(self) -> None:
        """The log mass and both slopes are finite to 1.3e154 and flagged above.

        At a distance ``a`` with the box much wider than ``1/a`` the mass is
        ``phi(x1) / (a^2 W)`` (the box integral is ``1/a^2``, a closed form
        recomputed here), with ``W`` the standardized dither width, and
        ``d log m / d sigma`` is ``a^2`` to ``1/a``. Above ``sqrt`` of the
        largest double that slope is not a double and the status says so;
        the log mass itself is still reported as ``-inf`` then.

        References:
            [EQ-MEAS-DES-142].

        """
        from uncertis.stats.distributions._interval_mass import (
            log_dithered_interval_mass,
        )

        a = 1.3e154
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
        self.assertTrue(math.isfinite(got.d_mu))
        self.assertTrue(math.isfinite(got.d_sigma))
        self.assertLess(rel(got.d_mu, -a + 0.5 * w), 1e-12)
        self.assertLess(rel(got.d_sigma, x1 * x1), 1e-12)
        for a in (1.4e154, 1.75e154, 2e154):
            beyond = log_dithered_interval_mass(-a - 1e140, -a, 1e140, 0.0, 1.0)
            self.assertEqual(beyond.status, "unrepresentable", a)
            self.assertEqual(beyond.log_mass, -math.inf)
            self.assertTrue(math.isnan(beyond.d_mu))
            self.assertTrue(math.isnan(beyond.d_sigma))
        # A larger sigma lowers the slope, so the bin is representable again.
        wide = log_dithered_interval_mass(-1.4e154 - 1e140, -1.4e154, 1e140, 0.0, 2.0)
        self.assertEqual(wide.status, "ok")
        self.assertTrue(math.isfinite(wide.d_sigma))

    def test_standardized_sizes_that_are_not_doubles(self) -> None:
        """A box below the smallest double in standard units is flagged.

        References:
            [EQ-MEAS-DES-142].

        """
        from uncertis.stats.distributions._interval_mass import (
            log_dithered_interval_mass,
        )

        got = log_dithered_interval_mass(-1.0001e11, -1e11, 1e-320, 0.0, 1e10)
        self.assertEqual(got.status, "unrepresentable")
        self.assertEqual(got.mass, 0.0)

    def test_refusals(self) -> None:
        """Invalid arguments are refused.

        References:
            [EQ-MEAS-DES-142].

        """
        from uncertis.stats.distributions._interval_mass import (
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
        )
        for args in bad:
            with self.subTest(args=args), self.assertRaises(ValueError):
                log_dithered_interval_mass(*args)
        self.assertAlmostEqual(
            dithered_nearer_corner(-21.0, -20.0, 1.0, 0.0, 1.0), -19.5
        )
        self.assertAlmostEqual(dithered_nearer_corner(20.0, 21.0, 1.0, 0.0, 1.0), -19.5)

    def test_corners_nearer_than_four_against_the_closed_form(self) -> None:
        """A bin at the mean or beyond it has the closed-form mass and slopes.

        For a box that is not narrow the closed form of the base has lost
        nothing, so a frozen copy of it recomputed here is the independent
        value (the corner is at ``-0.5``, ``-2.5``, ``-3.5`` and ``-4.5``
        standard deviations and ``+0.5`` after the mirror).

        References:
            [EQ-MEAS-DES-131], [EQ-MEAS-DES-142].

        """
        from uncertis.stats.distributions._interval_mass import (
            log_dithered_interval_mass,
        )

        for k in (0, -2, -3, -4, 1):
            p, d_m, d_s = old_bin(0.0, 1.0, 1.0, 1.0, k)
            got = log_dithered_interval_mass(k - 0.5, k + 0.5, 1.0, 0.0, 1.0)
            self.assertEqual(got.status, "ok")
            self.assertLess(rel(got.log_mass, math.log(p)), 3e-14, k)
            # ``d_mu`` is zero for the bin at the mean: compare absolutely.
            self.assertLess(abs(got.d_mu - d_m / p), 3e-13, k)
            self.assertLess(abs(got.d_sigma - d_s / p), 3e-13, k)
            self.assertLess(rel(got.mass, p), 3e-14, k)

    def test_the_two_integration_variables_agree_at_four(self) -> None:
        """No jump at the corner where the variable of integration changes.

        The kernel integrates in ``alpha c`` from ``alpha = 4`` and in ``c``
        below. The bin is moved by ``2^-47`` (every number is a binary
        fraction, so the box does not change by rounding), which across the
        switch must change the log mass by ``-d_mu`` times the shift.

        References:
            [EQ-MEAS-DES-142].

        """
        from uncertis.stats.distributions._interval_mass import (
            log_dithered_interval_mass,
        )

        shift = 2.0**-47
        for q, w in (
            (2.0**-10, 2.0**-10),
            (1.0, 1.0),
            (0.5, 3.0),
            (2.0**-20, 2.0**-20),
            (2.0**-10, 8.0),
        ):
            hi = -4.0 - 0.5 * w
            above = log_dithered_interval_mass(hi - q, hi, w, 0.0, 1.0)
            below = log_dithered_interval_mass(hi - q + shift, hi + shift, w, 0.0, 1.0)
            self.assertLess(
                abs(below.log_mass - above.log_mass + above.d_mu * shift),
                1e-15 * max(1.0, abs(above.log_mass)),
                (q, w),
            )
            self.assertLess(rel(above.d_mu, below.d_mu), 1e-14, (q, w))
            self.assertLess(rel(above.d_sigma, below.d_sigma), 1e-14, (q, w))

    def test_tiny_standardized_boxes_far_out(self) -> None:
        """A box of standardized size ``1e-150`` to ``1e-170`` keeps its digits.

        The stored records have ``sigma`` from ``1e150`` to ``1e170`` with the
        bin of width one at five standard deviations; the box integrals would
        be subnormal without the scale of the density.

        References:
            [EQ-MEAS-DES-142].

        """
        from uncertis.stats.distributions._interval_mass import (
            log_dithered_interval_mass,
        )

        count = 0
        for record in RECORDS:
            mu, sigma = float(record["mu"]), float(record["sigma"])
            if sigma < 1e150:
                continue
            got = log_dithered_interval_mass(
                float(record["lo"]), float(record["hi"]), float(record["w"]), mu, sigma
            )
            self.assertEqual(got.status, "ok", sigma)
            self.assertLess(rel(got.log_mass, num(record, "log_mass")), 1e-15, sigma)
            self.assertLess(rel(got.d_mu, num(record, "d_mu")), 1e-15, sigma)
            self.assertLess(rel(got.d_sigma, num(record, "d_sigma")), 1e-15, sigma)
            count += 1
        self.assertEqual(count, 4)


class QuantizerRoutes(unittest.TestCase):
    """The public routes of a dithered quantizer against the references."""

    def test_log_mass_of_every_stored_code(self) -> None:
        """``quantizer_log_bin_mass`` equals the stored log mass and slopes.

        References:
            [EQ-MEAS-DES-142].

        """
        from uncertis.measurement.design import quantizer_log_bin_mass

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
            c = corner(lo, hi, w, mu, sigma)
            tol = 3e-15 if c > -35.0 else 3e-13
            self.assertLess(rel(law.probabilities[i], mass), tol)
            self.assertLess(rel(law.d_mean[i], mass * num(record, "d_mu")), tol)
            self.assertLess(rel(law.d_sd[i], mass * num(record, "d_sigma")), tol)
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
        from uncertis.measurement.design import quantizer_log_bin_mass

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
        """The score has mean zero in both parameters and the stored second moment.

        ``sum p score`` is zero for ``mu`` and ``sigma`` and ``sum p score^2``
        is the stored information.

        The far bins of these converters carry a mass below ``1e-25``, so this
        test sees the central bins and the log-space sums of the routes; the
        far bins are tested by ``test_far_bins_sum_to_the_stored_masses``.

        References:
            [EQ-MEAS-DES-134], [EQ-MEAS-DES-142].

        """
        from uncertis.measurement.design import quantizer_log_bin_mass

        for row in INFORMATION:
            mu, sigma = float(row["mu"]), float(row["sigma"])
            step, w = float(row["step"]), float(row["w"])
            quantizer = Quantizer(step=step, dither="non_subtractive", width=w)
            reach = 45.0 * sigma + step + w
            terms: list[tuple[float, ...]] = []
            for k in range(
                math.floor((mu - reach) / step), math.ceil((mu + reach) / step) + 1
            ):
                law = quantizer_log_bin_mass(k, mu, sigma, quantizer)
                p = math.exp(law.log_mass)
                terms.append(
                    (
                        p * law.d_mu,
                        p * law.d_sigma,
                        p * law.d_mu**2,
                        p * law.d_sigma**2,
                        p * abs(law.d_mu),
                        p * abs(law.d_sigma),
                    )
                )
            columns = [math.fsum(t[i] for t in terms) for i in range(6)]
            self.assertLess(abs(columns[0]), 3e-15 * columns[4] + 1e-300)
            self.assertLess(abs(columns[1]), 3e-15 * columns[5] + 1e-300)
            self.assertLess(rel(columns[2], float(row["i_mm"])), 1e-14)
            self.assertLess(rel(columns[3], float(row["i_ss"])), 1e-14)

    def test_information_against_exact_sums(self) -> None:
        """The information of one reading equals the stored 40-digit sums.

        The sums run over all codes within 45 standard deviations; the bin law
        stops at nine, which leaves a mass below ``1e-18`` aside. The far bins
        of these converters carry a total mass of at most ``3.4e-26``, so
        this test checks the central bins and that the information keeps its
        accuracy when far bins keep the closed form; an error in the box
        integrals could not change it. The tolerance is the accuracy reached
        (largest error 1.5e-15) with a factor of two.

        References:
            [EQ-MEAS-DES-131], [EQ-MEAS-DES-142].

        """
        for row in INFORMATION:
            mu, sigma = float(row["mu"]), float(row["sigma"])
            quantizer = Quantizer(
                step=float(row["step"]), dither="non_subtractive", width=float(row["w"])
            )
            info = quantized_point_information(mu, sigma, quantizer)
            self.assertLess(rel(info[0][0], float(row["i_mm"])), 3e-15)
            self.assertLess(rel(info[1][1], float(row["i_ss"])), 3e-15)
            self.assertLess(
                abs(info[0][1] - float(row["i_ms"])),
                3e-15 * math.sqrt(float(row["i_mm"]) * float(row["i_ss"])),
            )
            self.assertLess(abs(float(row["total_mass"]) - 1.0), 1e-30)

    def test_far_bins_sum_to_the_stored_masses(self) -> None:
        """The far bins of one reading add up to the stored mass.

        For every stored converter with several bins ten or more standard
        deviations out, the sum of the masses of the bin law over those bins
        (within 34 standard deviations) equals the sum of the stored
        40-digit masses, and the log-sum-exp of the log masses of all of
        them equals the logarithm of the stored sum. An error of the box
        integrals in any one of the bins shows up here.

        References:
            [EQ-MEAS-DES-142].

        """
        from uncertis.measurement.design import quantizer_log_bin_mass

        groups: dict[tuple[float, float, float, float], list[dict[str, str]]] = {}
        for record in far_records():
            key = (
                float(record["mu"]),
                float(record["sigma"]),
                float(record["step"]),
                float(record["w"]),
            )
            lo, hi = float(record["lo"]), float(record["hi"])
            if -34.0 <= corner(lo, hi, key[3], key[0], key[1]) <= -FAR_CORNER:
                groups.setdefault(key, []).append(record)
        checked = 0
        for (mu, sigma, step, w), records in groups.items():
            law = cached_law(mu, sigma, step, w)
            records = [r for r in records if int(r["k"] or 0) in law.indices]
            if len(records) < 2:
                continue
            quantizer = Quantizer(step=step, dither="non_subtractive", width=w)
            with localcontext() as context:
                context.prec = 50
                stored = sum((Decimal(r["mass"]) for r in records), Decimal(0))
                stored_log = float(stored.ln())
            ks = [int(r["k"] or 0) for r in records]
            masses = [law.probabilities[law.indices.index(k)] for k in ks]
            self.assertLess(rel(math.fsum(masses), float(stored)), 3e-15)
            logs = [
                quantizer_log_bin_mass(k, mu, sigma, quantizer).log_mass for k in ks
            ]
            top = max(logs)
            total = top + math.log(math.fsum(math.exp(v - top) for v in logs))
            self.assertLess(abs(total - stored_log), 4e-16 * abs(stored_log) + 1e-15)
            checked += 1
        self.assertGreaterEqual(checked, 4)

    def test_bound_of_the_contribution_of_a_far_bin(self) -> None:
        """The mass and slope bounds behind the skip of negligible bins hold.

        Every stored bin ten or more standard deviations out has mass at most
        ``phi(a) / a``, ``|d log p / d mu| sigma`` at most ``a + 2 / a`` and
        ``|d log p / d sigma| sigma`` at most ``a^2 + 5`` for the distance
        ``a`` of its nearer corner; these are the bounds of ``_bin_arrays``.

        References:
            [EQ-MEAS-DES-142].

        """
        checked = 0
        for record in RECORDS:
            lo, hi, w = (float(record[key]) for key in ("lo", "hi", "w"))
            mu, sigma = float(record["mu"]), float(record["sigma"])
            a = -corner(lo, hi, w, mu, sigma)
            if not FAR_CORNER <= a < 34.0:
                continue
            self.assertLessEqual(num(record, "mass"), qi._far_mass_bound(a))
            self.assertLessEqual(abs(num(record, "d_mu")) * sigma, a + 2.0 / a)
            self.assertLessEqual(abs(num(record, "d_sigma")) * sigma, a * a + 5.0)
            checked += 1
        self.assertGreater(checked, 100)

    def test_information_does_not_pay_for_negligible_bins(self) -> None:
        """The information skips the box integrals of bins that cannot matter.

        The bin law calls the kernel for the far bins of a coarse converter;
        the information of the same reading calls it for none of them and has
        the same matrix to rounding.

        References:
            [EQ-MEAS-DES-142].

        """
        quantizer = Quantizer(step=1.0, dither="non_subtractive", width=1.0)
        calls = []
        real = qi.log_dithered_interval_mass

        def counting(*args: float) -> Any:
            """Count the calls of the kernel.

            References:
                [EQ-MEAS-DES-142]. No mathematical equation is evaluated.

            """
            calls.append(args)
            return real(*args)

        qi.log_dithered_interval_mass = counting  # type: ignore[assignment]
        try:
            bin_probabilities(0.0, 0.05, quantizer)
            law_calls = len(calls)
            calls.clear()
            info = quantized_point_information(0.0, 0.05, quantizer)
            info_calls = len(calls)
        finally:
            qi.log_dithered_interval_mass = real  # type: ignore[assignment]
        self.assertGreater(law_calls, 0)
        self.assertEqual(info_calls, 0)
        full = qi._bin_law(0.0, 0.05, quantizer, 9.0, 0.0)
        a = sum(m * m / p for p, m in zip(full.probabilities, full.d_mean, strict=True))
        self.assertLess(rel(info[0][0], a), 1e-15)

    def test_refusals(self) -> None:
        """Invalid arguments of the public log mass.

        References:
            [EQ-MEAS-DES-142].

        """
        from uncertis.measurement.design import quantizer_log_bin_mass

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
        from uncertis.measurement.design import (
            code_log_bin_mass,
            quantizer_log_bin_mass,
        )

        for k in (-1000, -40, 0, 7, 30):
            self.assertEqual(
                quantizer_log_bin_mass(k, 0.3, 1.0, Quantizer(step=0.5)),
                code_log_bin_mass(k, 0.3, 1.0, 0.5),
            )

    def test_score_at_the_largest_distances(self) -> None:
        """The score is finite while the slopes are doubles and refused after.

        With step and width ``1e150`` the corner of code ``-k`` is about
        ``k 1e150`` standard deviations away; the slope in ``sigma`` is about
        its square, which is a double up to ``1.3e154`` and not above.

        References:
            [EQ-MEAS-DES-142].

        """
        quantizer = Quantizer(step=1e150, dither="non_subtractive", width=1e150)
        near = quantized_score(MODEL, (0.0, 1.0), (0.0,), (-10000,), quantizer)
        a = 9999e150
        self.assertLess(rel(near[0], -a), 1e-12)
        self.assertLess(rel(near[1], a * a), 1e-12)
        for k in (13500, 15000, 20000):
            with self.assertRaisesRegex(ValueError, "not representable"):
                quantized_score(MODEL, (0.0, 1.0), (0.0,), (-k,), quantizer)

    def test_score_of_a_tiny_standardized_box(self) -> None:
        """A box of standardized size ``1e-170`` has a score, not an error.

        Code 0 of a unit step and unit dither width at five standard
        deviations with ``sigma = 1e170`` gave "math domain error" before the
        density was scaled by the narrow side; the slopes are those of the
        stored record.

        References:
            [EQ-MEAS-DES-142].

        """
        sigma = 1e170
        quantizer = Quantizer(step=1.0, dither="non_subtractive", width=1.0)
        record = next(
            r for r in RECORDS if float(r["sigma"]) == sigma and r["k"] is not None
        )
        got = quantized_score(MODEL, (5.0 * sigma, sigma), (0.0,), (0,), quantizer)
        self.assertLess(rel(got[0], num(record, "d_mu")), 1e-15)
        self.assertLess(rel(got[1], num(record, "d_sigma")), 1e-15)

    def test_log_mass_is_monotone_across_the_four_sigma_switch(self) -> None:
        """The log mass falls as the mean moves away from a narrow bin.

        The bin sits near four standard deviations below the mean; the mean
        moves in 80 steps of ``8e-14`` (the change of the log mass is about
        ``3e-13`` per step). The closed form of the base stepped back and
        forth by up to ``1e-10`` here for a box of a hundredth of a standard
        deviation and of ``1e-3`` and ``1e-6`` of it.

        References:
            [EQ-MEAS-DES-142].

        """
        from uncertis.measurement.design import quantizer_log_bin_mass

        for step, w in ((0.01, 0.01), (1e-3, 1e-3), (1e-6, 1e-6), (1e-4, 1.0)):
            quantizer = Quantizer(step=step, dither="non_subtractive", width=w)
            k = -round(4.0 / step)
            start = (k + 0.5) * step + 0.5 * w + 4.0 - 40 * 8e-14
            previous = math.inf
            for i in range(80):
                mu = start + i * 8e-14
                now = quantizer_log_bin_mass(k, mu, 1.0, quantizer).log_mass
                self.assertLessEqual(now, previous, (step, w, i))
                previous = now

    def test_jump_at_the_edge_of_the_regime_is_below_the_stated_bound(self) -> None:
        """The closed form and the box integrals agree to 3e-12 at the edge.

        The mean is moved over the line on which the regime rule changes, its
        edges are found by bisection down to adjacent doubles of the mean, and
        the log mass and its slope on the two sides are compared (the true
        change is below ``1e-15``). The edges are those of the
        ten-standard-deviation rule for a wide box and of the narrow-box
        rule. The measured jump is at most ``9e-13``.

        References:
            [EQ-MEAS-DES-142].

        """
        from uncertis.measurement.design import quantizer_log_bin_mass
        from uncertis.stats.distributions._interval_mass import dithered_far_regime

        worst = 0.0
        worst_slope = 0.0
        edges = 0
        for step, w, sigma, k in (
            (0.2, 0.2, 1.0, -40),
            (0.15, 0.15, 1.0, -60),
            (0.3, 0.1, 1.0, -30),
            (1.0, 0.1, 1.0, -4),
            (1.0, 1.0, 1.0, -6),
            (0.25, 0.25, 1.0, -30),
            (0.2, 0.2, 0.3, -8),
        ):
            quantizer = Quantizer(step=step, dither="non_subtractive", width=w)
            lo, hi = (k - 0.5) * step, (k + 0.5) * step
            first, last = hi + 0.5 * w - 12.0 * sigma, hi + 0.5 * w + 3.0 * sigma
            previous = dithered_far_regime(lo, hi, w, first, sigma)
            for i in range(1, 3001):
                mu = first + (last - first) * i / 3000
                if dithered_far_regime(lo, hi, w, mu, sigma) == previous:
                    continue
                low_mu, high_mu = first + (last - first) * (i - 1) / 3000, mu
                for _ in range(200):
                    mid = 0.5 * (low_mu + high_mu)
                    if dithered_far_regime(lo, hi, w, mid, sigma) == previous:
                        low_mu = mid
                    else:
                        high_mu = mid
                one = quantizer_log_bin_mass(k, low_mu, sigma, quantizer)
                two = quantizer_log_bin_mass(k, high_mu, sigma, quantizer)
                worst = max(worst, abs(one.log_mass - two.log_mass))
                worst_slope = max(worst_slope, rel(one.d_mu, two.d_mu))
                previous = not previous
                edges += 1
        self.assertGreaterEqual(edges, 6)
        self.assertLess(worst, 3e-12)
        self.assertLess(worst_slope, 3e-12)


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
        comparison is at ``8 eps (1 + a^2 + 1 / (Q W))`` (see
        ``cancellation_tolerance``) and the bit statement is the one above.

        References:
            [EQ-MEAS-DES-131].

        """
        for mu, sigma, step, w, k, p, d_m, d_s in BASE_BINS:
            quantizer = Quantizer(step=step, dither="non_subtractive", width=w)
            law = bin_probabilities(mu, sigma, quantizer)
            i = law.indices.index(k)
            lo, hi = (k - 0.5) * step, (k + 0.5) * step
            self.assertGreater(corner(lo, hi, w, mu, sigma), -FAR_CORNER)
            tol = cancellation_tolerance(lo, hi, w, mu, sigma)
            self.assertLess(rel(law.probabilities[i], float.fromhex(p)), tol)
            self.assertLess(rel(law.d_mean[i], float.fromhex(d_m)), tol)
            self.assertLess(rel(law.d_sd[i], float.fromhex(d_s)), tol)

    def test_stored_base_scores(self) -> None:
        """The score of a bin outside the regime is the stored base score.

        ``erfc`` and ``exp`` of the C library may differ by an ulp between
        platforms and the closed form multiplies that (see
        ``cancellation_tolerance``), so the comparison is at ``8 eps (1 + a^2 +
        1 / (Q W))``; on one platform the two are equal bit for bit
        (checked when the values were stored).

        References:
            [EQ-MEAS-DES-134].

        """
        for mu, sigma, step, w, k, d_mu, d_sigma in BASE_SCORES:
            quantizer = Quantizer(step=step, dither="non_subtractive", width=w)
            lo, hi = (k - 0.5) * step, (k + 0.5) * step
            self.assertFalse(in_regime(lo, hi, w, mu, sigma))
            tol = cancellation_tolerance(lo, hi, w, mu, sigma)
            got = quantized_score(MODEL, (mu, sigma), (0.0,), (k,), quantizer)
            self.assertLess(rel(got[0], float.fromhex(d_mu)), tol)
            self.assertLess(rel(got[1], float.fromhex(d_sigma)), tol)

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
