"""Accuracy assurance for log tails of extreme-value, truncated, mixed and Pareto laws.

Log tails (``log_sf``, ``log_cdf``) must stay finite where the tail probability itself
underflows, and the generic ``Truncated`` wrapper must not form a narrow tail mass as a
difference of nearly equal probabilities. Every reference is evaluated with 100-digit
``mpmath`` arithmetic from the exact double-precision parameters and arguments, with the
logarithm taken in the extended-exponent arithmetic of ``mpmath`` (never from a float).

Fixed tolerances (chosen before the fix): ``LOG_TOL`` is the absolute error of a
log tail in units of ``max(1, |value|)``; ``REL_TOL`` is the relative error of a
probability; the Pareto distribution function must reach ``4 eps (1 + alpha)``
relative error.
Negative controls evaluate the naive formula in the test and require that it misses
the same tolerance, so that a test cannot pass for a trivial reason.
"""

from __future__ import annotations

import math
import unittest

from uncertis.stats.distributions.bounded.truncated_normal import TruncatedNormal
from uncertis.stats.distributions.derived.mixture import Mixture
from uncertis.stats.distributions.derived.truncated import Truncated
from uncertis.stats.distributions.extreme.gev import GeneralizedExtremeValue
from uncertis.stats.distributions.location_scale.normal import Normal
from uncertis.stats.distributions.positive.exponential import Exponential
from uncertis.stats.distributions.positive.gamma import Gamma
from uncertis.stats.distributions.positive.pareto import Pareto

try:
    import mpmath as mp
except ImportError as error:  # the high-precision references need mpmath
    raise unittest.SkipTest("mpmath is not installed") from error

_REFERENCE_DIGITS = 100


def setUpModule() -> None:
    """Set the reference precision again when the tests of this module start.

    The precision is one setting of the process, and a module that ran
    earlier may have changed it since this one was imported.
    """
    mp.mp.dps = _REFERENCE_DIGITS


mp.mp.dps = _REFERENCE_DIGITS
M = mp.mpf
LOG_TOL = 1e-12
REL_TOL = 1e-12
EPS = 2.0**-52
SMALLEST = 1e-300


def _log_err(value: float, reference) -> float:
    """Return ``|value - reference| / max(1, |reference|)``; infinite if not finite."""
    if not math.isfinite(value):
        return math.inf
    return float(abs(M(value) - reference) / max(M(1), abs(reference)))


def _rel_err(value: float, reference) -> float:
    """Return ``|value - reference| / reference`` for a positive reference."""
    return float(abs(M(value) - reference) / reference)


# ---------------------------------------------------------------- GEV references


def _gev_log_t(xi: float, x: float):
    """Return ``log t`` with ``t = (1 + xi z)^(-1/xi)`` for ``mu = 0, sigma = 1``."""
    if xi == 0.0:
        return -M(x)
    return -mp.log1p(M(xi) * M(x)) / M(xi)


def _gev_log_sf(xi: float, x: float):
    """Return ``log(-expm1(-t))`` in extended exponent range."""
    log_t = _gev_log_t(xi, x)
    return mp.log(-mp.expm1(-mp.exp(log_t)))


def _gev_log_cdf(xi: float, x: float):
    """Return ``log F = -t`` exactly."""
    return -mp.exp(_gev_log_t(xi, x))


class GevLogTailTests(unittest.TestCase):
    """``GeneralizedExtremeValue`` log tails where ``sf`` or ``cdf`` underflow."""

    def check_sf(self, xi: float, x: float) -> None:
        """Assert ``log_sf`` against the reference."""
        value = GeneralizedExtremeValue(0.0, 1.0, xi).log_sf(x)
        self.assertLessEqual(
            _log_err(value, _gev_log_sf(xi, x)), LOG_TOL, f"xi={xi} x={x} v={value}"
        )

    def check_cdf(self, xi: float, x: float) -> None:
        """Assert ``log_cdf`` against the reference."""
        value = GeneralizedExtremeValue(0.0, 1.0, xi).log_cdf(x)
        self.assertLessEqual(
            _log_err(value, _gev_log_cdf(xi, x)), LOG_TOL, f"xi={xi} x={x} v={value}"
        )

    def test_reported_upper_tail_points(self) -> None:
        """The four reported upper-tail points are finite and exact."""
        for xi, x in ((1e-3, 1e4), (1e-3, 1e10), (0.2, 1e100), (0.5, 1e200)):
            with self.subTest(xi=xi, x=x):
                self.check_sf(xi, x)

    def test_upper_tail_grid_to_1e5(self) -> None:
        """``log_sf`` is exact over a grid reaching ``|log p| = 1e5``."""
        grid = {
            0.0: (800.0, 1e3, 5e3, 3e4, 1e5),
            1e-3: (1e4, 1e5, 1e8, 1e10, 1e13, 1e40),
            0.2: (1e8, 1e20, 1e100, 1e300),
            0.5: (1e8, 1e50, 1e200),
            1.0: (1e8, 1e100),
            -0.01: (99.99, 99.9),
        }
        for xi, points in grid.items():
            for x in points:
                with self.subTest(xi=xi, x=x):
                    self.check_sf(xi, x)

    def test_lower_tail_log_cdf(self) -> None:
        """``log_cdf = -t`` stays finite while ``t`` fits a double."""
        grid = {
            0.0: (-7.0, -9.0, -11.5),
            0.5: (-1.98, -1.999, -1.9999),
            1e-3: (-200.0, -300.0),
            -0.3: (-50.0, -1e3, -1e10),
        }
        for xi, points in grid.items():
            for x in points:
                with self.subTest(xi=xi, x=x):
                    self.check_cdf(xi, x)

    def test_log_cdf_beyond_double_range(self) -> None:
        """``log F = -t`` below ``-1.8e308`` is not a double: it is ``-inf``."""
        law = GeneralizedExtremeValue(0.0, 1.0, 1e-3)
        self.assertEqual(law.log_cdf(-900.0), -math.inf)
        self.assertEqual(law.log_cdf(-1000.0), -math.inf)

    def test_gumbel_switch_neighbours(self) -> None:
        """Shapes next to the ``|xi z| = 1e-280`` switch give the same tail."""
        z = 1e5
        centre = 1e-280 / z
        for xi in (
            centre,
            math.nextafter(centre, 0.0),
            math.nextafter(centre, 1.0),
            -centre,
            math.nextafter(-centre, 0.0),
            math.nextafter(-centre, -1.0),
            1e-300,
            0.0,
        ):
            with self.subTest(xi=xi):
                self.check_sf(xi, z)

    def test_negative_control(self) -> None:
        """The naive ``log(sf)`` is not finite where the probability underflows."""
        law = GeneralizedExtremeValue(0.0, 1.0, 1e-3)
        self.assertEqual(law.sf(1e4), 0.0)
        self.assertEqual(law.cdf(-1000.0 + 0.0), 0.0)

    def test_ordinary_values_unchanged(self) -> None:
        """Probabilities are exact to rounding; they never go through the new route."""
        for xi in (-0.2, 0.0, 0.3):
            law = GeneralizedExtremeValue(0.5, 2.0, xi)
            for x in (-1.0, 0.5, 2.0, 5.0):
                z = (M(x) - M("0.5")) / 2
                if xi == 0:
                    t = mp.exp(-z)
                else:
                    if 1 + M(xi) * z <= 0:
                        continue
                    t = (1 + M(xi) * z) ** (-1 / M(xi))
                self.assertLessEqual(_rel_err(law.sf(x), -mp.expm1(-t)), 1e-14)
                self.assertLessEqual(_rel_err(law.cdf(x), mp.exp(-t)), 1e-14)


# ------------------------------------------------------ truncated normal references


def _tn_masses(lower, upper, x):
    """Return reference ``(log cdf, log sf)`` of the truncated standard normal."""
    lo = None if lower is None else M(lower)
    hi = None if upper is None else M(upper)
    pt = M(x)

    def mass(a, b):
        """Return the standard normal mass of ``[a, b]`` without tail cancellation."""
        a_ = -mp.inf if a is None else a
        b_ = mp.inf if b is None else b
        if a_ > 0:
            return mp.ncdf(-a_) - (mp.ncdf(-b_) if b_ != mp.inf else 0)
        return (mp.ncdf(b_) if b_ != mp.inf else 1) - (
            mp.ncdf(a_) if a_ != -mp.inf else 0
        )

    total = mass(lo, hi)
    return mp.log(mass(lo, pt) / total), mp.log(mass(pt, hi) / total)


class TruncatedNormalLogTailTests(unittest.TestCase):
    """``TruncatedNormal`` log tails where the tail probability underflows."""

    WINDOWS = (
        (30.0, None, (30.5, 31.0, 40.0, 60.0, 100.0, 300.0, 440.0)),
        (8.0, 40.0, (8.5, 20.0, 39.0, 39.968, 39.9999)),
        (None, -30.0, (-30.5, -35.0, -60.0, -100.0, -300.0, -440.0)),
        (37.0, 38.0, (37.0001, 37.5, 37.9, 37.999999)),
        (-40.0, -30.0, (-39.99, -35.0, -30.001)),
    )

    def test_reported_points(self) -> None:
        """The three reported points are finite and exact."""
        cases = (
            (30.0, None, 60.0, "sf"),
            (8.0, 40.0, 39.968, "sf"),
            (None, -30.0, -60.0, "cdf"),
        )
        for lo, hi, x, kind in cases:
            with self.subTest(lo=lo, hi=hi, x=x):
                law = TruncatedNormal(0.0, 1.0, lo, hi)
                ref_cdf, ref_sf = _tn_masses(lo, hi, x)
                if kind == "sf":
                    self.assertEqual(law.sf(x), 0.0)
                    self.assertLessEqual(_log_err(law.log_sf(x), ref_sf), LOG_TOL)
                else:
                    self.assertEqual(law.cdf(x), 0.0)
                    self.assertLessEqual(_log_err(law.log_cdf(x), ref_cdf), LOG_TOL)

    def test_grid_both_tails(self) -> None:
        """``log_cdf`` and ``log_sf`` match the references on every window."""
        for lo, hi, points in self.WINDOWS:
            law = TruncatedNormal(0.0, 1.0, lo, hi)
            for x in points:
                ref_cdf, ref_sf = _tn_masses(lo, hi, x)
                with self.subTest(lo=lo, hi=hi, x=x):
                    self.assertLessEqual(
                        _log_err(law.log_cdf(x), ref_cdf), LOG_TOL, "log_cdf"
                    )
                    self.assertLessEqual(
                        _log_err(law.log_sf(x), ref_sf), LOG_TOL, "log_sf"
                    )

    def test_log_pdf_normalisation(self) -> None:
        """``log_pdf`` divides by the log mass, never by an underflowed mass."""
        for lo, hi in ((30.0, None), (37.0, 38.0), (None, -30.0), (60.0, None)):
            law = TruncatedNormal(0.0, 1.0, lo, hi)
            x = (lo if lo is not None else hi) + (0.01 if lo is not None else -0.01)
            lo_m = None if lo is None else M(lo)
            hi_m = None if hi is None else M(hi)
            if lo is not None:
                mass = mp.ncdf(-lo_m) - (mp.ncdf(-hi_m) if hi_m is not None else 0)
            else:
                mass = mp.ncdf(hi_m)
            ref = -(M(x) ** 2) / 2 - mp.log(mp.sqrt(2 * mp.pi)) - mp.log(mass)
            with self.subTest(lo=lo, hi=hi):
                self.assertLessEqual(_log_err(law.log_pdf(x), ref), LOG_TOL)

    def test_probabilities_unchanged_and_underflow_to_zero(self) -> None:
        """``sf``/``cdf`` keep returning zero where the probability underflows."""
        self.assertEqual(TruncatedNormal(0.0, 1.0, 30.0, None).sf(60.0), 0.0)
        self.assertEqual(TruncatedNormal(0.0, 1.0, None, -30.0).cdf(-60.0), 0.0)
        law = TruncatedNormal(0.0, 1.0, 1.0, 3.0)
        for x in (1.2, 2.0, 2.9):
            ref_cdf, ref_sf = _tn_masses(1.0, 3.0, x)
            self.assertLessEqual(_rel_err(law.cdf(x), mp.exp(ref_cdf)), 1e-14)
            self.assertLessEqual(_rel_err(law.sf(x), mp.exp(ref_sf)), 1e-14)


# ----------------------------------------------------------- Truncated wrapper


def _base_tail_refs(name: str):
    """Return ``(cdf, sf)`` reference functions of the named base law."""
    if name == "normal":
        return (lambda x: mp.ncdf(M(x))), (lambda x: mp.ncdf(-M(x)))
    if name == "exponential":
        return (lambda x: -mp.expm1(-M(x))), (lambda x: mp.exp(-M(x)))
    return (
        (lambda x: mp.gammainc(2, 0, M(x), regularized=True)),
        (lambda x: mp.gammainc(2, M(x), mp.inf, regularized=True)),
    )


def _base_law(name: str):
    """Return the base law named ``name``."""
    if name == "normal":
        return Normal(0.0, 1.0)
    if name == "exponential":
        return Exponential(1.0)
    return Gamma(2.0)


def _trunc_refs(name: str, lower: float, upper: float, x: float):
    """Return reference ``(cdf, sf)`` of the truncated law at ``x``."""
    cdf, sf = _base_tail_refs(name)
    if name == "normal" and lower > 0 or name != "normal" and lower > 5:
        s_lo = sf(lower)
        s_up = sf(upper) if math.isfinite(upper) else M(0)
        mass = s_lo - s_up
        return (s_lo - sf(x)) / mass, (sf(x) - s_up) / mass
    f_lo = cdf(lower) if math.isfinite(lower) else M(0)
    f_up = cdf(upper) if math.isfinite(upper) else M(1)
    mass = f_up - f_lo
    return (cdf(x) - f_lo) / mass, (f_up - cdf(x)) / mass


class TruncatedWrapperTests(unittest.TestCase):
    """``Truncated`` on windows whose mass is tiny."""

    FRACTIONS = (1e-9, 1e-6, 1e-3, 0.1, 0.5, 0.9, 0.999, 1 - 1e-6, 1 - 1e-9)
    WINDOWS = (
        ("normal", 37.0, 38.0),
        ("normal", 10.0, 12.0),
        ("normal", 36.0, 36.5),
        ("normal", 37.0, math.inf),
        ("normal", -12.0, -10.0),
        ("exponential", 690.0, 700.0),
        ("exponential", 100.0, 100.5),
        ("exponential", 600.0, math.inf),
        ("gamma", 680.0, 690.0),
        ("gamma", 650.0, 651.0),
    )

    def points(self, lower: float, upper: float) -> list[float]:
        """Return interior test points of a window."""
        width = (upper - lower) if math.isfinite(upper) else 10.0
        return [lower + f * width for f in self.FRACTIONS if lower + f * width > lower]

    def test_reported_points(self) -> None:
        """The reported failing points reach the tolerance."""
        for lower, upper, x, kind in (
            (37.0, 38.0, 37.999999, "sf"),
            (37.0, 38.0, 37.9, "sf"),
            (10.0, 12.0, 10.000002, "cdf"),
        ):
            with self.subTest(lower=lower, upper=upper, x=x):
                law = Truncated(Normal(0.0, 1.0), lower, upper)
                ref_cdf, ref_sf = _trunc_refs("normal", lower, upper, x)
                if kind == "sf":
                    self.assertLessEqual(_rel_err(law.sf(x), ref_sf), REL_TOL)
                    self.assertLessEqual(
                        _log_err(law.log_sf(x), mp.log(ref_sf)), LOG_TOL
                    )
                else:
                    self.assertLessEqual(_rel_err(law.cdf(x), ref_cdf), REL_TOL)
                    self.assertLessEqual(
                        _log_err(law.log_cdf(x), mp.log(ref_cdf)), LOG_TOL
                    )

    def test_windows_down_to_1e_300(self) -> None:
        """cdf, sf and the log tails are exact on windows of mass down to 1e-300."""
        for name, lower, upper in self.WINDOWS:
            law = Truncated(_base_law(name), lower, upper)
            for x in self.points(lower, upper):
                ref_cdf, ref_sf = _trunc_refs(name, lower, upper, x)
                with self.subTest(base=name, lower=lower, upper=upper, x=x):
                    if ref_cdf > M("1e-300"):
                        self.assertLessEqual(_rel_err(law.cdf(x), ref_cdf), REL_TOL)
                        self.assertLessEqual(
                            _log_err(law.log_cdf(x), mp.log(ref_cdf)), LOG_TOL
                        )
                    if ref_sf > M("1e-300"):
                        self.assertLessEqual(_rel_err(law.sf(x), ref_sf), REL_TOL)
                        self.assertLessEqual(
                            _log_err(law.log_sf(x), mp.log(ref_sf)), LOG_TOL
                        )

    def test_log_pdf_normalisation(self) -> None:
        """``log_pdf`` stays consistent with the exact window mass."""
        law = Truncated(Normal(0.0, 1.0), 37.0, 38.0)
        x = 37.2
        mass = mp.ncdf(-37) - mp.ncdf(-38)
        ref = -(M(x) ** 2) / 2 - mp.log(mp.sqrt(2 * mp.pi)) - mp.log(mass)
        self.assertLessEqual(_log_err(law.log_pdf(x), ref), LOG_TOL)

    def test_negative_control(self) -> None:
        """The naive difference of base tails misses the tolerance."""
        base = Normal(0.0, 1.0)
        x = 37.999999
        naive = (base.sf(x) - base.sf(38.0)) / (base.sf(37.0) - base.sf(38.0))
        _, ref_sf = _trunc_refs("normal", 37.0, 38.0, x)
        self.assertGreater(_rel_err(naive, ref_sf), REL_TOL)

    def test_ordinary_windows_agree_with_the_direct_formula(self) -> None:
        """For mass >= 1e-3 the result equals the plain tail difference to 2 ulp."""
        cases = (
            (Normal(0.0, 1.0), -1.0, 2.0),
            (Normal(0.0, 1.0), 1.0, 3.0),
            (Normal(0.0, 1.0), -3.0, -1.0),
            (Exponential(2.0), 0.1, 1.5),
            (Gamma(2.0), 0.5, 6.0),
        )
        for base, lower, upper in cases:
            law = Truncated(base, lower, upper)
            upper_side = base.cdf(lower) > 0.5
            if upper_side:
                mass = base.sf(lower) - base.sf(upper)
            else:
                mass = base.cdf(upper) - base.cdf(lower)
            for f in (0.2, 0.5, 0.8):
                x = lower + f * (upper - lower)
                if upper_side:
                    cdf = (base.sf(lower) - base.sf(x)) / mass
                    sf = (base.sf(x) - base.sf(upper)) / mass
                else:
                    cdf = (base.cdf(x) - base.cdf(lower)) / mass
                    sf = (base.cdf(upper) - base.cdf(x)) / mass
                with self.subTest(base=type(base).__name__, lower=lower, x=x):
                    self.assertLessEqual(abs(law.cdf(x) - cdf), 2 * math.ulp(cdf))
                    self.assertLessEqual(abs(law.sf(x) - sf), 2 * math.ulp(sf))


# --------------------------------------------------------------------- Mixture


class MixtureLogTailTests(unittest.TestCase):
    """``Mixture`` log tails by log-sum-exp over the component log tails."""

    def mixture(self, weight: float) -> Mixture:
        """Return the two-normal mixture with a tiny second weight."""
        return Mixture((Normal(0.0, 1.0), Normal(10.0, 1.0)), (1.0 - weight, weight))

    def refs(self, law: Mixture, x: float):
        """Return reference ``(log cdf, log sf)`` from the stored weights."""
        w0, w1 = (M(w) for w in law.weights)
        pt = M(x)
        cdf = w0 * mp.ncdf(pt) + w1 * mp.ncdf(pt - 10)
        sf = w0 * mp.ncdf(-pt) + w1 * mp.ncdf(10 - pt)
        return mp.log(cdf), mp.log(sf)

    def test_reported_point(self) -> None:
        """``log_sf(40)`` with a 1e-300 weight is finite and exact."""
        law = self.mixture(1e-300)
        self.assertEqual(law.sf(40.0), 0.0)
        _, ref = self.refs(law, 40.0)
        self.assertLessEqual(_log_err(law.log_sf(40.0), ref), LOG_TOL)

    def test_grid(self) -> None:
        """Both tails are exact over weights and arguments to ``|log p| = 1e5``."""
        for weight in (1e-12, 1e-100, 1e-300):
            law = self.mixture(weight)
            for x in (-440.0, -100.0, -40.0, -10.0, 0.0, 5.0, 10.0, 25.0, 40.0, 100.0):
                ref_cdf, ref_sf = self.refs(law, x)
                with self.subTest(weight=weight, x=x):
                    self.assertLessEqual(_log_err(law.log_cdf(x), ref_cdf), LOG_TOL)
                    self.assertLessEqual(_log_err(law.log_sf(x), ref_sf), LOG_TOL)

    def test_component_with_minus_infinite_log_tail(self) -> None:
        """A component whose log tail is ``-inf`` is skipped, not multiplied."""
        law = Mixture((Exponential(1.0), Normal(0.0, 1.0)), (0.5, 0.5))
        # Below zero the exponential cdf is exactly zero, so log_cdf of that
        # component is -inf and must contribute nothing.
        x = -50.0
        ref = mp.log(M("0.5") * mp.ncdf(M(x)))
        self.assertLessEqual(_log_err(law.log_cdf(x), ref), LOG_TOL)
        self.assertEqual(law.log_cdf(-1e300), -math.inf)

    def test_ordinary_values_unchanged(self) -> None:
        """Probabilities of an ordinary mixture are those of the direct sums."""
        law = self.mixture(0.3)
        for x in (-1.0, 3.0, 9.0):
            direct = math.fsum(
                w * c.cdf(x) for w, c in zip(law.weights, law.components, strict=True)
            )
            self.assertEqual(law.cdf(x), min(max(direct, 0.0), 1.0))


# ---------------------------------------------------------------------- Pareto


def _pareto_refs(scale: float, shape: float, x: float):
    """Return exact references ``(cdf, sf, log_sf, pdf)`` for double inputs."""
    ratio = M(x) / M(scale)
    log_ratio = mp.log(ratio)
    h = M(shape) * log_ratio
    return (
        -mp.expm1(-h),
        mp.exp(-h),
        -h,
        M(shape) / M(scale) * mp.exp(-(M(shape) + 1) * log_ratio),
    )


class ParetoNearScaleTests(unittest.TestCase):
    """``Pareto`` probabilities just above the scale."""

    SCALES = (1.0, 3.7, 1000.0, 1e-5)
    SHAPES = (0.1, 0.5, 1.0, 2.0, 7.3)

    def points(self, scale: float) -> list[float]:
        """Return points from the scale itself to the far tail."""
        out = [scale, math.nextafter(scale, math.inf)]
        out += [scale * (1.0 + 10.0**-k) for k in range(15, 0, -1)]
        out += [1.5 * scale, 2.0 * scale, 5.0 * scale, 1e300 * scale]
        return [p for p in out if math.isfinite(p) and p >= scale]

    def test_reported_points(self) -> None:
        """The reported cdf values reach ``4 eps (1 + alpha)``."""
        for scale, eps in ((3.7, 1e-13), (3.7, 1e-7), (1000.0, 1e-10)):
            x = scale * (1.0 + eps)
            ref = _pareto_refs(scale, 2.0, x)[0]
            self.assertLessEqual(
                _rel_err(Pareto(scale, 2.0).cdf(x), ref), 4 * EPS * 3.0
            )

    def test_grid(self) -> None:
        """cdf, sf, log_sf, log_cdf and pdf are exact to rounding on the whole grid."""
        for scale in self.SCALES:
            for shape in self.SHAPES:
                law = Pareto(scale, shape)
                bound = 4 * EPS * (1.0 + shape)
                for x in self.points(scale):
                    cdf, sf, log_sf, pdf = _pareto_refs(scale, shape, x)
                    with self.subTest(scale=scale, shape=shape, x=x):
                        if x == scale:
                            self.assertEqual(law.cdf(x), 0.0)
                            self.assertEqual(law.sf(x), 1.0)
                            continue
                        self.assertLessEqual(_rel_err(law.cdf(x), cdf), bound, "cdf")
                        if sf > M("1e-300"):
                            # exp(-h) amplifies the relative error of h by h.
                            h = shape * math.log(x / scale)
                            self.assertLessEqual(
                                _rel_err(law.sf(x), sf), bound * (1.0 + h), "sf"
                            )
                        self.assertLessEqual(
                            _log_err(law.log_sf(x), log_sf), bound, "log_sf"
                        )
                        self.assertLessEqual(
                            _log_err(law.log_cdf(x), mp.log(cdf)), 1e-14, "log_cdf"
                        )
                        if pdf > M("1e-300"):
                            # The log density has absolute rounding error
                            # eps |log pdf|, which exp turns into a relative one.
                            conditioning = 1.0 + abs(math.log(float(pdf)))
                            self.assertLessEqual(
                                _rel_err(law.pdf(x), pdf), bound * conditioning, "pdf"
                            )

    def test_scale_with_overflowing_ratio(self) -> None:
        """``x / x_m`` overflowing does not make ``log_sf`` infinite."""
        law = Pareto(1e-10, 2.0)
        x = 1e308
        _, _, log_sf, _ = _pareto_refs(1e-10, 2.0, x)
        self.assertLessEqual(_log_err(law.log_sf(x), log_sf), 1e-14)

    def test_negative_control(self) -> None:
        """The division form misses the tolerance at ``x_m (1 + 1e-13)``."""
        scale, shape = 3.7, 2.0
        x = scale * (1.0 + 1e-13)
        naive = -math.expm1(-shape * math.log(x / scale))
        ref = _pareto_refs(scale, shape, x)[0]
        self.assertGreater(_rel_err(naive, ref), 4 * EPS * (1.0 + shape))


if __name__ == "__main__":
    unittest.main()
