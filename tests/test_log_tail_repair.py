"""Log-space tails of ``log_cdf`` and ``log_sf`` (ADR-0352).

``log_cdf`` and ``log_sf`` used to return ``-inf`` (or a few digits) where the
probability itself underflows although its logarithm is an ordinary double.
The repair takes the logarithm of the probability exactly as before while the
probability is at least ``LOG_TAIL_SWITCH = 1e-314`` (a subnormal number, below
the smallest normal double ``2.2250738585072014e-308``) and uses a log-space
evaluation below it. This module checks that

* the outputs in the ordinary range are bit-for-bit those of the previous
  route, whose generic form is frozen below (``old_log_cdf``, ``old_log_sf``)
  and whose family-specific overrides are frozen in ``OVERRIDDEN``;
* ``log_sf`` and ``log_cdf`` are monotone in ``x`` across the switch point and
  agree there with the logarithm of the probability within a few units in the
  last place plus the rounding of the subnormal probability;
* the discrete tail sums agree with an independent log-sum-exp over the whole
  tail, and a failing routine leaves the old value instead of raising;
* the closed forms and the family relations hold at points the stored
  references do not reach;
* ``isf(1)`` is ``+0.0`` for the exponential and Rayleigh laws (it was
  ``-0.0``).

The values the stored mpmath references check (all 3278 records, including
the extra families) are in ``tests/test_distribution_tail_parity.py``.

References:
    [REF-ROSS-2019, Chapter 4], [REF-CASELLA-BERGER-2002, Chapter 1]. The
    algorithms are [EQ-NUM-LOGTAIL-001], [EQ-NUM-LOGTAIL-002],
    [EQ-DIST-BASE-006] and [EQ-DIST-BASE-007].

"""

from __future__ import annotations

import contextlib
import importlib
import math
import struct
import unittest
from collections.abc import Callable
from typing import Any
from unittest import mock

from uncertis.stats import distributions as d
from uncertis.stats.distributions import _log_tails

SWITCH = _log_tails.LOG_TAIL_SWITCH

CONTINUOUS: dict[str, Callable[[], Any]] = {
    "Exponential(1)": lambda: d.Exponential(1.0),
    "Exponential(0.25)": lambda: d.Exponential(0.25),
    "Exponential(1e-200)": lambda: d.Exponential(1e-200),
    "Weibull(0.5,1)": lambda: d.Weibull(0.5, 1.0),
    "Weibull(2,3)": lambda: d.Weibull(2.0, 3.0),
    "Weibull(10,0.5)": lambda: d.Weibull(10.0, 0.5),
    "Rayleigh(1)": lambda: d.Rayleigh(1.0),
    "Rayleigh(1e200)": lambda: d.Rayleigh(1e200),
    "Pareto(1,3)": lambda: d.Pareto(1.0, 3.0),
    "Pareto(0.5,12)": lambda: d.Pareto(0.5, 12.0),
    "Pareto(1,1e-300)": lambda: d.Pareto(1.0, 1e-300),
    "GPD(0,1,0)": lambda: d.GeneralizedPareto(0.0, 1.0, 0.0),
    "GPD(0,1e100,0)": lambda: d.GeneralizedPareto(0.0, 1e100, 0.0),
    "GPD(0,2.5,0.3)": lambda: d.GeneralizedPareto(0.0, 2.5, 0.3),
    "GPD(1,0.5,-0.2)": lambda: d.GeneralizedPareto(1.0, 0.5, -0.2),
    "Gumbel(0,1)": lambda: d.Gumbel(0.0, 1.0),
    "Gumbel(2,0.5)": lambda: d.Gumbel(2.0, 0.5),
    "GumbelMin(0,1)": lambda: d.Gumbel(0.0, 1.0, "min"),
    "Logistic(0,1)": lambda: d.Logistic(0.0, 1.0),
    "Logistic(3,0.5)": lambda: d.Logistic(3.0, 0.5),
    "Cauchy(0,1)": lambda: d.Cauchy(0.0, 1.0),
    "Cauchy(0,1e-300)": lambda: d.Cauchy(0.0, 1e-300),
    "LogNormal(0,1)": lambda: d.LogNormal(0.0, 1.0),
    "LogNormal(2,0.25)": lambda: d.LogNormal(2.0, 0.25),
    "LogNormal(-5,3)": lambda: d.LogNormal(-5.0, 3.0),
    "Gamma(0.1,1)": lambda: d.Gamma(0.1, 1.0),
    "Gamma(2.5,0.5)": lambda: d.Gamma(2.5, 0.5),
    "Gamma(1000,8)": lambda: d.Gamma(1000.0, 8.0),
    "ChiSquare(1)": lambda: d.ChiSquare(1.0),
    "ChiSquare(5)": lambda: d.ChiSquare(5.0),
    "ChiSquare(250)": lambda: d.ChiSquare(250.0),
    "Beta(0.5,0.5)": lambda: d.Beta(0.5, 0.5),
    "Beta(2,5)": lambda: d.Beta(2.0, 5.0),
    "Beta(100,150)": lambda: d.Beta(100.0, 150.0),
    "F(1,200)": lambda: d.FisherF(1.0, 200.0),
    "F(200,5)": lambda: d.FisherF(200.0, 5.0),
    "F(5,5)": lambda: d.FisherF(5.0, 5.0),
    "StudentT(1.5)": lambda: d.StudentT(1.5),
    "StudentT(5)": lambda: d.StudentT(5.0),
    "StudentT(30,2,0.5)": lambda: d.StudentT(30.0, 2.0, 0.5),
}

DISCRETE: dict[str, Callable[[], Any]] = {
    "Poisson(0.01)": lambda: d.Poisson(0.01),
    "Poisson(3.5)": lambda: d.Poisson(3.5),
    "Poisson(100)": lambda: d.Poisson(100.0),
    "Poisson(1000)": lambda: d.Poisson(1000.0),
    "Binomial(10,0.3)": lambda: d.Binomial(10, 0.3),
    "Binomial(100,0.01)": lambda: d.Binomial(100, 0.01),
    "Binomial(1000,0.5)": lambda: d.Binomial(1000, 0.5),
    "Binomial(1000,0.999)": lambda: d.Binomial(1000, 0.999),
    "Geometric(0.5)": lambda: d.Geometric(0.5),
    "Geometric(0.1)": lambda: d.Geometric(0.1),
    "Geometric(1e-5)": lambda: d.Geometric(1e-5),
    "NegativeBinomial(5,0.5)": lambda: d.NegativeBinomial(5, 0.5),
    "NegativeBinomial(1000,0.5)": lambda: d.NegativeBinomial(1000, 0.5),
    "NegativeBinomial(3,0.9)": lambda: d.NegativeBinomial(3, 0.9),
}


def old_log_cdf(law: Any, x: float) -> float:
    """Return ``log_cdf`` as the generic mixin computed it before ADR-0352.

    References:
        [EQ-DIST-BASE-002]. This is a frozen copy of the previous route.

    """
    value = float(law.cdf(x))
    if value > 0.5:
        return math.log1p(-float(law.sf(x)))
    return math.log(value) if value > 0.0 else -math.inf


def old_log_sf(law: Any, x: float) -> float:
    """Return ``log_sf`` as the generic mixin computed it before ADR-0352.

    References:
        [EQ-DIST-BASE-002]. This is a frozen copy of the previous route.

    """
    value = float(law.sf(x))
    if value > 0.5:
        return math.log1p(-float(law.cdf(x)))
    return math.log(value) if value > 0.0 else -math.inf


def rayleigh_log_sf(law: Any, x: float) -> float:
    """Return the Rayleigh override ``-x^2/(2 s^2)`` (``-0.0`` at ``x <= 0``).

    References:
        [EQ-DIST-RAYLEIGH-001]. Frozen copy of the existing override.

    """
    if x <= 0.0:
        return -0.0
    ratio = x / law.scale
    return -(0.5 * ratio * ratio)


def pareto_log_sf(law: Any, x: float) -> float:
    """Return the Pareto override ``-alpha log(x/x_m)`` (``0`` below ``x_m``).

    References:
        [EQ-DIST-PARETO-001]. Frozen copy of the existing override.

    """
    if x < law.scale:
        return 0.0
    return -law.shape * math.log(x / law.scale)


def gpd_log_sf(law: Any, x: float) -> float:
    """Return the generalized Pareto override ``-y`` (``0`` below ``mu``).

    References:
        [EQ-DIST-GPD-001]. Frozen copy of the existing override.

    """
    y = law._reduced(x)
    return 0.0 if y == -math.inf else -y


OVERRIDDEN: dict[tuple[str, str], Callable[[Any, float], float]] = {
    ("Rayleigh", "log_sf"): rayleigh_log_sf,
    ("Pareto", "log_sf"): pareto_log_sf,
    ("GeneralizedPareto", "log_sf"): gpd_log_sf,
}


def frozen(law: Any, name: str) -> Callable[[float], float]:
    """Return the frozen previous ``log_cdf`` or ``log_sf`` of a law.

    References:
        [EQ-DIST-BASE-002]. No new equation.

    """
    override = OVERRIDDEN.get((type(law).__name__, name))
    if override is not None:
        return lambda x: override(law, x)
    generic = old_log_cdf if name == "log_cdf" else old_log_sf
    return lambda x: generic(law, x)


def quantile_points(law: Any, discrete: bool, extended: bool = True) -> list[float]:
    """Return a dense grid of points spanning both tails and the bulk.

    The points are quantiles and inverse survival values at levels from
    ``1e-250`` to ``1 - 1e-12``, with a linear grid between the extreme ones.
    With ``extended`` the levels ``1e-300``, ``1e-305``, ``2.3e-308``,
    ``1e-310`` and ``1e-311`` are added, so that the grid reaches the numbers
    just above the switch (normal doubles and the first subnormals).

    References:
        No mathematical equation is evaluated.

    """
    points: set[float] = set()
    levels = (1e-250, 1e-150, 1e-80, 1e-30, 1e-12, 1e-6, 1e-3, 0.05, 0.25, 0.5)
    if extended:
        levels = (1e-300, 1e-305, 2.3e-308, 1e-310, 1e-311, *levels)
    for level in levels:
        for method in (law.quantile, law.isf):
            try:
                points.add(float(method(level)))
            except (ValueError, OverflowError, ArithmeticError):
                continue
    for level in (0.75, 0.95, 0.999, 1.0 - 1e-6, 1.0 - 1e-12):
        try:
            points.add(float(law.quantile(level)))
        except (ValueError, OverflowError, ArithmeticError):
            continue
    finite = sorted(p for p in points if math.isfinite(p) and abs(p) < 1e300)
    if len(finite) >= 2:
        low, high = finite[0], finite[-1]
        for i in range(31):
            points.add(low + (high - low) * i / 30.0)
    result = sorted(p for p in points if math.isfinite(p))
    if discrete:
        return sorted({float(math.floor(p)) for p in result})
    return result


def same_bits(a: float, b: float) -> bool:
    """Return whether two floats are identical, signed zeros and NaN included.

    References:
        No mathematical equation is evaluated.

    """
    return struct.pack("<d", a) == struct.pack("<d", b)


def ordered(x: float) -> int:
    """Map a double to an integer that increases with the double.

    References:
        No mathematical equation is evaluated.

    """
    (bits,) = struct.unpack("<q", struct.pack("<d", x))
    return bits if bits >= 0 else -(bits & 0x7FFFFFFFFFFFFFFF)


def from_ordered(i: int) -> float:
    """Invert :func:`ordered`.

    References:
        No mathematical equation is evaluated.

    """
    bits = i if i >= 0 else (-i) | (1 << 63)
    (x,) = struct.unpack("<d", struct.pack("<Q", bits))
    return x


def locate(law: Any, side: str, target: float) -> float | None:
    """Return the last double whose ``cdf`` (or ``sf``) is at least ``target``.

    The search brackets the median by doubling a step, then bisects the
    ordered bit patterns. ``cdf`` and ``sf`` are not changed by the repair, so
    they are the independent yardstick here. ``None`` if no bracket is found.

    References:
        No mathematical equation is evaluated.

    """
    function = law.sf if side == "sf" else law.cdf
    sign = 1.0 if side == "sf" else -1.0
    centre = float(law.quantile(0.5))
    step = max(abs(centre), 1.0)
    good = centre
    bad = centre + sign * step
    for _ in range(1100):
        if function(bad) < target:
            break
        good = bad
        step *= 2.0
        bad = centre + sign * step
        if not math.isfinite(bad):
            return None
    else:
        return None
    low, high = ordered(good), ordered(bad)
    while abs(high - low) > 1:
        middle = (low + high) // 2
        if function(from_ordered(middle)) >= target:
            low = middle
        else:
            high = middle
    return from_ordered(low)


def log_sum_exp(values: list[float]) -> float:
    """Return ``log(sum(exp(v)))`` with the usual shift by the maximum.

    References:
        No mathematical equation is evaluated.

    """
    top = max(values)
    return top + math.log(math.fsum(math.exp(v - top) for v in values))


# Laws whose log tail no longer takes the frozen route: the Pareto law forms
# ``log(x / x_m)`` with ``log1p`` near the scale (ADR-0482). On the grid, where
# the quotient is exact, the two routes agree to the last bits of the two
# library functions, which is not the same bit on every platform.
REROUTED = frozenset({"Pareto"})


class BitwisePreservationTests(unittest.TestCase):
    """Outputs in the ordinary range are exactly those of the previous route.

    References:
        [EQ-DIST-BASE-002], [EQ-DIST-BASE-006]. No new equation.

    """

    def check(self, laws: dict[str, Callable[[], Any]], discrete: bool) -> int:
        """Compare every law on its grid; return the number of comparisons.

        References:
            No mathematical equation is evaluated.

        """
        compared = 0
        for name, build in laws.items():
            law = build()
            for x in quantile_points(law, discrete):
                for method, primary in (("log_cdf", "cdf"), ("log_sf", "sf")):
                    probability = float(getattr(law, primary)(x))
                    if probability < SWITCH:
                        continue
                    new = float(getattr(law, method)(x))
                    old = frozen(law, method)(x)
                    compared += 1
                    if type(law).__name__ in REROUTED:
                        self.assertLessEqual(
                            abs(new - old),
                            4.0 * 2.0**-52 * abs(old),
                            f"{name} {method}({x!r}): {new!r} != {old!r}",
                        )
                        continue
                    self.assertTrue(
                        same_bits(new, old),
                        f"{name} {method}({x!r}): {new!r} != {old!r}",
                    )
        return compared

    def test_continuous_laws_are_bitwise_unchanged(self) -> None:
        """``log_cdf`` and ``log_sf`` of every continuous law keep their bits.

        References:
            [EQ-DIST-BASE-002]. No new equation.

        """
        self.assertGreater(self.check(CONTINUOUS, False), 3000)

    def test_discrete_laws_are_bitwise_unchanged(self) -> None:
        """``log_cdf`` and ``log_sf`` of every count law keep their bits.

        References:
            [EQ-DIST-BASE-002]. No new equation.

        """
        self.assertGreater(self.check(DISCRETE, True), 300)

    def test_untouched_overrides_are_unchanged(self) -> None:
        """The normal and Laplace laws keep their own accurate overrides.

        References:
            [EQ-DIST-NORM-007]. The two laws are not in the repair.

        """
        for cls in (d.Normal, d.Laplace):
            self.assertIn("log_cdf", vars(cls))
            self.assertIn("log_sf", vars(cls))
        self.assertAlmostEqual(
            d.Laplace(0.0, 1.0).log_sf(800.0), -800.0 - math.log(2.0), places=12
        )
        self.assertAlmostEqual(
            d.Normal(0.0, 1.0).log_sf(40.0), -804.6084420137538, places=9
        )

    def test_switch_is_applied_at_the_declared_probability(self) -> None:
        """The deep route runs only below the switch, never at or above it.

        The hook is counted through a patch: the exponential law at the point
        where ``sf`` equals ``1.1e-314`` must not reach it, at ``0.9e-314`` it
        must.

        References:
            [EQ-DIST-BASE-006]. No new equation.

        """
        law = d.Exponential(1.0)
        calls: list[float] = []
        original = d.Exponential._log_sf_deep

        def spy(self: Any, x: float, value: float) -> float:
            """Record the call and delegate.

            References:
                [EQ-DIST-BASE-006]. No new equation.

            """
            calls.append(x)
            return original(self, x, value)

        with mock.patch.object(d.Exponential, "_log_sf_deep", spy):
            law.log_sf(-math.log(1.1e-314))
            self.assertEqual(calls, [])
            law.log_sf(-math.log(0.9e-314))
            self.assertEqual(len(calls), 1)
            law.log_sf(5.0)
            self.assertEqual(len(calls), 1)


class SwitchContinuityTests(unittest.TestCase):
    """The log-space route joins the logarithm of the probability smoothly.

    References:
        [EQ-DIST-BASE-006]. No new equation.

    """

    CASES: tuple[tuple[str, str], ...] = (
        ("Exponential(1)", "sf"),
        ("Exponential(1)", "cdf"),
        ("Weibull(2,3)", "sf"),
        ("Weibull(2,3)", "cdf"),
        ("Rayleigh(1)", "cdf"),
        ("Gumbel(0,1)", "sf"),
        ("Gumbel(0,1)", "cdf"),
        ("GumbelMin(0,1)", "sf"),
        ("GumbelMin(0,1)", "cdf"),
        ("Logistic(0,1)", "sf"),
        ("Logistic(0,1)", "cdf"),
        ("Cauchy(0,1e-300)", "sf"),
        ("Cauchy(0,1e-300)", "cdf"),
        ("LogNormal(0,1)", "sf"),
        ("LogNormal(0,1)", "cdf"),
        ("Gamma(2.5,0.5)", "sf"),
        ("Gamma(2.5,0.5)", "cdf"),
        ("Gamma(1000,8)", "sf"),
        ("Gamma(1000,8)", "cdf"),
        ("ChiSquare(5)", "sf"),
        ("ChiSquare(5)", "cdf"),
        ("Beta(2,5)", "cdf"),
        ("Beta(100,150)", "sf"),
        ("Beta(100,150)", "cdf"),
        ("F(5,5)", "sf"),
        ("F(5,5)", "cdf"),
        ("F(200,5)", "cdf"),
        ("StudentT(5)", "sf"),
        ("StudentT(5)", "cdf"),
        ("StudentT(30,2,0.5)", "sf"),
        ("Pareto(1,3)", "sf"),
        ("GPD(0,2.5,0.3)", "sf"),
        ("GPD(0,2.5,0.3)", "cdf"),
    )

    def test_monotone_and_continuous_across_the_switch(self) -> None:
        """From probability ``1e-300`` to ``1e-320`` the log tail falls smoothly.

        For ``t = 300, ..., 320`` the point ``x_t`` where the probability
        crosses ``10^-t`` is located with the unchanged ``cdf``/``sf``. While
        the probability is at least the switch (``1e-314``) the old value is
        returned, and it has the same bits as ``log`` of the probability.
        Below it the log-space route is used; it must agree with ``log`` of
        the probability within 8 units in the last place of the value plus
        the rounding of the subnormal itself
        (half a unit of ``5e-324`` in the probability, relative ``2.5e-324/p``
        in the logarithm, twice for safety). Along ``x`` it must decrease
        (``log_sf``) or increase (``log_cdf``) strictly.

        References:
            [EQ-DIST-BASE-006]. No new equation.

        """
        subnormal_points = 0
        for name, side in self.CASES:
            law = CONTINUOUS[name]()
            log_function = law.log_sf if side == "sf" else law.log_cdf
            probability = law.sf if side == "sf" else law.cdf
            previous: float | None = None
            previous_x: float | None = None
            for t in range(300, 321):
                x = locate(law, side, 10.0**-t)
                self.assertIsNotNone(x, f"{name} {side} {t}")
                assert x is not None
                p = probability(x)
                value = log_function(x)
                if p >= SWITCH:
                    old = frozen(law, f"log_{side}")(x)
                    self.assertTrue(same_bits(value, old), f"{name} {side} t={t}")
                else:
                    subnormal_points += 1
                    reference = math.log(p)
                    allowance = 8.0 * math.ulp(reference) + 1.0e-323 / p
                    self.assertLessEqual(
                        abs(value - reference), allowance, f"{name} {side} t={t}"
                    )
                if previous is not None and x != previous_x:
                    self.assertLess(value, previous, f"{name} {side} t={t}")
                previous, previous_x = value, x
        self.assertGreater(subnormal_points, 100)

    def test_adjacent_doubles_across_the_switch(self) -> None:
        """The change between neighbouring doubles at the switch is the hazard.

        At the double ``x`` where ``sf`` first drops below the switch and the
        one before it, ``log_sf`` changes by ``-h dx`` with ``h = pdf/sf``,
        within 8 units in the last place of the value. A jump between the
        two routes would show here.

        References:
            [EQ-DIST-BASE-006]. No new equation.

        """
        for name, side in (
            ("Exponential(1)", "sf"),
            ("Gumbel(0,1)", "sf"),
            ("Logistic(0,1)", "sf"),
            ("Gamma(2.5,0.5)", "sf"),
            ("Gamma(1000,8)", "sf"),
            ("Beta(100,150)", "sf"),
            ("StudentT(5)", "sf"),
            ("LogNormal(0,1)", "sf"),
        ):
            law = CONTINUOUS[name]()
            good = locate(law, side, SWITCH)
            assert good is not None
            bad = math.nextafter(good, math.inf)
            self.assertGreaterEqual(law.sf(good), SWITCH)
            self.assertLess(law.sf(bad), SWITCH)
            before, after = law.log_sf(good), law.log_sf(bad)
            hazard_step = math.exp(law.log_pdf(good) - before + math.log(bad - good))
            # The old value just above the switch has the rounding of the
            # subnormal, 2.5e-324/p, besides the 8 units.
            allowance = 8.0 + 2.5e-324 / law.sf(good) / math.ulp(before)
            error = abs((after - before) + hazard_step) / math.ulp(before)
            self.assertLessEqual(error, allowance, name)


class TailSumTests(unittest.TestCase):
    """The discrete tails against an independent sum, and the fallback.

    References:
        [EQ-DIST-BASE-007], [REF-ROSS-2019, Chapter 4].

    """

    def test_lower_tails_match_the_full_log_sum_exp(self) -> None:
        """Summing every mass of the tail with ``log_pmf`` gives the same value.

        The independent route adds all terms ``0..k`` (no ratio recurrence,
        no stopping rule), shifted by their maximum.

        References:
            [EQ-DIST-BASE-007]. No new equation.

        """
        cases = (
            (d.Poisson(1000.0), 16),
            (d.Poisson(1000.0), 0),
            (d.Poisson(1000.0), 72),
            (d.Binomial(1000, 0.999), 569),
            (d.Binomial(1000, 0.999), 0),
            (d.NegativeBinomial(2000, 0.5), 0),
            (d.NegativeBinomial(2000, 0.5), 5),
        )
        for law, k in cases:
            self.assertLess(law.cdf(k), SWITCH)
            expected = log_sum_exp([law.log_pmf(j) for j in range(k + 1)])
            self.assertAlmostEqual(law.log_cdf(k) / expected, 1.0, places=13)

    def test_upper_tails_match_the_full_log_sum_exp(self) -> None:
        """The same check for the upper tails, summed far past the mode.

        References:
            [EQ-DIST-BASE-007]. No new equation.

        """
        cases = (
            (d.Poisson(1000.0), 2633, 6000),
            (d.Poisson(100.0), 1363, 3000),
            (d.Poisson(0.01), 110, 400),
            (d.Binomial(2000, 0.5), 1999, 2001),
            (d.Binomial(1000, 0.001), 200, 1001),
            (d.NegativeBinomial(5, 0.5), 5000, 20000),
            (d.NegativeBinomial(3, 0.9), 400, 3000),
        )
        for law, k, stop in cases:
            self.assertLess(law.sf(k), SWITCH)
            expected = log_sum_exp([law.log_pmf(j) for j in range(k + 1, stop)])
            self.assertAlmostEqual(law.log_sf(k) / expected, 1.0, places=13)

    def test_geometric_closed_forms(self) -> None:
        """``log S(k) = -(k+1) log 2`` and the lower tail of a tiny ``p``.

        The lower tail uses ``F(k) = 1 - (1-p)^(k+1)``, which is ``(k+1) p`` to
        double precision for ``p = 1e-300``.

        References:
            [EQ-DIST-BASE-006]. No new equation.

        """
        for k in (1500, 2000, 100000):
            self.assertAlmostEqual(
                d.Geometric(0.5).log_sf(k) / (-(k + 1) * math.log(2.0)), 1.0, places=14
            )
        for k in (0, 4, 1000):
            expected = math.log((k + 1) * 1e-300)
            self.assertAlmostEqual(
                d.Geometric(1e-300).log_cdf(k) / expected, 1.0, places=13
            )
        self.assertEqual(d.Geometric(0.5).log_sf(-1), 0.0)
        self.assertEqual(d.Geometric(1.0).log_sf(0), -math.inf)

    def test_failed_routine_returns_the_old_value_not_an_exception(self) -> None:
        """A log-space routine that fails leaves the old result.

        The routines are replaced by ones that raise ``ArithmeticError`` or
        return ``nan``; every law then returns ``log(cdf)`` or ``log(sf)`` as
        the code did before the repair, and never raises.

        References:
            [EQ-DIST-BASE-007]. No new equation.

        """

        def failing(*args: Any, **kwargs: Any) -> float:
            """Raise as a routine that does not converge.

            References:
                No mathematical equation is evaluated.

            """
            raise ArithmeticError("not converged")

        def declining(*args: Any, **kwargs: Any) -> float:
            """Return ``nan`` as a routine that declines the point.

            References:
                No mathematical equation is evaluated.

            """
            return math.nan

        points = (
            (d.Poisson(1000.0), "log_cdf", 16),
            (d.Poisson(1000.0), "log_sf", 2633),
            (d.Binomial(1000, 0.999), "log_cdf", 569),
            (d.NegativeBinomial(5, 0.5), "log_sf", 5000),
            (d.Gamma(3.0, 1.0), "log_sf", 1000.0),
            (d.Gamma(3.0, 1.0), "log_cdf", 1e-150),
            (d.Beta(2.0, 3.0), "log_cdf", 1e-200),
            (d.StudentT(3.0), "log_sf", 1e110),
        )
        names = ("log_gamma_lower_tail", "log_gamma_upper_tail", "log_beta_tail")
        modules = [
            importlib.import_module(f"uncertis.stats.distributions.{module}")
            for module in (
                "discrete.poisson",
                "discrete.binomial",
                "discrete.negative_binomial",
                "positive.gamma",
                "bounded.beta",
                "location_scale.student_t",
            )
        ]
        for replacement in (failing, declining):
            with contextlib.ExitStack() as stack:
                for module in modules:
                    for name in names:
                        if hasattr(module, name):
                            stack.enter_context(
                                mock.patch.object(module, name, replacement)
                            )
                for law, method, x in points:
                    primary = "cdf" if method == "log_cdf" else "sf"
                    value = getattr(law, primary)(x)
                    self.assertLess(value, SWITCH)
                    expected = math.log(value) if value > 0.0 else -math.inf
                    self.assertEqual(getattr(law, method)(x), expected, (law, x))

    def test_large_means_do_not_raise(self) -> None:
        """Tails that needed over 100000 terms are now ordinary evaluations.

        These raised ``ArithmeticError`` in the first version. The deep route
        now runs only below ``1e-314``, so each point lies at a log level of
        -725 or below: the value is finite, not above zero,
        and the one with a reference (50-digit computation) agrees with it.

        References:
            [EQ-DIST-BASE-007]. No new equation.

        """
        self.assertAlmostEqual(
            d.Poisson(1e9).log_cdf(998600000) / -985.16675049651946,
            1.0,
            delta=1e-12,
        )
        for law, method, x in (
            (d.Poisson(1e10), "log_cdf", 1e10 - 80e5),
            (d.Poisson(1e11), "log_cdf", 1e11 - 30e6),
            (d.Binomial(10**11, 0.5), "log_cdf", 5e10 - 9e6),
            (d.NegativeBinomial(1, 1e-4), "log_sf", 8000000),
            (d.NegativeBinomial(2, 1e-5), "log_sf", 80000000),
        ):
            self.assertLess(getattr(law, method.replace("log_", ""))(x), SWITCH)
            value = getattr(law, method)(x)
            self.assertTrue(math.isfinite(value) and value < -709.0, repr(law))

    def test_boundary_and_degenerate_cases(self) -> None:
        """Support edges give ``-inf`` or the unchanged value; ``p`` edges too.

        References:
            [EQ-DIST-BASE-007]. No new equation.

        """
        self.assertEqual(d.Poisson(1000.0).log_cdf(-1), -math.inf)
        self.assertEqual(d.Poisson(1000.0).log_sf(-1), 0.0)
        self.assertEqual(d.Poisson(0.0).log_sf(0), -math.inf)
        self.assertEqual(d.Binomial(10, 0.3).log_sf(10), -math.inf)
        self.assertEqual(d.Binomial(10, 0.3).log_sf(1e300), -math.inf)
        self.assertEqual(d.Binomial(1000, 1.0).log_cdf(5), -math.inf)
        self.assertEqual(d.Binomial(1000, 0.0).log_sf(5), -math.inf)
        self.assertEqual(d.NegativeBinomial(5, 1.0).log_sf(0), -math.inf)
        # Far beyond the mode the tail is one mass: its logarithm is huge but a double.
        self.assertLess(d.Poisson(1000.0).log_sf(1e300), -1e300)
        self.assertLess(d.NegativeBinomial(5, 0.5).log_sf(1e300), -1e298)
        self.assertEqual(d.Poisson(1000.0).log_cdf(-math.inf), -math.inf)
        self.assertEqual(d.Poisson(1000.0).log_sf(math.inf), -math.inf)
        self.assertEqual(d.Poisson(1000.0).log_cdf(0.5), -1000.0)


# References for large parameters: log F or log S at an integer point, computed
# offline with mpmath at 50 digits from the incomplete-gamma and incomplete-beta
# identities (Poisson: Q(k+1, lam) and P(k+1, lam); binomial: I_(1-p)(n-k, k+1)
# and I_p(k+1, n-k); negative binomial: I_p(r, k+1) and I_(1-p)(k+1, r)), whose
# agreement with explicit sums of the masses was checked at small parameters.
LARGE_COUNT_REFERENCES: tuple[tuple[str, tuple[float, ...], str, int, float], ...] = (
    ("Poisson", (1e6,), "log_cdf", 945817, -1500.0367079871311),
    ("Poisson", (1e6,), "log_sf", 1055178, -1500.0110848108194),
    ("Poisson", (1e9,), "log_cdf", 998271290, -1500.0005612060341),
    ("Poisson", (1e9,), "log_sf", 1001729706, -1500.0016217068018),
    ("Poisson", (1e10,), "log_cdf", 9994532263, -1500.0003590348248),
    ("Poisson", (1e10,), "log_sf", 10005468732, -1500.0001477264211),
    ("Binomial", (10**8, 0.5), "log_cdf", 49726588, -1500.0052303409559),
    ("Binomial", (10**8, 0.5), "log_sf", 50273411, -1500.0052303409559),
    ("Binomial", (10**11, 0.5), "log_cdf", 49991353962, -1500.0001100140342),
    ("Binomial", (10**11, 0.5), "log_sf", 50008646037, -1500.0001100140342),
    ("Binomial", (10**8, 0.3), "log_cdf", 29749613, -1500.0061753312880),
    ("Binomial", (10**8, 0.3), "log_sf", 30250785, -1500.0114490764487),
    ("NegativeBinomial", (1, 1e-4), "log_sf", 14999249, -1500.0000012501251),
    ("NegativeBinomial", (2, 1e-5), "log_sf", 150731120, -1500.0000007063392),
    ("NegativeBinomial", (2, 1e-4), "log_sf", 15072433, -1500.0000662531427),
    # Subnormal band at log level -725 (probability about 1e-315): 50-digit sums.
    ("Poisson", (1e6,), "log_cdf", 962281, -725.0085762329932),
    ("Poisson", (1e6,), "log_sf", 1038198, -725.0091878748561),
    ("Poisson", (1e9,), "log_cdf", 998799869, -725.0008146355985),
    ("Poisson", (1e9,), "log_sf", 1001200610, -725.0008589034288),
    ("Poisson", (1e10,), "log_cdf", 9996204336, -725.0003037871313),
    ("Poisson", (1e10,), "log_sf", 10003796143, -725.0003179241965),
    ("Binomial", (10**8, 0.5), "log_cdf", 49810204, -725.0045071683883),
    ("Binomial", (10**8, 0.5), "log_sf", 50189795, -725.0045071683883),
    ("Binomial", (10**11, 0.5), "log_cdf", 49993998150, -725.000088891597),
    ("Binomial", (10**11, 0.5), "log_sf", 50006001849, -725.000088891597),
    ("Binomial", (10**8, 0.3), "log_cdf", 29826145, -725.0050944844638),
    ("Binomial", (10**8, 0.3), "log_sf", 30174046, -725.005204513301),
    ("NegativeBinomial", (1, 1e-4), "log_sf", 7249637, -725.0000506067273),
    ("NegativeBinomial", (2, 1e-5), "log_sf", 73159293, -725.000007775698),
    ("NegativeBinomial", (2, 1e-4), "log_sf", 7315599, -725.0000351899168),
    ("Binomial", (10**11, 0.123), "log_cdf", 12296057719, -725.0001099282288),
    ("Binomial", (10**11, 0.123), "log_sf", 12303942642, -725.0001494833459),
    ("Binomial", (10**12, 0.999), "log_cdf", 998998799990, -725.0006371567754),
    ("Binomial", (10**12, 0.999), "log_sf", 999001199530, -725.0006408716639),
    ("Binomial", (10**12, 0.3), "log_cdf", 299982605084, -725.0000075176554),
    ("Binomial", (10**12, 0.3), "log_sf", 300017395107, -725.000008760215),
    ("NegativeBinomial", (10**9, 0.123), "log_cdf", 7120945728, -725.000154281757),
    ("NegativeBinomial", (10**9, 0.123), "log_sf", 7139224196, -725.0000069812135),
    ("NegativeBinomial", (10**8, 0.3), "log_cdf", 232276065, -725.0008892230544),
    ("NegativeBinomial", (10**8, 0.3), "log_sf", 234393320, -725.0002675275717),
)


class LargeParameterTests(unittest.TestCase):
    """Large parameters, extreme shapes and the rule that nothing gets worse.

    Where a parameter is huge the new route is accurate to the digits the
    tests pin; where it is not (continued fraction with the argument near one
    and a huge shape) the value may be less accurate than 13 digits, yet
    always at least as good as the old one, which was ``-inf`` or worse. The
    remaining shortfalls are listed in ADR-0352.

    The new route is used only where it is at least as accurate as the old
    one: it never raises where the old value was finite, and where it takes
    over the result is continuous with the old value at the switch.

    References:
        [EQ-DIST-BASE-006], [EQ-DIST-BASE-007], [EQ-NUM-LOGTAIL-001],
        [EQ-NUM-LOGTAIL-002].

    """

    def test_large_count_laws_against_stored_references(self) -> None:
        """Means up to 1e10 and ``n`` up to 1e11 keep 13 or more digits.

        References:
            [EQ-DIST-BASE-007]. No new equation.

        """
        for family, params, method, k, reference in LARGE_COUNT_REFERENCES:
            law = getattr(d, family)(*params)
            got = getattr(law, method)(k)
            self.assertAlmostEqual(
                got / reference, 1.0, delta=1e-13, msg=f"{family}{params} {method}({k})"
            )

    def test_count_laws_join_the_old_route_at_the_switch(self) -> None:
        """At the first point below the switch the old log is within 20 ulp.

        The old value is ``log`` of the probability, which is subnormal there
        (the allowance adds the rounding of the subnormal itself, relative
        ``1e-323/p``). The discrete laws used to differ by up to 4e7 ulp at a
        mean of 1e9 because ``log_pmf`` carries an absolute error.

        References:
            [EQ-DIST-BASE-006]. No new equation.

        """
        cases = (
            (d.Poisson(1e6), "cdf", 0, 10**6),
            (d.Poisson(1e6), "sf", 10**6, 10**7),
            (d.Poisson(1e9), "cdf", 0, 10**9),
            (d.Poisson(1e9), "sf", 10**9, 2 * 10**9),
            (d.Poisson(1e10), "cdf", 0, 10**10),
            (d.Poisson(1e10), "sf", 10**10, 2 * 10**10),
            (d.Binomial(10**8, 0.5), "cdf", 0, 5 * 10**7),
            (d.Binomial(10**8, 0.5), "sf", 5 * 10**7, 10**8),
            (d.Binomial(10**11, 0.5), "cdf", 0, 5 * 10**10),
            (d.Binomial(10**11, 0.5), "sf", 5 * 10**10, 10**11),
            (d.Binomial(10**11, 0.123), "cdf", 0, 13 * 10**9),
            (d.Binomial(10**11, 0.123), "sf", 12 * 10**9, 10**11),
            (d.Binomial(10**12, 0.999), "cdf", 0, 999 * 10**9),
            (d.NegativeBinomial(10**9, 0.123), "cdf", 0, 72 * 10**8),
            (d.NegativeBinomial(10**9, 0.123), "sf", 7 * 10**9, 10**11),
            (d.NegativeBinomial(10**6, 0.5), "cdf", 0, 10**6),
            (d.NegativeBinomial(10**6, 0.5), "sf", 10**6, 10**7),
        )
        for law, side, lo, hi in cases:
            function = getattr(law, side)
            below, above = lo, hi
            while above - below > 1:
                middle = (below + above) // 2
                if (function(middle) < SWITCH) == (side == "cdf"):
                    below = middle
                else:
                    above = middle
            point = below if side == "cdf" else above
            if function(point) >= SWITCH:
                point = above if side == "cdf" else below
            probability = function(point)
            self.assertLess(probability, SWITCH)
            self.assertGreater(probability, 1e-316)
            old = math.log(probability)
            new = getattr(law, f"log_{side}")(point)
            allowance = 20 * math.ulp(old) + 1.0e-323 / probability
            self.assertLessEqual(abs(new - old), allowance, (law, side))

    def test_student_t_with_many_degrees_of_freedom(self) -> None:
        """Accurate up to ``nu = 1e8``; above it only away from ``w = 1``.

        The reference values are quadrature values of the density tail
        (40 digits). Beyond ``nu = 1e8`` and for ``t^2 < 1e-4 nu`` the
        continued fraction of the incomplete beta function cancels more than
        it should, so the old result (``-inf`` where ``sf`` underflows) is
        kept and no exception is raised.

        References:
            [EQ-NUM-LOGTAIL-002]. No new equation.

        """
        references = (
            (1e6, 40.0, -803.96832475034200),
            (1e6, 70.0, -2449.1822303734050),
            (1e7, 40.0, -804.54436887087630),
            (1e7, 70.0, -2454.5673388474676),
            (1e8, 40.0, -804.60203408457120),
            # Above 1e8 the route is used where t^2 >= 1e-4 nu (w away from one).
            (1e8, 100.0, -5005.2741753646197),
            (1e10, 1e3, -499982.82831135639),
            (1e12, 1e8, -4605220183502.9924),
        )
        for nu, t, reference in references:
            got = d.StudentT(nu).log_sf(t)
            self.assertAlmostEqual(got / reference, 1.0, delta=1e-13, msg=f"{nu} {t}")
            self.assertEqual(d.StudentT(nu).log_cdf(-t), got)
        for nu in (1e10, 1e12):
            self.assertEqual(d.StudentT(nu).log_sf(40.0), -math.inf)
            self.assertEqual(d.StudentT(nu).log_cdf(-40.0), -math.inf)
        for nu in (1e6, 1e7):
            law = d.StudentT(nu)
            point = 35.7
            while law.sf(point) >= SWITCH:
                point += 0.001
            old = math.log(law.sf(point))
            # The old value carries the rounding of the subnormal at the
            # switch (up to 2.5e-324/p) and the new one up to 200 units.
            allowance = 200 * math.ulp(old) + 1e-323 / law.sf(point)
            self.assertLessEqual(abs(law.log_sf(point) - old), allowance)

    def test_fisher_f_with_many_degrees_of_freedom(self) -> None:
        """The ``F`` hook passes the exact offset: 14 or more digits.

        References:
            [EQ-NUM-LOGTAIL-002]. No new equation.

        """
        cases = (
            (1e6, 1e6, "log_sf", 1.078884016543735, -724.99999999999964701),
            (1e6, 1e6, "log_cdf", 0.926883691542262, -724.99999999999981357),
            (1e8, 1e8, "log_sf", 1.0076207054022086, -724.99999999998069961),
            (1e8, 1e8, "log_cdf", 0.9924369305222178, -725.00000000001660597),
            (1e8, 1e8, "log_sf", 1.0172541858772426, -3663.4512300209308),
            (1e8, 1e8, "log_cdf", 0.9829401676413091, -3706.3507127660507),
        )
        for nu1, nu2, method, x, reference in cases:
            got = getattr(d.FisherF(nu1, nu2), method)(x)
            self.assertAlmostEqual(got / reference, 1.0, delta=1e-14, msg=repr(x))

    def test_generalized_pareto_with_a_huge_shape(self) -> None:
        """``F = log1p(xi z)/xi`` is not ``z`` when ``xi z`` is not small.

        With a shape of 1e308 the probability is below the switch only for
        ``xi z`` of at most 1e-4 (``F = z`` to 5e-5, the logarithm exact to
        double precision); the references are 50-digit values.

        References:
            [EQ-DIST-BASE-006]. No new equation.

        """
        law = d.GeneralizedPareto(0.0, 1.0, 1e308)
        for x, reference in (
            (1e-315, -725.3143043446427045),
            (1e-318, -732.22206082366171076),
            (1e-320, -736.82724089097440615),
        ):
            self.assertLess(law.cdf(x), SWITCH)
            self.assertAlmostEqual(law.log_cdf(x) / reference, 1.0, delta=1e-14)
        small = d.GeneralizedPareto(0.0, 1.0, 0.3)
        self.assertAlmostEqual(small.log_cdf(1e-315), math.log(1e-315), delta=1e-12)

    def test_gamma_with_a_tiny_shape(self) -> None:
        """A shape of ``1e-300`` has the upper tail ``a E_1(x)``.

        For ``a -> 0`` the regularized upper incomplete gamma function is
        ``Q(a, x) = a E_1(x) (1 + O(a log x))`` with the exponential integral
        ``E_1(x) = -gamma - log x - sum_k (-x)^k / (k k!)``. The value was
        ``-inf`` while the complement was formed from a continued fraction
        that does not converge here; that defect is repaired in ADR-0482.

        References:
            [EQ-NUM-LOGTAIL-001], [REF-NIST-DLMF-GAMMA, Section 8.4]. No new
            equation.

        """
        law = d.Gamma(1e-300, 1.0)
        euler = 0.5772156649015329
        for x in (1e-300, 1e-5, 0.5, 3.0):
            with self.subTest(x=x):
                series = math.fsum(
                    (-x) ** k / (k * math.factorial(k)) for k in range(1, 40)
                )
                expected = math.log(1e-300) + math.log(-euler - math.log(x) - series)
                self.assertAlmostEqual(law.log_sf(x), expected, delta=1e-10)

    def test_negative_binomial_with_one_success(self) -> None:
        """``r = 1`` is the geometric law shifted: ``log F(k) = log1p(-q^(k+1))``.

        References:
            [EQ-DIST-BASE-007]. No new equation.

        """
        for p in (1e-315, 1e-320):
            for k in (0, 3, 5):
                law = d.NegativeBinomial(1, p)
                self.assertLess(law.cdf(k), SWITCH)
                self.assertAlmostEqual(
                    law.log_cdf(k) / math.log((k + 1) * p), 1.0, delta=1e-14
                )
                self.assertEqual(law.log_cdf(k), d.Geometric(p).log_cdf(k))

    def test_no_law_raises_where_the_old_route_was_finite(self) -> None:
        """Every grid point of the bitwise tables, and points just below them.

        The deep route runs on points where the probability is below the
        switch; none may raise, and none may be positive or ``nan``.

        References:
            [EQ-DIST-BASE-006]. No new equation.

        """
        checked = 0
        for table, discrete in ((CONTINUOUS, False), (DISCRETE, True)):
            for name, build in table.items():
                law = build()
                for x in quantile_points(law, discrete):
                    for method, primary in (("log_cdf", "cdf"), ("log_sf", "sf")):
                        if float(getattr(law, primary)(x)) >= SWITCH:
                            continue
                        value = float(getattr(law, method)(x))
                        self.assertFalse(math.isnan(value), (name, method, x))
                        self.assertLessEqual(value, 0.0, (name, method, x))
                        checked += 1
        self.assertGreater(checked, 5)


class NormalBandTests(unittest.TestCase):
    """At or above ``1e-314`` the old value is returned unchanged.

    The review of the version with a switch at ``1e-280`` found probabilities
    between ``2.2e-308`` and ``1e-280`` where the log-space route had more
    error than ``log`` of the (accurate) probability: the incomplete beta
    function with a huge first shape and its argument near one (binomial,
    negative binomial) and Student's ``t`` law with ``nu`` from 1e7 to 1e8.
    Those reproducers are pinned here as bit-for-bit equal to ``log`` of the
    probability.

    References:
        [EQ-DIST-BASE-006]. No new equation.

    """

    @staticmethod
    def count_point(law: Any, side: str, target: float, high: int) -> int:
        """Return the first count ``k`` whose ``cdf`` (``sf``) is below ``target``.

        References:
            No mathematical equation is evaluated.

        """
        function = law.sf if side == "sf" else law.cdf
        low = 0
        while high - low > 1:
            middle = (low + high) // 2
            if (function(middle) < target) == (side == "cdf"):
                high = middle
            else:
                low = middle
        return low if side == "cdf" else high

    def test_count_laws_near_one_keep_the_old_bits(self) -> None:
        """Binomial with a large ``n`` and ``p`` or ``1 - p`` near 1e-6.

        References:
            [EQ-DIST-BASE-006]. No new equation.

        """
        cases = (
            (d.Binomial(51044269361, 1.4458e-06), "cdf", 1e-300, 73000),
            (d.Binomial(2016491738, 0.99999653), "sf", 1e-290, 2016491738),
            (d.Binomial(26887847459, 1.2301e-06), "cdf", 1e-285, 33000),
            (d.NegativeBinomial(2 * 10**9, 0.999997), "cdf", 1e-295, 10**4),
        )
        for law, side, target, high in cases:
            low = 0 if side == "cdf" else 2016491738 - 20000
            function = law.sf if side == "sf" else law.cdf
            k = low
            hi = high
            while hi - k > 1:
                middle = (k + hi) // 2
                if (function(middle) >= target) == (side == "sf"):
                    k = middle
                else:
                    hi = middle
            point = k if side == "sf" else hi
            probability = float(function(point))
            self.assertTrue(
                SWITCH <= probability < 1e-250, f"{law} {side} {probability}"
            )
            got = getattr(law, f"log_{side}")(point)
            self.assertTrue(same_bits(got, math.log(probability)), f"{law} {side}")

    def test_student_t_with_many_degrees_of_freedom_keeps_the_old_bits(self) -> None:
        """``nu`` from 1e7 to 1e8 at probabilities from 1e-290 to 1e-307.

        References:
            [EQ-DIST-BASE-006]. No new equation.

        """
        for nu in (1e7, 3e7, 5e7, 7e7, 1e8):
            law = d.StudentT(nu)
            for target in (1e-290, 1e-300, 1e-307):
                low, high = 1.0, 200.0
                for _ in range(200):
                    middle = 0.5 * (low + high)
                    if law.sf(middle) > target:
                        low = middle
                    else:
                        high = middle
                probability = law.sf(high)
                self.assertGreaterEqual(probability, SWITCH)
                self.assertTrue(
                    same_bits(law.log_sf(high), math.log(probability)), (nu, target)
                )

    def test_student_t_in_the_subnormal_band(self) -> None:
        """``nu = 1e8``: old down to ``1e-314``, then the log-space route.

        The references are quadrature values of the density tail (40 digits).
        At ``t = 37.6`` (``sf = 1.1e-309``) the old value has 0.5 units of
        error, the log-space route would have 100; at ``t = 38``
        (``2.9e-316``) the old value is wrong in the ninth digit and the new
        one right to 15.

        References:
            [EQ-NUM-LOGTAIL-002]. No new equation.

        """
        law = d.StudentT(1e8)
        for t in (37.55, 37.6, 37.8):
            self.assertGreaterEqual(law.sf(t), SWITCH)
            self.assertTrue(same_bits(law.log_sf(t), math.log(law.sf(t))), t)
        for t, reference in (
            (38.0, -726.55199601154021339),
            (38.3, -738.00468229083485505),
        ):
            self.assertLess(law.sf(t), SWITCH)
            self.assertAlmostEqual(law.log_sf(t) / reference, 1.0, delta=1e-13, msg=t)


class ClosedFormAndRelationTests(unittest.TestCase):
    """Closed forms and family relations at points beyond the stored data.

    References:
        [EQ-DIST-BASE-006], [EQ-NUM-LOGTAIL-001], [EQ-NUM-LOGTAIL-002].

    """

    def test_values_named_in_the_defect_report(self) -> None:
        """The three examples of the report, with their exact values.

        References:
            [EQ-DIST-BASE-006]. No new equation.

        """
        self.assertEqual(d.Exponential(1.0).log_sf(1000.0), -1000.0)
        self.assertEqual(d.Exponential(1.0).log_sf(744.0), -744.0)
        self.assertEqual(d.Poisson(1000.0).log_cdf(0), d.Poisson(1000.0).log_pmf(0))
        self.assertEqual(d.Poisson(1000.0).log_cdf(0), -1000.0)

    def test_cumulative_hazard_laws(self) -> None:
        """Exponential, Weibull, Rayleigh, Pareto and GPD at extreme points.

        ``log(1 - exp(-h)) = log h`` below the switch; ``log S = -h``.

        References:
            [EQ-DIST-BASE-006]. No new equation.

        """
        self.assertAlmostEqual(
            d.Exponential(1e-200).log_cdf(1e-250) / (-450.0 * math.log(10.0)),
            1.0,
            places=13,
        )
        self.assertAlmostEqual(
            d.Weibull(2.0, 3.0).log_cdf(3e-200) / (2.0 * math.log(1e-200)),
            1.0,
            places=13,
        )
        point = 3.0 * math.sqrt(2302.585092994046)
        self.assertAlmostEqual(
            d.Weibull(2.0, 3.0).log_sf(point) / -2302.585092994046, 1.0, places=13
        )
        self.assertAlmostEqual(
            d.Rayleigh(1.0).log_cdf(1e-200) / (math.log(0.5) - 400.0 * math.log(10.0)),
            1.0,
            places=13,
        )
        self.assertAlmostEqual(
            d.Rayleigh(1e200).log_cdf(1e-300)
            / (math.log(0.5) - 1000.0 * math.log(10.0)),
            1.0,
            places=13,
        )
        self.assertAlmostEqual(
            d.GeneralizedPareto(0.0, 1e100, 0.0).log_cdf(1e-300)
            / (-400.0 * math.log(10.0)),
            1.0,
            places=13,
        )
        self.assertAlmostEqual(
            d.Pareto(1.0, 1e-300).log_cdf(2.0) / math.log(1e-300 * math.log(2.0)),
            1.0,
            places=13,
        )
        self.assertEqual(d.Pareto(1.0, 1e-300).log_cdf(1.0), -math.inf)

    def test_gumbel_and_logistic_closed_forms(self) -> None:
        """``log F = -exp(-z)`` (Gumbel) and the softplus forms (logistic).

        References:
            [EQ-DIST-BASE-006]. No new equation.

        """
        self.assertAlmostEqual(
            d.Gumbel(0.0, 1.0).log_cdf(-7.0) / (-math.exp(7.0)), 1.0, places=14
        )
        self.assertEqual(d.Gumbel(0.0, 1.0).log_sf(800.0), -800.0)
        self.assertEqual(d.Gumbel(0.0, 1.0, "min").log_cdf(-800.0), -800.0)
        # The minimum law is the reflection of the maximum law.
        minimum = d.Gumbel(1.5, 2.0, "min")
        maximum = d.Gumbel(-1.5, 2.0, "max")
        for x in (-1500.0, -2000.0):
            self.assertLess(minimum.cdf(x), SWITCH)
            self.assertAlmostEqual(
                minimum.log_cdf(x) / maximum.log_sf(-x), 1.0, places=13
            )
        for x in (20.0, 40.0):
            self.assertLess(minimum.sf(x), SWITCH)
            self.assertAlmostEqual(
                minimum.log_sf(x) / maximum.log_cdf(-x), 1.0, places=13
            )
        self.assertEqual(d.Logistic(0.0, 1.0).log_cdf(-800.0), -800.0)
        self.assertEqual(d.Logistic(0.0, 1.0).log_sf(800.0), -800.0)
        self.assertAlmostEqual(
            d.Logistic(0.0, 1.0).log_sf(900.0), -900.0 - math.log1p(math.exp(-900.0))
        )

    def test_cauchy_and_student_t_with_one_degree_of_freedom(self) -> None:
        """Two independent routes to the same tail: ``StudentT(1)`` is Cauchy.

        The asymptotic ``-log(pi) - log z`` of the Cauchy law and the
        log-space incomplete beta of the t law must agree at ``z = 1e300``.

        References:
            [EQ-NUM-LOGTAIL-002]. No new equation.

        """
        for z in (1e290, 1e300):
            expected = -math.log(math.pi) - math.log(z)
            self.assertAlmostEqual(
                d.Cauchy(0.0, 1.0).log_sf(z) / expected, 1.0, places=13
            )
            self.assertAlmostEqual(
                d.Cauchy(0.0, 1.0).log_cdf(-z) / expected, 1.0, places=13
            )
            self.assertAlmostEqual(d.StudentT(1.0).log_sf(z) / expected, 1.0, places=13)
            self.assertAlmostEqual(
                d.StudentT(1.0).log_cdf(-z) / expected, 1.0, places=13
            )
        self.assertGreater(d.StudentT(1.0).log_sf(1e300), -700.0)

    def test_family_relations(self) -> None:
        """Log-normal is normal in ``log x``; chi-square is gamma; F is beta.

        References:
            [EQ-NUM-LOGTAIL-001], [EQ-NUM-LOGTAIL-002]. No new equation.

        """
        for x in (3.5e-91, 1e-120, 1e-140):
            self.assertEqual(
                d.LogNormal(-5.0, 3.0).log_cdf(x),
                d.Normal(-5.0, 3.0).log_cdf(math.log(x)),
            )
        for x in (1500.0, 3000.0, 4600.0):
            self.assertEqual(d.ChiSquare(7.0).log_sf(x), d.Gamma(3.5, 0.5).log_sf(x))
        for x in (1e-150, 1e-200):
            self.assertEqual(d.ChiSquare(7.0).log_cdf(x), d.Gamma(3.5, 0.5).log_cdf(x))
        # F(nu1, nu2) with y = nu1 x/(nu1 x + nu2): the beta law of y.
        for nu1, nu2, x in (
            (200.0, 5.0, 1e-10),
            (5.0, 5.0, 1e-120),
            (200.0, 5.0, 1e-5),
        ):
            y = nu1 * x / (nu1 * x + nu2)
            self.assertAlmostEqual(
                d.FisherF(nu1, nu2).log_cdf(x)
                / d.Beta(0.5 * nu1, 0.5 * nu2).log_cdf(y),
                1.0,
                places=12,
            )
        # Beta(2, 2) has F(x) = 3 x^2 - 2 x^3, so log F = log 3 + 2 log x.
        for x in (1e-100, 1e-200):
            self.assertAlmostEqual(
                d.Beta(2.0, 2.0).log_cdf(x) / (math.log(3.0) + 2.0 * math.log(x)),
                1.0,
                places=14,
            )
        # Gamma shape one is exponential.
        for x in (800.0, 1500.0):
            self.assertAlmostEqual(d.Gamma(1.0, 1.0).log_sf(x), -x, places=9)
        # Student t with huge |z|: w underflows, log w does not.
        self.assertTrue(math.isfinite(d.StudentT(5.0).log_cdf(-1e250)))
        self.assertLess(
            abs(d.StudentT(5.0).log_cdf(-1e250) + 5.0 * math.log(1e250)), 5.0
        )

    def test_points_outside_the_support_and_infinite_points(self) -> None:
        """Below the support the lower tail is ``-inf``; ``+-inf`` give limits.

        References:
            [EQ-DIST-BASE-006]. No new equation.

        """
        lower_edge = (
            (d.Exponential(1.0), 0.0),
            (d.Weibull(2.0, 3.0), 0.0),
            (d.Rayleigh(1.0), 0.0),
            (d.Pareto(1.0, 1e-300), 0.5),
            (d.GeneralizedPareto(0.0, 1e100, 0.0), -1.0),
            (d.LogNormal(-5.0, 3.0), 0.0),
            (d.Gamma(2.5, 0.5), 0.0),
            (d.ChiSquare(5.0), -3.0),
            (d.Beta(2.0, 5.0), 0.0),
            (d.FisherF(200.0, 5.0), 0.0),
        )
        for law, x in lower_edge:
            self.assertEqual(law.log_cdf(x), -math.inf, repr(law))
        self.assertEqual(d.Beta(2.0, 5.0).log_sf(1.0), -math.inf)
        self.assertEqual(d.Beta(2.0, 5.0).log_sf(7.0), -math.inf)
        for _, build in CONTINUOUS.items():
            law = build()
            self.assertEqual(law.log_cdf(-math.inf), -math.inf)
            self.assertEqual(law.log_sf(math.inf), -math.inf)
            self.assertEqual(law.log_cdf(math.inf), 0.0)
            self.assertEqual(law.log_sf(-math.inf), 0.0)


class SignedZeroTests(unittest.TestCase):
    """``isf(1)`` is ``+0.0`` for the exponential and Rayleigh laws.

    ``-log(1.0)`` is ``-0.0`` and so was the quantile; ``-0.0 == 0.0`` made
    the defect invisible except through ``copysign`` or ``1/x``. Every other
    law with a closed-form inverse survival function returns ``+0.0``.

    References:
        [EQ-DIST-ISF-001]. No new equation.

    """

    def test_exponential_and_rayleigh_isf_of_one(self) -> None:
        """The two quantiles are ``+0.0``.

        References:
            [EQ-DIST-ISF-001]. No new equation.

        """
        for law in (
            d.Exponential(1.0),
            d.Exponential(1e-3),
            d.Rayleigh(1.0),
            d.Rayleigh(7.0),
        ):
            value = law.isf(1.0)
            self.assertEqual(value, 0.0)
            self.assertEqual(math.copysign(1.0, value), 1.0, repr(law))

    def test_other_values_are_unchanged(self) -> None:
        """The inverses away from ``q = 1`` are those of the closed forms.

        References:
            [EQ-DIST-ISF-001]. No new equation.

        """
        for q in (0.5, 1e-300, 0.999):
            self.assertEqual(d.Exponential(2.0).isf(q), -math.log(q) / 2.0)
            self.assertEqual(
                d.Rayleigh(3.0).isf(q), 3.0 * math.sqrt(-2.0 * math.log(q))
            )
        self.assertEqual(d.Exponential(2.0).isf(0.0), math.inf)
        self.assertEqual(d.Rayleigh(3.0).isf(0.0), math.inf)


if __name__ == "__main__":
    unittest.main()
