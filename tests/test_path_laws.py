"""Tests of the energy of a Gaussian process and of first passage times."""

from __future__ import annotations

import math
import unittest
from collections.abc import Callable
from typing import Any

from uncertis.numerics import admath
from uncertis.numerics.quadrature.gauss import power_gauss_rule
from uncertis.stats.processes import (
    BrownianMotion,
    OrnsteinUhlenbeck,
    SquaredPathLaw,
    first_passage,
)

# Series of Anderson and Darling for the law of Cramer and von Mises, with 40 digits.
BRIDGE = (
    (0.03, 0.0238315494417079875, 0.976168450558292012),
    (0.1, 0.415126561593205088, 0.584873438406794912),
    (0.17, 0.666004718168893441, 0.333995281831106559),
    (0.46136, 0.949999616867348724, 0.050000383132651276),
    (1.5, 0.999827303780211981, 0.00017269621978801884),
    (3.0, 0.999999924322565407, 7.56774345931601985e-8),
)
# Series for the integral of the square of a Brownian motion, with 40 digits.
MOTION = (
    (0.02, 0.000575517062305753304, 0.999424482937694247),
    (0.5, 0.677827817529464334, 0.322172182470535666),
    (2.0, 0.969685013367891049, 0.0303149866321089505),
    (8.0, 0.999989925309076199, 0.0000100746909238012518),
)


class SquaredPathLawTests(unittest.TestCase):
    """The law of ``integral X(t)^2 dt``."""

    def test_one_and_two_weights(self) -> None:
        """One weight is the square of a normal, two equal ones an exponential law."""
        one, two = SquaredPathLaw([1.0]), SquaredPathLaw([0.5, 0.5])
        for x in (1e-6, 0.1, 0.9, 1.0, 1.1, 8.0, 60.0, 400.0):
            above = math.erfc(math.sqrt(0.5 * x))
            below = math.erf(math.sqrt(0.5 * x))
            self.assertAlmostEqual(one.sf(x) / above, 1.0, delta=1e-12)
            self.assertAlmostEqual(one.cdf(x) / below, 1.0, delta=1e-12)
            self.assertAlmostEqual(two.sf(x) / math.exp(-x), 1.0, delta=2e-12)
            self.assertAlmostEqual(two.cdf(x) / -math.expm1(-x), 1.0, delta=1e-12)
        self.assertEqual((one.cdf(0.0), one.sf(-1.0)), (0.0, 1.0))

    def test_law_of_cramer_and_von_mises(self) -> None:
        """The energy of a Brownian bridge."""
        law = SquaredPathLaw.from_covariance(
            lambda s, t: min(s, t) - s * t, (0.0, 1.0), nodes=45
        )
        self.assertAlmostEqual(law.mean, 1.0 / 6.0, delta=1e-14)
        self.assertAlmostEqual(law.variance, 1.0 / 45.0, delta=1e-14)
        for x, below, above in BRIDGE:
            estimate = law.error(x)
            self.assertLess(abs(law.cdf(x) - below), 1e-8)
            self.assertLess(estimate, 1e-7)
            self.assertLess(abs(law.sf(x) - above), 1e-8)
        # The upper tail keeps its relative accuracy.
        self.assertAlmostEqual(law.sf(3.0) / BRIDGE[-1][2], 1.0, delta=1e-9)

    def test_energy_of_a_brownian_motion(self) -> None:
        """Another covariance with a kink."""
        law = SquaredPathLaw.from_covariance(min, (0.0, 1.0), nodes=45)
        for x, below, above in MOTION:
            self.assertAlmostEqual(law.cdf(x), below, delta=1e-8)
            self.assertAlmostEqual(law.sf(x), above, delta=1e-8)

    def test_statistic_of_anderson_and_darling(self) -> None:
        """Known weights ``1/(k (k + 1))`` with both sums in closed form."""
        law = SquaredPathLaw(
            [1.0 / (k * (k + 1)) for k in range(1, 50)],
            trace=1.0,
            square_trace=math.pi**2 / 3.0 - 3.0,
        )
        # Percentage points as printed in tables.
        for level, point in ((0.1, 1.933), (0.05, 2.492), (0.01, 3.878)):
            self.assertAlmostEqual(law.quantile(1.0 - level), point, delta=6e-4)
        self.assertLess(law.error(2.492), 1e-8)

    def test_rest_of_the_weights_matters(self) -> None:
        """Without the traces the law lies too far to the left."""
        weights = [1.0 / (k * math.pi) ** 2 for k in range(1, 9)]
        cut = SquaredPathLaw(weights)
        full = SquaredPathLaw(weights, trace=1.0 / 6.0, square_trace=1.0 / 90.0)
        x, below, _ = BRIDGE[1]
        self.assertGreater(abs(cut.cdf(x) - below), 0.02)
        self.assertLess(abs(full.cdf(x) - below), 1e-5)
        self.assertGreater(full.error(x), abs(full.cdf(x) - below))

    def test_smooth_covariance(self) -> None:
        """For smooth paths both ways to integrate agree."""

        def covariance(s: float, t: float) -> float:
            """Return ``exp(-(s - t)^2)``."""
            return math.exp(-((s - t) ** 2))

        smooth = SquaredPathLaw.from_covariance(
            covariance, (0.0, 2.0), nodes=24, smooth=True
        )
        split = SquaredPathLaw.from_covariance(covariance, (0.0, 2.0), nodes=24)
        self.assertAlmostEqual(smooth.mean, 2.0, delta=1e-13)
        for x in (0.2, 2.0, 9.0):
            self.assertAlmostEqual(smooth.cdf(x), split.cdf(x), delta=1e-9)

    def test_refusals(self) -> None:
        """Weights and covariances must be positive."""
        with self.assertRaises(ValueError):
            SquaredPathLaw([])
        with self.assertRaises(ValueError):
            SquaredPathLaw([1.0, 0.0])
        with self.assertRaises(ValueError):
            SquaredPathLaw([1.0], trace=0.5)
        with self.assertRaises(ValueError):
            SquaredPathLaw.from_covariance(
                lambda s, t: min(s, t) - 2.0 * s * t, (0.0, 1.0), nodes=12
            )
        with self.assertRaises(ValueError):
            SquaredPathLaw([1.0]).quantile(1.0)


def curved(distance: float, near: float, far: float) -> Callable[[Any], Any]:
    """Return the limit of Daniels for which the density is a sum of three images."""

    def limit(t: Any) -> Any:
        """Return the limit; its slope at zero is taken from the right."""
        if float(getattr(t, "value", t)) <= 0.0:
            return 0.5 * distance + 0.0 * t
        root = admath.sqrt(0.25 * near * near + far * admath.exp(-(distance**2) / t))
        return 0.5 * distance - t / distance * admath.log(0.5 * near + root)

    return limit


def curved_density(distance: float, near: float, far: float, t: float) -> float:
    """Return the density of the first passage of a Brownian motion for this limit."""
    place = float(curved(distance, near, far)(t))
    total = 0.0
    for weight, shift in ((1.0, 0.0), (-near, distance), (-far, 2.0 * distance)):
        z = place - shift
        total += weight * z * math.exp(-0.5 * z * z / t)
    return total / (2.0 * t * math.sqrt(2.0 * math.pi * t))


class FirstPassageTests(unittest.TestCase):
    """When a process first reaches a limit."""

    def test_limit_that_moves_at_a_constant_rate(self) -> None:
        """Brownian motion with drift and a line: the inverse Gaussian law."""
        drift, spread, slope = 0.3, 0.8, 0.2
        found = first_passage(
            BrownianMotion(drift, spread), lambda t: 1.0 + slope * t, 0.0, 6.0
        )

        def density(t: float) -> float:
            """Return the known density."""
            z = 1.0 + (slope - drift) * t
            size = spread * math.sqrt(2.0 * math.pi * t**3)
            return math.exp(-0.5 * z * z / (spread**2 * t)) / size

        for t in (0.004, 0.05, 0.4, 1.7, 5.9):
            self.assertAlmostEqual(found.density(t) / density(t), 1.0, delta=1e-12)
        self.assertLess(found.error, 1e-12)
        rate = drift - slope

        def normal(z: float) -> float:
            """Return the distribution function of the standard normal law."""
            return 0.5 * math.erfc(-z / math.sqrt(2.0))

        root = spread * math.sqrt(6.0)
        exact = normal((rate * 6.0 - 1.0) / root) + math.exp(
            2.0 * rate / spread**2
        ) * normal((-rate * 6.0 - 1.0) / root)
        self.assertAlmostEqual(found.probability, exact, delta=1e-12)
        middle = found.quantile(0.5 * exact)
        self.assertAlmostEqual(found.cdf(middle), 0.5 * exact, delta=1e-12)

    def test_curved_limit_from_both_sides(self) -> None:
        """A curved limit with a known density, and the same below the start."""
        limit = curved(1.0, 0.5, 0.5)
        motion = BrownianMotion(0.0, 1.0)
        above = first_passage(motion, limit, 0.0, 4.0, nodes=80)
        below = first_passage(motion, lambda t: -limit(t), 0.0, 4.0, nodes=80)
        for t in (0.03, 0.2, 1.0, 3.9):
            exact = curved_density(1.0, 0.5, 0.5, t)
            self.assertAlmostEqual(above.density(t), exact, delta=1e-10)
            self.assertAlmostEqual(below.density(t), exact, delta=1e-10)
        self.assertLess(above.error, 1e-7)

    def test_process_that_returns_to_a_level(self) -> None:
        """A change of time turns the process into a Brownian motion.

        ``X(t) = exp(-k t) W((exp(2 k t) - 1)/(2 k))`` reaches ``S(t)`` when ``W``
        reaches ``exp(k t) S(t)``.
        """
        k = 0.7
        limit = curved(1.0, 0.5, 0.5)

        def moved(t: Any) -> Any:
            """Return the limit for the process, around its level of 2."""
            clock = (admath.exp(2.0 * k * t) - 1.0) / (2.0 * k)
            return 2.0 + admath.exp(-k * t) * limit(clock)

        found = first_passage(OrnsteinUhlenbeck(k, 2.0, 1.0), moved, 2.0, 2.0, nodes=80)
        for t in (0.03, 0.3, 1.9):
            clock = math.expm1(2.0 * k * t) / (2.0 * k)
            exact = curved_density(1.0, 0.5, 0.5, clock) * math.exp(2.0 * k * t)
            self.assertAlmostEqual(found.density(t), exact, delta=1e-10)

    def test_mean_time_of_a_returning_process(self) -> None:
        """The mean time agrees with an integral of the scale function."""
        found = first_passage(
            OrnsteinUhlenbeck(1.0, 0.0, math.sqrt(2.0)), 1.0, -0.5, 40.0, nodes=140
        )
        self.assertGreater(found.probability, 1.0 - 1e-6)
        nodes, weights = power_gauss_rule(120)
        mean = math.fsum(
            w * 40.0 * 2.0 * z * 40.0 * z * z * found.density(40.0 * z * z)
            for z, w in zip(nodes, weights, strict=True)
        )
        root = math.sqrt(math.pi / 2.0)
        exact = math.fsum(
            1.5
            * w
            * math.exp(0.5 * (1.5 * y - 0.5) ** 2)
            * root
            * math.erfc(-(1.5 * y - 0.5) / math.sqrt(2.0))
            for y, w in zip(nodes, weights, strict=True)
        )
        self.assertAlmostEqual(mean, exact, delta=1e-4)

    def test_coarse_solution_reports_its_error(self) -> None:
        """With few nodes the error is large and the estimate covers it."""
        found = first_passage(
            BrownianMotion(0.0, 1.0), curved(1.0, 0.5, 0.5), 0.0, 4.0, nodes=18
        )
        miss = max(
            abs(found.density(t) - curved_density(1.0, 0.5, 0.5, t))
            for t in (0.05, 0.1, 0.2, 0.4, 1.0)
        )
        self.assertGreater(miss, 1e-6)
        self.assertGreater(found.error, miss)

    def test_refusals(self) -> None:
        """A start on the limit and unknown probabilities are refused."""
        motion = BrownianMotion(0.0, 1.0)
        with self.assertRaises(ValueError):
            first_passage(motion, 1.0, 1.0, 2.0)
        with self.assertRaises(ValueError):
            first_passage(motion, 1.0, 0.0, 0.0)
        found = first_passage(motion, 1.0, 0.0, 1.0)
        self.assertEqual((found.density(0.0), found.cdf(-1.0)), (0.0, 0.0))
        with self.assertRaises(ValueError):
            found.quantile(0.9)
        with self.assertRaises(ValueError):
            found.density(1.5)


if __name__ == "__main__":
    unittest.main()
