"""Global risks of an ellipsoid rule with a much wider acceptance region.

When the acceptance ellipsoid is several times the tolerance ellipsoid one risk
is of ordinary size and the other can be a number like ``1e-21``. The reference
values of the discs (isotropic prior of unit variance and error of standard
deviation ``u``, tolerance radius ``R``, acceptance radius ``5 R``) use no
series of the library: the producer's risk is the integral over the true radius
``r`` of ``r exp(-r^2/2)`` times the Marcum function ``P(|y| > 5 R | r)``, written
as the Poisson mixture ``sum_j e^-a a^j / j! Q(j + 1, b)`` of regularized upper
incomplete gamma functions with ``a = r^2 / (2 u^2)`` and ``b = (5 R)^2 / (2 u^2)``,
evaluated with mpmath at two working precisions that agree to the digits quoted;
the consumer's risk is ``exp(-R^2/2) - exp(-(5 R)^2 / (2 (1 + u^2))) + producer``
from the closed forms of ``P(conform)`` and ``P(accept)`` of a disc. For the
three-component case there is no independent reference of the small risk: the
consumer's risk is checked against the exact probabilities.
"""

from __future__ import annotations

import math
import unittest

from uncertis.engineering.risk.regions.ellipsoid import (
    Ellipsoid,
    ellipsoid_probability,
)
from uncertis.engineering.risk.regions.ellipsoid_global import (
    ellipsoid_global_risks,
    scale_ellipsoid,
)

# (tolerance radius, error standard deviation): (consumer, producer) of the
# disc with acceptance radius five times the tolerance radius
DISC_REFERENCES = {
    (2.0, 1.5): ("0.1353350871500284167884", "1.214491796638112078116e-8"),
    (1.0, 0.5): ("0.6064852597828709918972", "5.314494036318622372326e-17"),
    (1.5, 0.5): ("0.3246524671891599375356", "8.377625139419294025895e-35"),
    (1.0, 0.3): ("0.6065201990620945963115", "2.2688987368e-42"),
}

MU3 = [0.1, -0.2, 0.3]
SQ3 = [[1.0, 0.4, 0.2], [0.4, 1.5, -0.3], [0.2, -0.3, 0.8]]
SE3 = [[0.36, 0.05, 0.0], [0.05, 0.49, 0.06], [0.0, 0.06, 0.25]]
TOL3 = Ellipsoid(
    (0.0, 0.0, 0.0), ((1.0, 0.3, 0.1), (0.3, 0.8, -0.2), (0.1, -0.2, 1.2)), 4.0
)
ACC3 = Ellipsoid(
    (0.05, -0.1, 0.1), ((1.2, 0.1, 0.0), (0.1, 0.9, 0.2), (0.0, 0.2, 1.1)), 3.2
)


def _ball(radius: float) -> Ellipsoid:
    """Return the disc of the given radius centred at the origin."""
    return Ellipsoid((0.0, 0.0), ((1.0 / radius**2, 0.0), (0.0, 1.0 / radius**2)))


def _disc(tolerance_radius: float, sigma: float, **kwargs):
    """Return the global risks of a disc with acceptance radius five times larger."""
    return ellipsoid_global_risks(
        _ball(tolerance_radius),
        _ball(5.0 * tolerance_radius),
        (0.0, 0.0),
        ((1.0, 0.0), (0.0, 1.0)),
        ((sigma * sigma, 0.0), (0.0, sigma * sigma)),
        **kwargs,
    )


class WideAcceptanceDiscTests(unittest.TestCase):
    """Discs with acceptance radius five times the tolerance radius."""

    def test_risks_match_the_rice_integrals(self) -> None:
        """Both risks agree with the references to 1e-8 of themselves."""
        for (radius, sigma), (consumer, producer) in DISC_REFERENCES.items():
            with self.subTest(radius=radius, sigma=sigma):
                got = _disc(radius, sigma)
                self.assertTrue(got.converged)
                self.assertGreater(got.producer_risk, 0.0)
                for value, text in (
                    (got.consumer_risk, consumer),
                    (got.producer_risk, producer),
                ):
                    reference = float(text)
                    self.assertLess(abs(value - reference) / reference, 1e-8)


class NoNegativeRiskTests(unittest.TestCase):
    """A risk is never returned below zero, whatever branch computes it."""

    def test_coarse_plain_rule_never_returns_a_negative_risk(self) -> None:
        """A radial order below 16 keeps the plain rule; its negative value is zero."""
        acceptance = scale_ellipsoid(ACC3, 5.0)
        for radial_order in (6, 12):
            with self.subTest(radial_order=radial_order):
                got = ellipsoid_global_risks(
                    TOL3,
                    acceptance,
                    MU3,
                    SQ3,
                    SE3,
                    radial_order=radial_order,
                    angular_order=4,
                )
                self.assertGreaterEqual(got.consumer_risk, 0.0)
                self.assertGreaterEqual(got.producer_risk, 0.0)
                self.assertGreaterEqual(got.accept_and_conform, 0.0)
        got = ellipsoid_global_risks(
            TOL3, acceptance, MU3, SQ3, SE3, radial_order=6, angular_order=4
        )
        self.assertEqual(got.producer_risk, 0.0)
        self.assertFalse(got.converged)

    def test_exhausted_budget_returns_nonnegative_values_unconverged(self) -> None:
        """A budget too small for the direct integral gives supported values."""
        for radius, sigma in ((1.5, 0.5), (1.0, 0.3)):
            with self.subTest(radius=radius, sigma=sigma):
                got = _disc(radius, sigma, max_evaluations=300)
                self.assertFalse(got.converged)
                self.assertGreaterEqual(got.consumer_risk, 0.0)
                self.assertGreaterEqual(got.producer_risk, 0.0)
                gap = got.probability_accept - got.probability_conform
                self.assertAlmostEqual(
                    got.consumer_risk - got.producer_risk, gap, delta=4e-16
                )
                reference = float(DISC_REFERENCES[(radius, sigma)][1])
                self.assertLessEqual(got.producer_risk, 2.0 * reference)


class ThreeComponentWideAcceptanceTests(unittest.TestCase):
    """A three-component case with the acceptance ellipsoid five times the tolerance."""

    def test_default_arguments(self) -> None:
        """The producer's risk is a tiny positive number and the call converges."""
        got = ellipsoid_global_risks(TOL3, scale_ellipsoid(ACC3, 5.0), MU3, SQ3, SE3)
        self.assertTrue(got.converged)
        self.assertGreater(got.producer_risk, 0.0)
        self.assertLess(got.producer_risk, 1e-15)
        self.assertLessEqual(got.nodes, 20_000)
        p_conf = ellipsoid_probability(
            TOL3, tuple(MU3), tuple(map(tuple, SQ3)), tolerance=1e-14
        ).probability
        p_acc = ellipsoid_probability(
            scale_ellipsoid(ACC3, 5.0),
            tuple(MU3),
            tuple(
                tuple(a + b for a, b in zip(r, s, strict=True))
                for r, s in zip(SQ3, SE3, strict=True)
            ),
            tolerance=1e-14,
        ).probability
        self.assertTrue(math.isclose(got.probability_conform, p_conf, rel_tol=1e-12))
        self.assertAlmostEqual(
            got.consumer_risk, p_acc - p_conf + got.producer_risk, delta=1e-12
        )
        self.assertAlmostEqual(got.consumer_risk, 1.0 - p_conf, delta=1e-5)


if __name__ == "__main__":
    unittest.main()
