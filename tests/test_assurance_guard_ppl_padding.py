"""A failing configuration must not remove the configurations that pad its sites.

Under dynamic site structure the density is the log-sum-exp of one total per
traced configuration, each padded with the prior of the sites it does not
declare, read from the first configuration that declares them
([EQ-PPL-DYNAMIC-001]). When a LATER statement of that declaring
configuration fails numerically (here an observation whose scale is not
positive), the prior of the site is already known and the padded
configurations keep their totals; only the failing configuration has weight
zero. Only a failure in the declaration of the site itself leaves nothing to
pad with.

The expected values are written out in the tests from the normal log-density
formula and the category weights; no value is taken from the code under test.

References:
    [EQ-PPL-DYNAMIC-001], [REF-CARLIN-CHIB-1995]. Each case spells out the
    sum of the configuration totals.

"""

from __future__ import annotations

import math
import unittest

from uncertis.stats.distributions import Categorical, Normal, RealSupport
from uncertis.stats.inference import ppl


class ScaleChecked:
    """Normal law that raises on a non-positive scale."""

    support = RealSupport(None, None)

    def __init__(self, mu: float, scale: float) -> None:
        """Store the mean and the scale."""
        self.mu = mu
        self.scale = scale

    def log_pdf(self, x: float) -> float:
        """Return the normal log-density, raising if the scale is not positive."""
        if not self.scale > 0:
            raise ValueError("bad scale")
        return log_normal(x, self.mu, self.scale)


def log_normal(x: float, mu: float = 0.0, sd: float = 1.0) -> float:
    """Return the log-density of the normal law at ``x`` from its formula."""
    z = (x - mu) / sd
    return -0.5 * z * z - math.log(sd) - 0.5 * math.log(2.0 * math.pi)


def two_configuration_model(m: ppl.ModelHandle) -> None:
    """Declare ``s`` only when ``k == 2``; the observation fails for ``s <= 0``."""
    k = m.sample("k", Categorical({1: 0.5, 2: 0.5}), marginalize=True)
    mu0 = m.sample("mu0", Normal(0, 1))
    if k == 2:
        s = m.sample("s", Normal(0, 1))
        m.observe("y", ScaleChecked(mu0, s), 1.0)
    else:
        m.observe("y", Normal(mu0, 1.0), 1.0)


def three_configuration_model(m: ppl.ModelHandle) -> None:
    """Two of the three configurations pad ``s``, declared only when ``k == 2``."""
    k = m.sample("k", Categorical({1: 0.3, 2: 0.3, 3: 0.4}), marginalize=True)
    mu0 = m.sample("mu0", Normal(0, 1))
    if k == 2:
        s = m.sample("s", Normal(0, 1))
        m.observe("y", ScaleChecked(mu0, s), 1.0)
    elif k == 1:
        m.observe("y", Normal(mu0, 1.0), 1.0)
    else:
        m.observe("y", Normal(mu0, 2.0), 1.0)


def hand_two(mu0: float, s: float) -> float:
    """Return the log-density of the two-configuration model at ``(mu0, s)``."""
    padded = math.log(0.5) + log_normal(mu0) + log_normal(1.0, mu0, 1.0) + log_normal(s)
    if not s > 0:
        return padded
    declared = math.log(0.5) + log_normal(mu0) + log_normal(s) + log_normal(1.0, mu0, s)
    return math.log(math.exp(padded) + math.exp(declared))


def hand_three(mu0: float, s: float) -> float:
    """Return the log-density of the three-configuration model at ``(mu0, s)``."""
    base = log_normal(mu0) + log_normal(s)
    first = math.log(0.3) + base + log_normal(1.0, mu0, 1.0)
    third = math.log(0.4) + base + log_normal(1.0, mu0, 2.0)
    total = math.exp(first) + math.exp(third)
    if s > 0:
        total += math.exp(math.log(0.3) + base + log_normal(1.0, mu0, s))
    return math.log(total)


class PaddingSurvivesLaterFailureTest(unittest.TestCase):
    """The padded configurations keep their totals when the declaring one fails."""

    def test_two_configurations_match_hand_formula(self) -> None:
        """Valid and invalid scales alike give the hand-computed density."""
        program = ppl.trace(two_configuration_model)
        points = [
            (0.3, 1.2),
            (0.3, -1.2),
            (0.3, 0.0),
            (-0.8, -0.05),
            (1.7, -4.0),
            (-0.8, 0.05),
            (1.7, 4.0),
        ]
        for mu0, s in points:
            with self.subTest(mu0=mu0, s=s):
                self.assertAlmostEqual(
                    program.log_density((mu0, s)), hand_two(mu0, s), places=12
                )

    def test_three_configurations_two_pad(self) -> None:
        """Two configurations padding one site both survive the failure."""
        program = ppl.trace(three_configuration_model)
        points = [(0.3, 1.2), (0.3, -1.2), (-0.8, -0.05), (1.7, -4.0), (0.1, 2.5)]
        for mu0, s in points:
            with self.subTest(mu0=mu0, s=s):
                self.assertAlmostEqual(
                    program.log_density((mu0, s)), hand_three(mu0, s), places=12
                )

    def test_constrain_reports_the_site_not_nan(self) -> None:
        """The padded site keeps its constrained value at the failing point."""
        program = ppl.trace(two_configuration_model)
        for s in (1.2, -1.2, -0.05):
            with self.subTest(s=s):
                values = program.constrain((0.3, s))
                self.assertEqual(values["s"], s)

    def test_valid_neighbours_are_unchanged(self) -> None:
        """Where every configuration is valid the density is the usual sum."""
        program = ppl.trace(two_configuration_model)
        for s in (0.4, 1.0, 3.0):
            with self.subTest(s=s):
                self.assertAlmostEqual(
                    program.log_density((0.3, s)), hand_two(0.3, s), places=12
                )


class DeclarationFailureStillDropsTest(unittest.TestCase):
    """If the site's own declaration fails there is nothing to pad with."""

    def test_failing_prior_drops_padded_configuration(self) -> None:
        """A prior that cannot be evaluated gives weight zero to its paddings."""

        class Strict:
            """Law whose density is defined only for a positive value."""

            support = RealSupport(None, None)

            def log_pdf(self, x: float) -> float:
                """Return a log-density, raising for a non-positive value."""
                if not x > 0:
                    raise ValueError("outside the domain")
                return log_normal(x)

        def model(m: ppl.ModelHandle) -> None:
            """Declare ``s`` with the strict prior only when ``k == 2``."""
            k = m.sample("k", Categorical({1: 0.5, 2: 0.5}), marginalize=True)
            mu0 = m.sample("mu0", Normal(0, 1))
            if k == 2:
                s = m.sample("s", Strict())
                m.observe("y", Normal(mu0 + s, 1.0), 1.0)
            else:
                m.observe("y", Normal(mu0, 1.0), 1.0)

        program = ppl.trace(model)
        self.assertEqual(program.log_density((0.3, -1.2)), -math.inf)
        self.assertTrue(math.isfinite(program.log_density((0.3, 1.2))))


if __name__ == "__main__":
    unittest.main()
