"""Risk routines must refuse with their own reason, not leak an internal error.

Two groups of cases. The profile-likelihood interval of a GEV return level
needs the point estimate to lie inside its own interval; for a fit that did
not converge the profile deviance at the estimate already exceeds the critical
value, and the routine must say so with the documented exception type. The
best-retest ranking of a vector specification must give the gain of a retest
from closed forms (a perfectly precise retest gains the whole current loss, an
uninformative one gains nothing) for every noise scale, or refuse naming the
noise value.

References:
    [REF-COLES-2001, Sections 2.6 and 3.3]. The Gumbel-quantile sample used for
    the converged case has the closed form ``mu - sigma ln(-ln u)``.

"""

from __future__ import annotations

import math
import unittest

from uncertis.engineering.risk.conformity.nonnormal import (
    VectorRetestChoice,
    VectorSpec,
    vector_best_retest,
    vector_retest_gain,
)
from uncertis.engineering.risk.hazard.extremes import fit_gev


def gumbel_quantile_sample(count: int, mu: float, sigma: float) -> list[float]:
    """Return ``count`` plotting-position quantiles of a Gumbel law.

    References:
        [REF-COLES-2001, Section 3.3]. Closed-form Gumbel quantile function.

    """
    return [mu - sigma * math.log(-math.log((i + 0.5) / count)) for i in range(count)]


class ProfileReturnLevelOfUnconvergedFit(unittest.TestCase):
    """A fit without a likelihood maximum has no profile interval."""

    def test_unconverged_fit_is_refused_with_arithmetic_error(self) -> None:
        """Four maxima whose fit stalls give ArithmeticError, not a bracket error."""
        fit = fit_gev([8.93, 21.38, 12.16, 10.04])
        self.assertFalse(fit.fit.converged)
        with self.assertRaises(ArithmeticError) as caught:
            fit.profile_return_level(50)
        self.assertIn("converged", str(caught.exception))

    def test_refusal_is_not_a_bracket_value_error(self) -> None:
        """The refusal is not the bare ``root bracket must change sign``."""
        fit = fit_gev([8.93, 21.38, 12.16, 10.04])
        try:
            fit.profile_return_level(50)
        except ValueError as error:
            self.fail(f"leaked ValueError: {error}")
        except ArithmeticError:
            pass

    def test_converged_fits_still_give_an_interval(self) -> None:
        """At several scales and offsets the interval brackets the estimate."""
        base = gumbel_quantile_sample(30, 10.0, 2.0)
        for scale in (1e-3, 1.0, 1e3):
            for offset in (0.0, 1e6):
                sample = [offset + scale * value for value in base]
                with self.subTest(scale=scale, offset=offset):
                    fit = fit_gev(sample)
                    self.assertTrue(fit.fit.converged)
                    level = fit.profile_return_level(50)
                    self.assertLess(level.lower, level.level)
                    self.assertLess(level.level, level.upper)


def normal_cdf(z: float) -> float:
    """Return the standard normal distribution function.

    References:
        [REF-JCGM-106-2012]. ``(1 + erf(z / sqrt 2)) / 2``.

    """
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def retest_closed_forms() -> tuple[float, float]:
    """Return ``(loss_now, loss_after_perfect_retest_of_component_1)``.

    The specification has limits ``[0, 2]`` on both components, unit losses and
    no retest cost; the means are ``(1, 1.9)`` and the standard deviations 1.
    With ``q0`` and ``q1`` the conformance probabilities of the components,
    deciding now costs ``min(1 - q0 q1, q0 q1)``. A perfect second reading of
    component 1 tells whether it conforms; when it does the vector is accepted
    iff ``q0 >= 1/2`` (it is), at the expected loss ``1 - q0``, and when it does
    not the vector is rejected at no loss.

    References:
        [EQ-MEAS-CONF-023]. Hand derivation above.

    """
    q0 = normal_cdf(1.0) - normal_cdf(-1.0)
    q1 = normal_cdf(0.1) - normal_cdf(-1.9)
    now = min(1.0 - q0 * q1, q0 * q1)
    after = q1 * (1.0 - q0)
    return now, after


class VectorBestRetestNoiseScale(unittest.TestCase):
    """The retest choice is a result or a named refusal at every noise scale."""

    def setUp(self) -> None:
        """Build the specification and the closed-form losses."""
        self.spec = VectorSpec((0.0, 0.0), (2.0, 2.0), 1.0, 1.0, 0.0)
        self.now, self.after = retest_closed_forms()

    def choose(self, noise: float) -> VectorRetestChoice:
        """Return the best retest with the same noise on both components."""
        return vector_best_retest(
            [1.0, 1.9], [1.0, 1.0], [noise, noise], self.spec, max_components=1
        )

    def test_nearly_exact_retest_gains_the_closed_form(self) -> None:
        """Noise far below the posterior spread gives the perfect-retest gain."""
        for exponent in (-300, -250, -200, -170, -100, -50, -20, -10):
            noise = 10.0**exponent
            with self.subTest(noise=noise):
                choice = self.choose(noise)
                self.assertEqual(choice.components, (1,))
                self.assertAlmostEqual(choice.loss_now, self.now, places=12)
                self.assertAlmostEqual(choice.gain, self.now - self.after, places=7)

    def test_uninformative_retest_gains_nothing(self) -> None:
        """Noise far above the posterior spread leaves the decision as it is."""
        for exponent in (4, 8, 50, 150, 200, 250, 300):
            noise = 10.0**exponent
            with self.subTest(noise=noise):
                choice = self.choose(noise)
                self.assertEqual(choice.components, ())
                self.assertEqual(choice.gain, 0.0)
                self.assertAlmostEqual(choice.loss_now, self.now, places=12)

    def test_moderate_noise_lies_between(self) -> None:
        """A retest of the posterior's own noise gains less than a perfect one."""
        choice = self.choose(1.0)
        self.assertGreater(choice.gain, 0.0)
        self.assertLess(choice.gain, self.now - self.after)

    def test_gain_function_agrees_at_extreme_noise(self) -> None:
        """``vector_retest_gain`` gives the same limits at both extremes."""
        spec = self.spec
        for noise, expected in ((1e-200, self.now - self.after), (1e200, 0.0)):
            with self.subTest(noise=noise):
                gain = vector_retest_gain(
                    [1.0, 1.9], [1.0, 1.0], [noise, noise], spec, [1]
                )
                self.assertAlmostEqual(gain, expected, places=7)


if __name__ == "__main__":
    unittest.main()
