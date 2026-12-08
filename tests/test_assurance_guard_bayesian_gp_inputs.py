"""The Bayesian GP must name the input spread when the prior start leaves the box.

The default prior centres the log length scale of an input at
``log(0.25 * spread)`` and the slice sampler is confined to ``|log theta| <=
12`` and starts at the prior mean. A start outside the box has zero posterior
mass, so the fit cannot run; it must be refused before the sampler starts, with
a message that names the spread and the supported range. By the closed form
``0.25 * spread in [exp(-12), exp(12)]`` the supported spreads are
``[4 exp(-12), 4 exp(12)]``, about ``2.5e-5`` to ``6.5e5``.

References:
    [REF-RASMUSSEN-WILLIAMS-2006, Section 5.2].

"""

from __future__ import annotations

import math
import unittest
from unittest import mock

from uncertis.uq.surrogates import gp_bayes
from uncertis.uq.surrogates.gp_bayes import (
    BayesianGPRegression,
    GPHyperPrior,
    default_hyper_prior,
    fit_bayesian_gp,
)

XS = [i / 7.0 for i in range(8)]
VALUES = [math.sin(3.0 * x) + 0.5 * x for x in XS]


def fit(x_scale: float, value_scale: float = 1.0, **options: object):  # type: ignore[no-untyped-def]
    """Fit a short chain with inputs and outputs multiplied by the given scales."""
    return fit_bayesian_gp(
        [(x_scale * x,) for x in XS],
        [value_scale * v for v in VALUES],
        draws=8,
        warmup=4,
        seed=3,
        **options,  # type: ignore[arg-type]
    )


class InputSpreadRefusal(unittest.TestCase):
    """Inputs far from unit scale are refused for their spread."""

    def test_extreme_spreads_are_refused_before_sampling(self) -> None:
        """Spreads outside the box name the spread and never reach the sampler."""
        for x_scale in (1e-200, 1e-6, 1e6, 1e200):
            with self.subTest(x_scale=x_scale):
                with mock.patch.object(gp_bayes, "slice_sampler") as sampler:
                    with self.assertRaisesRegex(ValueError, "spread.*box"):
                        fit(x_scale)
                sampler.assert_not_called()

    def test_boundary_matches_the_closed_form(self) -> None:
        """The refusal starts where ``0.25 * spread`` leaves ``exp(+-12)``."""
        low, high = 4.0 * math.exp(-12.0), 4.0 * math.exp(12.0)
        for spread, refused in (
            (low * 0.9, True),
            (low * 1.1, False),
            (high * 0.9, False),
            (high * 1.1, True),
        ):
            with self.subTest(spread=spread):
                points = [(0.0,), (spread / 2.0,), (spread,)]
                values = [0.0, 1.0, 0.5]
                with mock.patch.object(gp_bayes, "slice_sampler") as sampler:
                    sampler.side_effect = RuntimeError("sampler reached")
                    expected = ValueError if refused else RuntimeError
                    with self.assertRaises(expected):
                        fit_bayesian_gp(points, values, draws=4, warmup=2, seed=1)

    def test_neighbouring_scales_still_fit(self) -> None:
        """Spreads from ``1e-3`` to ``1e3`` fit and predict finite moments."""
        for x_scale in (1e-3, 1.0, 1e3):
            with self.subTest(x_scale=x_scale):
                model = fit(x_scale)
                self.assertIsInstance(model, BayesianGPRegression)
                prediction = model.predict((x_scale * 0.4,))
                self.assertTrue(math.isfinite(prediction.mean))
                self.assertGreater(prediction.variance, 0.0)

    def test_given_prior_out_of_the_box_names_the_prior(self) -> None:
        """A given prior whose mean is outside the box is refused by name."""
        prior = GPHyperPrior(0.0, 1.0, (30.0,), (1.0,), -7.0, 1.0)
        with self.assertRaisesRegex(ValueError, "prior mean.*box"):
            fit(1.0, prior=prior)

    def test_given_prior_inside_the_box_is_not_refused(self) -> None:
        """A prior inside the box lets extreme inputs reach the sampler."""
        prior = GPHyperPrior(0.0, 1.0, (0.0,), (1.0,), -7.0, 1.0)
        with mock.patch.object(gp_bayes, "slice_sampler") as sampler:
            sampler.side_effect = RuntimeError("sampler reached")
            with self.assertRaises(RuntimeError):
                fit(1e-200, prior=prior)

    def test_overflowing_spread_is_named(self) -> None:
        """A spread beyond the float range is named, not a generic prior error."""
        with self.assertRaisesRegex(ValueError, "float range"):
            default_hyper_prior([(-1.5e308,), (1.5e308,)])

    def test_output_spreads_keep_their_own_refusal(self) -> None:
        """Outputs at ``1e200`` and ``1e-200`` are still refused for their spread."""
        with self.assertRaisesRegex(ValueError, "too large"):
            fit(1.0, 1e200)
        with self.assertRaisesRegex(ValueError, "too small"):
            fit(1.0, 1e-200)


if __name__ == "__main__":
    unittest.main()
