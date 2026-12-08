"""The warped Gaussian process must not depend on a positive scale of the outputs.

The data are ``s exp(0.8 sin 3x)`` at eight points of ``[0, 1]``. The Box-Cox
transform of ``s y`` is an affine map of that of ``y`` at a fixed exponent
(``(s^l y^l - 1) / l = s^l (y^l - 1) / l + (s^l - 1) / l``), and the Gaussian
process standardizes its outputs, so for every scale from ``1e-300`` to
``1e300`` the predictions in the units of the outputs must be ``s`` times the
unit-scale ones and the selected exponent must be that of the unit-scale fit.
The reported log likelihood is the density of the given outputs, which changes
by the Jacobian of the scale, ``-n log s``; the closed form is checked at the
exponent ``1`` (Box-Cox is then ``y - 1``, no Jacobian term), where it equals
the log marginal likelihood of the plain process on the outputs.

References:
    [REF-SNELSON-RASMUSSEN-GHAHRAMANI-2004], [REF-BOX-COX-1964].

"""

from __future__ import annotations

import math
import unittest

from uncertis.uq.surrogates.gaussian_process import fit_gaussian_process
from uncertis.uq.surrogates.gp_bayes import WarpedGPRegression, fit_warped_gp

XS = [(i / 7.0,) for i in range(8)]
BASE = [math.exp(0.8 * math.sin(3.0 * x[0])) for x in XS]
PROBE = (0.4,)
SCALES = (1e-300, 1e-150, 1e-10, 1e10, 1e150, 1e300)
SEARCH_RESOLUTION = 0.01


def fit(scale: float, **options: object) -> WarpedGPRegression:
    """Fit the positive data multiplied by ``scale``."""
    return fit_warped_gp(XS, [scale * v for v in BASE], seed=3, **options)  # type: ignore[arg-type]


class WarpedScaleEquivariance(unittest.TestCase):
    """Predictions and the exponent do not depend on the unit of the outputs."""

    @classmethod
    def setUpClass(cls) -> None:
        """Fit the unit-scale reference once."""
        cls.base = fit(1.0)

    def test_median_and_quantile_scale(self) -> None:
        """The median and the 95 % quantile are ``s`` times the unit ones."""
        want_median = self.base.median(PROBE)
        want_upper = self.base.quantile(PROBE, 0.95)
        for scale in SCALES:
            with self.subTest(scale=scale):
                model = fit(scale)
                self.assertAlmostEqual(
                    model.median(PROBE) / scale / want_median, 1.0, delta=1e-6
                )
                self.assertAlmostEqual(
                    model.quantile(PROBE, 0.95) / scale / want_upper, 1.0, delta=1e-5
                )

    def test_selected_exponent_does_not_depend_on_the_scale(self) -> None:
        """The searched exponent agrees with the unit fit to the search step."""
        for scale in SCALES:
            with self.subTest(scale=scale):
                self.assertAlmostEqual(
                    fit(scale).warp_lambda,
                    self.base.warp_lambda,
                    delta=SEARCH_RESOLUTION,
                )

    def test_power_of_two_scale_is_exact(self) -> None:
        """A power-of-two scale changes no bit of the fitted data."""
        for exponent in (-900, 900):
            with self.subTest(exponent=exponent):
                model = fit(math.ldexp(1.0, exponent))
                self.assertEqual(model.warp_lambda, self.base.warp_lambda)
                self.assertEqual(
                    model.median(PROBE), math.ldexp(self.base.median(PROBE), exponent)
                )

    def test_log_likelihood_changes_by_the_jacobian_of_the_scale(self) -> None:
        """At ``warp_lambda = 1`` the density is the plain GP's, minus ``n log s``."""
        plain = fit_gaussian_process(
            XS,
            BASE,
            estimate_noise=True,
            restarts=2,
            seed=3,
            nugget=1e-8,
        )
        for scale in (1e-300, 1e-100, 1.0, 1e100, 1e300):
            with self.subTest(scale=scale):
                want = plain.log_marginal_likelihood - len(XS) * math.log(scale)
                got = fit(scale, warp_lambda=1.0).log_likelihood
                self.assertAlmostEqual(got, want, delta=1e-6 * abs(want) + 1e-6)

    def test_searched_log_likelihood_shifts_by_the_jacobian(self) -> None:
        """The searched fit's density also drops by ``n log s``."""
        for scale in (1e-100, 1e100):
            with self.subTest(scale=scale):
                want = self.base.log_likelihood - len(XS) * math.log(scale)
                got = fit(scale).log_likelihood
                self.assertAlmostEqual(got, want, delta=1e-3 * abs(want))

    def test_fixed_exponent_predictions_scale(self) -> None:
        """A fixed exponent gives exactly equivariant medians at extreme scale."""
        unit = fit(1.0, warp_lambda=0.5).median(PROBE)
        for scale in (1e-300, 1e300):
            with self.subTest(scale=scale):
                got = fit(scale, warp_lambda=0.5).median(PROBE)
                self.assertAlmostEqual(got / scale / unit, 1.0, delta=1e-6)

    def test_non_positive_values_are_still_refused(self) -> None:
        """The scaling does not hide a non-positive output."""
        with self.assertRaises(ValueError):
            fit_warped_gp(XS, [*BASE[:-1], 0.0])

    def test_quantile_beyond_the_float_range_is_a_value_error(self) -> None:
        """A quantile that cannot be represented in the outputs' units is refused."""
        model = fit(1.0, warp_lambda=2.0)
        shifted = WarpedGPRegression(
            2.0, model.gp, model.values, 0.0, False, scale_exponent=2000
        )
        with self.assertRaisesRegex(ValueError, "not representable"):
            shifted.median(PROBE)


if __name__ == "__main__":
    unittest.main()
