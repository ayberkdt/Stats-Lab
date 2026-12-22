"""Behaviour that a random sample of source defects showed to be untested.

160 one-token defects were drawn at random from the covered lines of the
package. Seventeen survived every test that runs the line. The ones that change
a result or accept an invalid input are pinned here.

References:
    [REF-UNCERTIS-VALIDATION].

"""

from __future__ import annotations

import math
import unittest

from uncertis.engineering.aerospace.turbopump import VapourPressureModel
from uncertis.inverse.ensemble.localization import localized_ensemble_kalman_update
from uncertis.numerics.linalg import DiagonalCovariance
from uncertis.stats.distributions import Beta
from uncertis.stats.multivariate import Wishart
from uncertis.uq.propagation import expectation_by_quadrature


class BoundaryValues(unittest.TestCase):
    """Values just beside a limit, where a shifted limit would show."""

    def test_beta_density_at_a_bound_for_shapes_beside_one(self) -> None:
        """The density at 0 is infinite below shape one and zero above it."""
        for shape, log_density in ((0.99, math.inf), (1.01, -math.inf)):
            with self.subTest(shape=shape):
                self.assertEqual(Beta(shape, 2.0).log_pdf(0.0), log_density)
                self.assertEqual(Beta(2.0, shape).log_pdf(1.0), log_density)

    def test_a_small_density_is_not_negative(self) -> None:
        """The mean of ``x`` with density 1/4 on (0, 4) is 2."""
        result = expectation_by_quadrature(
            lambda x: x, lambda x: 0.25, 0.0, 4.0, intervals=4
        )
        self.assertAlmostEqual(result.value, 2.0, places=14)

    def test_vapour_pressure_offset_just_above_the_pole(self) -> None:
        """``T + C`` of 1/2 is positive; zero is refused."""
        model = VapourPressureModel(20.0, 100.0, -99.5, 100.0, 200.0)
        self.assertEqual(model.c, -99.5)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            VapourPressureModel(20.0, 100.0, -100.0, 100.0, 200.0)


class Inputs(unittest.TestCase):
    """One of two required inputs, and the shape of a result."""

    def test_localization_needs_both_distance_matrices(self) -> None:
        """Each of the two alone is refused with the documented message."""
        noise = DiagonalCovariance((1.0,))
        for given in (
            {"parameter_observation_distances": [[0.0]]},
            {"observation_distances": [[0.0]]},
        ):
            with (
                self.subTest(given=list(given)),
                self.assertRaisesRegex(ValueError, "distances are required"),
            ):
                localized_ensemble_kalman_update(
                    [(0.0,), (1.0,)],
                    [(0.0,), (1.0,)],
                    (0.5,),
                    noise,
                    half_width=1.0,
                    seed=1,
                    **given,
                )

    def test_wishart_draw_is_square_and_symmetric(self) -> None:
        """A draw in three dimensions has three rows of three entries."""
        scale = ((2.0, 0.5, 0.0), (0.5, 1.0, 0.2), (0.0, 0.2, 1.5))
        draw = Wishart(scale, 5.0).sample(1, seed=3)[0]
        self.assertEqual([len(row) for row in draw], [3, 3, 3])
        for i in range(3):
            for j in range(3):
                self.assertEqual(draw[i][j], draw[j][i])


if __name__ == "__main__":
    unittest.main()
