"""Sparse distillation must not depend on a positive scale of the targets.

The data are the exact polynomial ``2 x - 3 x y`` on a 7 by 7 grid over
``[-1, 1]^2``, multiplied by a scale ``s``. The library is every monomial of
degree at most 2, so the thresholded least-squares fit must retain exactly
``x0`` and ``x0*x1`` with coefficients ``2 s`` and ``-3 s`` (read off the
formula; the data contain no noise), a misfit that is zero up to rounding, and
a value ``s (2 x - 3 x y)`` when evaluated, for every ``s`` from ``1e-300`` to
``1e300`` once the threshold ``0.05 s`` is scaled alike. The threshold is in
the units of the target per unit of the monomial, so a change of the input
scale changes the coefficients and is not tested for equivariance; only the
refusal of a monomial that cannot be represented is checked.

References:
    [REF-BRUNTON-PROCTOR-KUTZ-2016], [REF-GOLUB-VANLOAN-2013, Section 5.3].

"""

from __future__ import annotations

import unittest

from uncertis.uq.surrogates.physics_informed import distill_sparse_regression

GRID = tuple(-1.0 + 2.0 * i / 6.0 for i in range(7))
POINTS = tuple((a, b) for a in GRID for b in GRID)
TARGET_SCALES = (1e-300, 1e-200, 1e-100, 1e-10, 1.0, 1e10, 1e100, 1e200, 1e300)


def exact_targets(scale: float) -> list[float]:
    """Return ``scale * (2 x - 3 x y)`` on the grid."""
    return [scale * (2.0 * a - 3.0 * a * b) for a, b in POINTS]


class TargetScaleEquivariance(unittest.TestCase):
    """The fit scales with the targets over the whole float range."""

    def test_active_set_and_coefficients_scale(self) -> None:
        """Active set is fixed and the coefficients are ``2 s`` and ``-3 s``."""
        for scale in TARGET_SCALES:
            with self.subTest(scale=scale):
                fit = distill_sparse_regression(
                    POINTS, exact_targets(scale), degree=2, threshold=0.05 * scale
                )
                self.assertEqual(fit.terms().keys(), {"x0", "x0*x1"})
                self.assertAlmostEqual(fit.terms()["x0"] / scale, 2.0, places=12)
                self.assertAlmostEqual(fit.terms()["x0*x1"] / scale, -3.0, places=12)
                self.assertTrue(fit.converged)

    def test_misfit_and_evaluate_scale(self) -> None:
        """The misfit vanishes against ``s`` and evaluate returns ``0.625 s``."""
        for scale in TARGET_SCALES:
            with self.subTest(scale=scale):
                fit = distill_sparse_regression(
                    POINTS, exact_targets(scale), degree=2, threshold=0.05 * scale
                )
                self.assertLessEqual(fit.rms_residual, 1e-12 * scale)
                self.assertAlmostEqual(
                    fit.evaluate((0.5, 0.25)) / scale, 0.625, places=12
                )

    def test_threshold_above_every_coefficient_prunes_everything(self) -> None:
        """A threshold far above the coefficients still names the pruning."""
        for scale, threshold in (
            (1e-300, 1e300),
            (1.0, 1e300),
            (1.0, 1e3),
            (1e300, 1e306),
        ):
            with self.subTest(scale=scale, threshold=threshold):
                with self.assertRaisesRegex(ValueError, "pruned"):
                    distill_sparse_regression(
                        POINTS,
                        exact_targets(scale),
                        degree=2,
                        threshold=threshold,
                    )

    def test_unit_scale_values_are_unchanged(self) -> None:
        """The unit-scale fit is the one the closed form gives, to rounding."""
        fit = distill_sparse_regression(POINTS, exact_targets(1.0), degree=2)
        self.assertEqual(fit.active, (1, 4))
        self.assertAlmostEqual(fit.coefficients[1], 2.0, places=13)
        self.assertAlmostEqual(fit.coefficients[4], -3.0, places=13)


class InputScaleRefusals(unittest.TestCase):
    """Inputs whose monomials cannot be represented are refused by name."""

    def test_overflowing_monomial_names_degree_and_overflow(self) -> None:
        """Inputs near ``1e160`` make the squares overflow: a ValueError."""
        scaled = [(a * 1e160, b * 1e160) for a, b in POINTS]
        with self.assertRaisesRegex(ValueError, "degree 2.*overflow"):
            distill_sparse_regression(
                scaled, exact_targets(1.0), degree=2, threshold=0.05
            )

    def test_larger_inputs_overflow_too(self) -> None:
        """Inputs near ``1e200`` overflow already at degree 2."""
        with self.assertRaisesRegex(ValueError, "overflow"):
            distill_sparse_regression(
                [(a * 1e200, b * 1e200) for a, b in POINTS],
                exact_targets(1.0),
                degree=2,
                threshold=0.05,
            )

    def test_overflowing_power_with_a_small_second_input(self) -> None:
        """Only ``x0**2`` overflows when ``x1`` stays of order one."""
        scaled = [(a * 1e160, b) for a, b in POINTS]
        with self.assertRaisesRegex(ValueError, "degree 2.*overflow"):
            distill_sparse_regression(
                scaled, exact_targets(1.0), degree=2, threshold=0.05
            )

    def test_evaluate_term_overflow_is_a_value_error(self) -> None:
        """A coefficient times a finite monomial that overflows is refused."""
        fit = distill_sparse_regression(
            POINTS, exact_targets(1e300), degree=2, threshold=0.05 * 1e300
        )
        with self.assertRaisesRegex(ValueError, "overflow"):
            fit.evaluate((1e10, 0.0))

    def test_unrepresentable_coefficient_is_refused(self) -> None:
        """Tiny inputs need a coefficient beyond the float range: a ValueError."""
        scaled = [(a * 1e-160, b * 1e-160) for a, b in POINTS]
        with self.assertRaisesRegex(ValueError, "not representable"):
            distill_sparse_regression(
                scaled, exact_targets(1.0), degree=2, threshold=0.05
            )

    def test_threshold_in_target_units_prunes_small_coefficients(self) -> None:
        """At inputs ``1e100`` the ``x*y`` coefficient is ``3e-200``: pruned."""
        scaled = [(a * 1e100, b * 1e100) for a, b in POINTS]
        with self.assertRaisesRegex(ValueError, "pruned"):
            distill_sparse_regression(
                scaled, exact_targets(1.0), degree=2, threshold=0.05
            )

    def test_evaluate_far_from_the_data_is_a_value_error(self) -> None:
        """A point whose monomial overflows is refused, not an OverflowError."""
        fit = distill_sparse_regression(POINTS, exact_targets(1.0), degree=2)
        with self.assertRaisesRegex(ValueError, "overflow"):
            fit.evaluate((1e300, 1e300))


if __name__ == "__main__":
    unittest.main()
