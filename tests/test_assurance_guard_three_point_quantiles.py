"""Three-point laws solved from quantiles must not depend on the scale or the origin.

A triangular or PERT law is a location-scale family: if ``(low, high)`` solve
the statements ``(q_low, mode, q_high)`` then ``(w low + s, w high + s)`` solve
``(w q_low + s, w mode + s, w q_high + s)``. The expected bounds come from the
closed form of the triangular quantile function. For a triangle on ``[a, b]``
with mode ``c`` and ``h = (c - a) / (b - a)``::

    Q(p) = a + sqrt(p (b - a) (c - a))        for p <= h
    Q(p) = b - sqrt((1 - p) (b - a) (b - c))  for p >  h

so a unit triangle ``[0, 1]`` with mode ``m`` has ``B(p) = sqrt(p m)`` below
``m`` and ``1 - sqrt((1 - p)(1 - m))`` above it. The tests build the statements
from this closed form at a known ``(low, mode, high)`` and require the solver
to return that ``(low, high)``. The PERT law has no closed quantile, so its
fit is checked through ``law.cdf`` at the stated quantiles, which must return
the stated probabilities, and through the scale relation.

Shifts up to ``1e8`` widths are compared to a tolerance that grows with the
shift (the statements are rounded to ``eps * |shift|`` widths before the solver
sees them); shifts of ``1e15`` widths cannot be compared and only have to be
solved or refused with the documented reason.

References:
    [REF-KOTZ-VANDORP-2004, Chapter 1], [REF-VOSE-2008].

"""

from __future__ import annotations

import math
import unittest

from uncertis.stats.inference.bayesian.elicitation import (
    fit_from_quantiles,
    pert_from_quantiles,
    pert_from_three_points,
    triangular_from_quantiles,
    triangular_from_three_points,
)

SCALES = (1e-300, 1e-200, 1e-100, 1.0, 1e100, 1e200, 1e300)
SHIFTS = (0.0, 1.0, -1.0, 1e3, -1e3, 1e8, -1e8)
PROBABILITY_PAIRS = ((0.05, 0.95), (0.1, 0.5), (0.25, 0.75), (0.01, 0.99), (0.6, 0.9))
MODE_FRACTIONS = (0.3, 0.5, 0.9)


def unit_quantile(p: float, m: float) -> float:
    """Return ``B(p)`` of the unit triangle on ``[0, 1]`` with mode ``m``.

    References:
        [REF-KOTZ-VANDORP-2004, Chapter 1]. The closed form in the module
        docstring.

    """
    if p <= m:
        return math.sqrt(p * m)
    return 1.0 - math.sqrt((1.0 - p) * (1.0 - m))


def statements(
    scale: float, shift: float, m: float, p_low: float, p_high: float
) -> tuple[float, float, float]:
    """Return ``(q_low, mode, q_high)`` of the triangle ``[shift, shift + 1] * scale``.

    References:
        [REF-KOTZ-VANDORP-2004, Chapter 1]. The closed form in the module
        docstring.

    """
    return (
        scale * (shift + unit_quantile(p_low, m)),
        scale * (shift + m),
        scale * (shift + unit_quantile(p_high, m)),
    )


def tolerance(shift: float) -> float:
    """Return the relative error (in widths) the rounding of the statements allows.

    References:
        Rounding model of the statements: ``eps * |shift|`` widths. No
        equation is evaluated.

    """
    return 1e-12 + 1e-14 * abs(shift)


class TriangularFromQuantilesTest(unittest.TestCase):
    """The triangular bounds solved from closed-form quantiles."""

    def test_bounds_follow_the_closed_form_over_scales_and_shifts(self) -> None:
        """``low`` and ``high`` equal ``scale * shift`` and ``scale * (shift + 1)``."""
        for scale in SCALES:
            for shift in SHIFTS:
                for p_low, p_high in PROBABILITY_PAIRS:
                    for m in MODE_FRACTIONS:
                        with self.subTest(
                            scale=scale, shift=shift, p=(p_low, p_high), m=m
                        ):
                            ql, mode, qh = statements(scale, shift, m, p_low, p_high)
                            fit = triangular_from_quantiles(
                                ql, mode, qh, p_low=p_low, p_high=p_high
                            )
                            self.assertLessEqual(
                                abs(fit.low / scale - shift), tolerance(shift)
                            )
                            self.assertLessEqual(
                                abs(fit.high / scale - (shift + 1.0)), tolerance(shift)
                            )
                            self.assertEqual(fit.mode, mode)

    def test_scaling_the_statements_scales_the_bounds(self) -> None:
        """Bounds of ``(w q_low, w mode, w q_high)`` are ``w`` times the unit bounds."""
        unit = triangular_from_quantiles(1.0, 2.0, 4.0)
        for scale in SCALES:
            with self.subTest(scale=scale):
                fit = triangular_from_quantiles(scale * 1.0, scale * 2.0, scale * 4.0)
                self.assertLessEqual(abs(fit.low / scale / unit.low - 1.0), 1e-12)
                self.assertLessEqual(abs(fit.high / scale / unit.high - 1.0), 1e-12)

    def test_shifting_the_statements_shifts_the_bounds(self) -> None:
        """Adding ``s`` to every statement adds ``s`` to both bounds."""
        unit = triangular_from_quantiles(1.0, 2.0, 4.0)
        for shift in SHIFTS:
            with self.subTest(shift=shift):
                fit = triangular_from_quantiles(1.0 + shift, 2.0 + shift, 4.0 + shift)
                self.assertLessEqual(
                    abs(fit.low - shift - unit.low), tolerance(shift) * 8.0
                )
                self.assertLessEqual(
                    abs(fit.high - shift - unit.high), tolerance(shift) * 8.0
                )

    def test_huge_shift_is_solved_or_refused_with_the_documented_reason(self) -> None:
        """At ``1e15`` widths the statements are rounded to the width itself."""
        for scale in (1e-300, 1.0, 1e200):
            for shift in (1e15, -1e15):
                with self.subTest(scale=scale, shift=shift):
                    ql, mode, qh = statements(scale, shift, 0.4, 0.05, 0.95)
                    try:
                        fit = triangular_from_quantiles(ql, mode, qh)
                    except ValueError as error:
                        self.assertIn("no triangular law has quantiles", str(error))
                    else:
                        self.assertLess(fit.low, fit.high)
                        self.assertLessEqual(fit.low, fit.mode)
                        self.assertLessEqual(fit.mode, fit.high)

    def test_unreachable_mode_is_still_refused(self) -> None:
        """A mode far outside the quantile interval has no triangular law."""
        for scale in SCALES:
            with self.subTest(scale=scale):
                with self.assertRaisesRegex(ValueError, "no triangular law"):
                    triangular_from_quantiles(scale * 1.0, scale * 40.0, scale * 2.0)


class TriangularLawAtExtremeWidthsTest(unittest.TestCase):
    """The returned triangular law has the stated quantiles at every width.

    The solved bounds are right at every width (see the classes above); the
    quantile function of the ``Triangular`` law itself loses its value below
    about ``1e-160`` and above about ``1e160``. These checks wait for that law
    to be repaired.
    """

    def test_law_quantiles_equal_the_statements(self) -> None:
        """``law.quantile(p)`` returns ``q_low`` and ``q_high`` at all widths."""
        for scale in SCALES:
            for p_low, p_high in PROBABILITY_PAIRS:
                for m in MODE_FRACTIONS:
                    with self.subTest(scale=scale, p=p_low, q=p_high, m=m):
                        ql, mode, qh = statements(scale, 0.0, m, p_low, p_high)
                        law = triangular_from_quantiles(
                            ql, mode, qh, p_low=p_low, p_high=p_high
                        ).law
                        self.assertLessEqual(
                            abs(law.quantile(p_low) / scale - ql / scale), 1e-12
                        )
                        self.assertLessEqual(
                            abs(law.quantile(p_high) / scale - qh / scale), 1e-12
                        )


class PertFromQuantilesTest(unittest.TestCase):
    """The PERT law solved from quantiles reproduces the statements."""

    def test_law_reproduces_the_stated_probabilities(self) -> None:
        """``cdf(q_low) = p_low`` and ``cdf(q_high) = p_high`` at every scale."""
        for scale in SCALES:
            for shift in (0.0, 1e3, -1e3):
                for p_low, p_high in PROBABILITY_PAIRS:
                    with self.subTest(scale=scale, shift=shift, p=(p_low, p_high)):
                        ql = scale * (shift + 1.0)
                        mode = scale * (shift + 2.0)
                        qh = scale * (shift + 4.0)
                        fit = pert_from_quantiles(
                            ql, mode, qh, p_low=p_low, p_high=p_high
                        )
                        tol = 1e-9 * (1.0 + abs(shift))
                        self.assertLessEqual(abs(fit.law.cdf(ql) - p_low), tol)
                        self.assertLessEqual(abs(fit.law.cdf(qh) - p_high), tol)

    def test_scaling_the_statements_scales_the_bounds(self) -> None:
        """Bounds of the scaled statements are ``w`` times the unit bounds."""
        unit = pert_from_quantiles(1.0, 2.0, 4.0)
        for scale in SCALES:
            with self.subTest(scale=scale):
                fit = pert_from_quantiles(scale * 1.0, scale * 2.0, scale * 4.0)
                self.assertLessEqual(abs(fit.low / scale / unit.low - 1.0), 1e-9)
                self.assertLessEqual(abs(fit.high / scale / unit.high - 1.0), 1e-9)


class ThreePointConstructionTest(unittest.TestCase):
    """Laws built directly from three points keep their location and scale."""

    def test_pert_from_three_points_has_the_pert_mean_at_every_scale(self) -> None:
        """The mean is ``(low + 4 mode + high) / 6`` (Malcolm et al.)."""
        for scale in SCALES:
            with self.subTest(scale=scale):
                law = pert_from_three_points(scale, 2.0 * scale, 4.0 * scale)
                expected = (1.0 + 8.0 + 4.0) / 6.0
                self.assertLessEqual(abs(law.mean / scale / expected - 1.0), 1e-12)

    def test_triangular_from_three_points_keeps_its_parameters(self) -> None:
        """The three parameters are stored as given."""
        for scale in SCALES:
            with self.subTest(scale=scale):
                law = triangular_from_three_points(scale, 2.0 * scale, 4.0 * scale)
                self.assertEqual(
                    (law.lower, law.mode, law.upper), (scale, 2.0 * scale, 4.0 * scale)
                )

    def test_fit_from_quantiles_pert_is_scale_free(self) -> None:
        """A PERT fit to scaled quantile pairs scales its bounds."""
        probabilities = [0.1, 0.5, 0.9]
        unit = fit_from_quantiles("pert", probabilities, [1.0, 2.0, 4.0])
        unit_parameters = dict(unit.parameters)
        for scale in (1e-100, 1.0, 1e100):
            with self.subTest(scale=scale):
                fit = fit_from_quantiles(
                    "pert", probabilities, [scale, 2.0 * scale, 4.0 * scale]
                )
                for name in ("lower", "mode", "upper"):
                    self.assertLessEqual(
                        abs(
                            dict(fit.parameters)[name] / scale / unit_parameters[name]
                            - 1.0
                        ),
                        1e-6,
                    )


if __name__ == "__main__":
    unittest.main()
