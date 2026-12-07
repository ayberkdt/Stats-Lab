"""Sobol pick-freeze estimators: translation invariance, scale, standard errors.

Translation invariance. Adding a constant ``c`` to the model leaves every
Sobol index unchanged, but the raw ``sobol2007`` and ``saltelli2002`` sums
contain ``c`` times a zero-mean quantity whose floating-point noise is
amplified by ``c``. The inputs below are multiples of ``2**-8``, so the model
``off + x0 + x1`` is exact in doubles for ``off`` up to ``1e12`` and any
difference between the runs is the estimator's own, not the model's rounding.

Standard errors. The Ishigami function has the closed-form indices quoted in
Saltelli et al. (2008): ``S = (0.3139, 0.4424, 0)`` and
``T = (0.5576, 0.4424, 0.2437)`` for ``a = 7`` and ``b = 0.1``. A delta-method
standard error is acceptable when its mean over repeated designs matches the
spread of the estimates over those designs and when the interval estimate
covers the closed form at close to the nominal rate.
"""

from __future__ import annotations

import math
import random
import statistics
import unittest
from fractions import Fraction

from uncertis.uq.sensitivity.analysis import SobolResult, estimate_sobol_indices

ESTIMATORS = (
    "saltelli2010",
    "saltelli2002",
    "sobol2007",
    "jansen",
    "martinez",
    "janon",
)
RATIO_ESTIMATORS = ("saltelli2010", "saltelli2002", "sobol2007", "jansen", "janon")

ISHIGAMI_A = 7.0
ISHIGAMI_B = 0.1
_V1 = 0.5 * (1.0 + ISHIGAMI_B * math.pi**4 / 5.0) ** 2
_V2 = ISHIGAMI_A**2 / 8.0
_V13 = ISHIGAMI_B**2 * math.pi**8 * (1.0 / 18.0 - 1.0 / 50.0)
_VAR = (
    ISHIGAMI_A**2 / 8.0
    + ISHIGAMI_B * math.pi**4 / 5.0
    + ISHIGAMI_B**2 * math.pi**8 / 18.0
    + 0.5
)
EXACT_FIRST = (_V1 / _VAR, _V2 / _VAR, 0.0)
EXACT_TOTAL = ((_V1 + _V13) / _VAR, _V2 / _VAR, _V13 / _VAR)


def _grid_draw(n: int, rng: random.Random) -> list[list[float]]:
    """Return ``n`` rows of three inputs, multiples of 2**-8 inside (-pi, pi)."""
    return [[rng.randint(-804, 804) / 256.0 for _ in range(3)] for _ in range(n)]


def _ishigami(x: tuple[float, ...]) -> float:
    """Return the Ishigami function with a = 7 and b = 0.1."""
    return (
        math.sin(x[0])
        + ISHIGAMI_A * math.sin(x[1]) ** 2
        + ISHIGAMI_B * x[2] ** 4 * math.sin(x[0])
    )


def _ishigami_draw(n: int, rng: random.Random) -> list[list[float]]:
    """Return ``n`` uniform rows on ``(-pi, pi)^3``."""
    return [[rng.uniform(-math.pi, math.pi) for _ in range(3)] for _ in range(n)]


class TranslationInvarianceTests(unittest.TestCase):
    """Indices must not depend on an additive offset of the model output."""

    def _run(self, estimator: str, offset: float, scale: float = 1.0) -> SobolResult:
        rng = random.Random(11)
        a = _grid_draw(1000, rng)
        b = _grid_draw(1000, rng)
        return estimate_sobol_indices(
            lambda x: scale * (offset + x[0] + x[1]), a, b, estimator=estimator
        )

    def test_offset_does_not_change_any_estimator(self) -> None:
        """The same indices to 1e-9 for offsets 0, 1e6 and 1e12."""
        for estimator in ESTIMATORS:
            base = self._run(estimator, 0.0)
            for offset in (1e6, 1e12):
                shifted = self._run(estimator, offset)
                with self.subTest(estimator=estimator, offset=offset):
                    for left, right in zip(
                        base.first_order, shifted.first_order, strict=False
                    ):
                        self.assertAlmostEqual(left, right, delta=1e-9)
                    for left, right in zip(
                        base.total_effect, shifted.total_effect, strict=False
                    ):
                        self.assertAlmostEqual(left, right, delta=1e-9)
                    self.assertAlmostEqual(
                        base.output_variance, shifted.output_variance, delta=1e-9
                    )

    def test_offset_result_matches_exact_rational_sobol2007(self) -> None:
        """The first-order index at offset 1e12 equals the exact rational value."""
        rng = random.Random(5)
        a = _grid_draw(300, rng)
        b = _grid_draw(300, rng)
        offset = 1e12
        result = estimate_sobol_indices(
            lambda x: offset + x[0] + x[1], a, b, estimator="sobol2007"
        )
        n = len(a)
        ya = [Fraction(offset + r[0] + r[1]) for r in a]
        yb = [Fraction(offset + r[0] + r[1]) for r in b]
        mean_a = sum(ya) / n
        variance = sum((v - mean_a) ** 2 for v in ya) / (n - 1)
        # The index is the one of the translated model: centre on the exact
        # mean of the pooled A and B outputs, which the sums are invariant to.
        pooled = sum(ya + yb) / (2 * n)
        yb_c = [v - pooled for v in yb]
        for i in range(3):
            yi = [
                Fraction(
                    offset + (br[0] if i == 0 else ar[0]) + (br[1] if i == 1 else ar[1])
                )
                for ar, br in zip(a, b, strict=False)
            ]
            exact = sum(u * (w - v) for u, v, w in zip(yb_c, ya, yi, strict=False)) / (
                (n - 1) * variance
            )
            self.assertAlmostEqual(result.first_order[i], float(exact), delta=1e-9)

    def test_extreme_output_scale_does_not_change_any_estimator(self) -> None:
        """Outputs scaled by 1e-150 and 1e150 give the indices of the unit scale."""
        for estimator in ESTIMATORS:
            base = self._run(estimator, 0.0)
            for scale in (1e-150, 1e150):
                with self.subTest(estimator=estimator, scale=scale):
                    scaled = self._run(estimator, 0.0, scale)
                    for left, right in zip(
                        base.first_order, scaled.first_order, strict=False
                    ):
                        self.assertAlmostEqual(left, right, delta=1e-6)
                    for left, right in zip(
                        base.total_effect, scaled.total_effect, strict=False
                    ):
                        self.assertAlmostEqual(left, right, delta=1e-6)
                    self.assertAlmostEqual(
                        scaled.output_variance / scale**2,
                        base.output_variance,
                        delta=1e-6 * base.output_variance,
                    )

    def test_constant_output_is_refused_with_value_error(self) -> None:
        """A constant model has no variance to apportion, at any offset or scale."""
        rng = random.Random(2)
        a = _grid_draw(50, rng)
        b = _grid_draw(50, rng)
        for estimator in ESTIMATORS:
            for constant in (3.0, 1e12, 1e-200, 1e200):
                with self.subTest(estimator=estimator, constant=constant):
                    with self.assertRaises(ValueError):
                        estimate_sobol_indices(
                            lambda x, c=constant: c, a, b, estimator=estimator
                        )


class StandardErrorTests(unittest.TestCase):
    """Delta-method standard errors of the pick-freeze indices."""

    def test_fields_default_to_empty_tuples(self) -> None:
        """A result built by hand carries no standard errors."""
        result = SobolResult((0.5, 0.5), (0.5, 0.5), None, 1.0, 10, 40)
        self.assertEqual(result.first_order_standard_errors, ())
        self.assertEqual(result.total_effect_standard_errors, ())

    def test_ratio_estimators_report_one_error_per_input(self) -> None:
        """Every ratio-form estimator reports finite non-negative errors."""
        rng = random.Random(4)
        a = _ishigami_draw(300, rng)
        b = _ishigami_draw(300, rng)
        for estimator in RATIO_ESTIMATORS:
            with self.subTest(estimator=estimator):
                result = estimate_sobol_indices(_ishigami, a, b, estimator=estimator)
                self.assertEqual(len(result.first_order_standard_errors), 3)
                self.assertEqual(len(result.total_effect_standard_errors), 3)
                for value in (
                    *result.first_order_standard_errors,
                    *result.total_effect_standard_errors,
                ):
                    self.assertTrue(math.isfinite(value) and value >= 0.0)

    def test_martinez_reports_no_errors(self) -> None:
        """The correlation form has no direct ratio of means and stays empty."""
        rng = random.Random(4)
        a = _ishigami_draw(100, rng)
        b = _ishigami_draw(100, rng)
        result = estimate_sobol_indices(_ishigami, a, b, estimator="martinez")
        self.assertEqual(result.first_order_standard_errors, ())
        self.assertEqual(result.total_effect_standard_errors, ())

    def test_errors_do_not_depend_on_offset_or_scale(self) -> None:
        """The errors are ratios, so an affine change of the output keeps them."""
        rng = random.Random(8)
        a = _grid_draw(400, rng)
        b = _grid_draw(400, rng)
        for estimator in RATIO_ESTIMATORS:
            base = estimate_sobol_indices(
                lambda x: x[0] + x[1] ** 2, a, b, estimator=estimator
            )
            moved = estimate_sobol_indices(
                lambda x: 1e150 * (x[0] + x[1] ** 2), a, b, estimator=estimator
            )
            with self.subTest(estimator=estimator):
                for left, right in zip(
                    base.first_order_standard_errors,
                    moved.first_order_standard_errors,
                    strict=False,
                ):
                    self.assertAlmostEqual(left, right, delta=1e-6 * max(left, 1e-3))
                for left, right in zip(
                    base.total_effect_standard_errors,
                    moved.total_effect_standard_errors,
                    strict=False,
                ):
                    self.assertAlmostEqual(left, right, delta=1e-6 * max(left, 1e-3))

    def test_ishigami_errors_match_spread_and_cover_closed_form(self) -> None:
        """Mean error within 25 % of the spread; 1.96 SE covers in >= 33 of 40.

        The acceptance rule is fixed for 100 designs (coverage in at least 88).
        To bound the run time this test uses 40 designs of N = 2000 and the
        matching binomial bound: at the nominal 95 % coverage the chance of
        fewer than 33 covered runs out of 40 is 7e-4 per index, whereas 88 of
        100 has a chance of 1.5e-3.
        """
        n_rows, seeds = 2000, 40
        for estimator in RATIO_ESTIMATORS:
            first, total = [], []
            first_se, total_se = [], []
            for seed in range(seeds):
                rng = random.Random(1000 + seed)
                a = _ishigami_draw(n_rows, rng)
                b = _ishigami_draw(n_rows, rng)
                result = estimate_sobol_indices(_ishigami, a, b, estimator=estimator)
                first.append(result.first_order)
                total.append(result.total_effect)
                first_se.append(result.first_order_standard_errors)
                total_se.append(result.total_effect_standard_errors)
            for name, values, errors, exact in (
                ("first", first, first_se, EXACT_FIRST),
                ("total", total, total_se, EXACT_TOTAL),
            ):
                for i in range(3):
                    spread = statistics.stdev(row[i] for row in values)
                    mean_error = statistics.fmean(row[i] for row in errors)
                    covered = sum(
                        abs(row[i] - exact[i]) <= 1.96 * err[i]
                        for row, err in zip(values, errors, strict=False)
                    )
                    with self.subTest(estimator=estimator, kind=name, index=i):
                        self.assertLessEqual(abs(mean_error / spread - 1.0), 0.25)
                        self.assertGreaterEqual(covered, 33)


if __name__ == "__main__":
    unittest.main()
