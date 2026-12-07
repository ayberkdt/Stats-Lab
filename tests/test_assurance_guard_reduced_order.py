"""Reduced-order routines must give scale-free answers and name the true reason.

Expected values come from closed forms. A snapshot set whose rows are
``(3s, 0)`` and ``(0, 4s)`` has singular values ``4s`` and ``3s``, hence the
cumulative energy fractions ``16/25`` and ``1`` for every scale ``s``. A
circle ``(cos t, sin t)`` has the exact generator ``x' = -y, y' = x``.

References:
    [EQ-SUR-ROM-001], [REF-SIROVICH-1987], [REF-GOLUB-VANLOAN-2013].

"""

from __future__ import annotations

import math
import unittest
from collections.abc import Sequence

from uncertis.uq.surrogates import reduced_order as ro

SCALES = (1e-300, 1e-200, 1e-160, 1e-100, 1.0, 1e100, 1e160, 1e200, 1e300)


class PodScaleTests(unittest.TestCase):
    """The energy rule of ``fit_pod`` must not depend on the unit of the data."""

    def test_energy_fractions_are_scale_free(self) -> None:
        """Fractions ``16/25`` and ``1`` hold at every scale from 1e-300 to 1e300."""
        for sc in SCALES:
            with self.subTest(scale=sc):
                basis = ro.fit_pod([(3.0 * sc, 0.0), (0.0, 4.0 * sc)], rank=2)
                self.assertAlmostEqual(
                    basis.energy_fractions[0], 16.0 / 25.0, places=12
                )
                self.assertAlmostEqual(basis.energy_fractions[1], 1.0, places=12)

    def test_energy_rule_selects_the_scale_one_rank(self) -> None:
        """``energy=0.5`` keeps one mode and ``energy=0.7`` two, at every scale."""
        for sc in SCALES:
            for fraction, expected in ((0.5, 1), (0.64, 1), (0.7, 2), (1.0, 2)):
                with self.subTest(scale=sc, energy=fraction):
                    basis = ro.fit_pod(
                        [(3.0 * sc, 0.0), (0.0, 4.0 * sc)], energy=fraction
                    )
                    self.assertEqual(basis.rank, expected)

    def test_smooth_data_matches_the_scale_one_answer(self) -> None:
        """A generic rank-3 set gives the scale-1 fractions and rank at all scales."""
        base = [
            (
                math.cos(0.3 * k),
                math.sin(0.3 * k),
                0.5 * math.cos(0.3 * k) + 0.1 * math.sin(0.7 * k),
            )
            for k in range(12)
        ]
        ref = ro.fit_pod(base, energy=0.99)
        self.assertEqual(ref.rank, 2)
        for sc in SCALES:
            with self.subTest(scale=sc):
                snaps = [tuple(sc * v for v in row) for row in base]
                got = ro.fit_pod(snaps, energy=0.99)
                self.assertEqual(got.rank, ref.rank)
                for a, b in zip(
                    got.energy_fractions, ref.energy_fractions, strict=True
                ):
                    self.assertAlmostEqual(a, b, places=9)
                self.assertAlmostEqual(
                    got.truncation_error / sc, ref.truncation_error, places=9
                )

    def test_zero_data_keep_the_refusal(self) -> None:
        """Identically zero snapshots still raise the zero-energy refusal."""
        with self.assertRaisesRegex(ValueError, "zero energy|numerical rank"):
            ro.fit_pod([(0.0, 0.0), (0.0, 0.0)], energy=0.9)


class SindyScaleTests(unittest.TestCase):
    """``fit_sindy`` must recover the circle generator at every data scale."""

    def circle(
        self, sc: float
    ) -> tuple[list[tuple[float, ...]], list[tuple[float, ...]]]:
        """Return 30 states on a circle of radius ``sc`` and exact derivatives.

        The generator is ``x' = -y, y' = x``, so the derivative of ``(x, y)``
        is ``(-y, x)`` exactly, with no differencing error.
        """
        states = [(sc * math.cos(0.3 * k), sc * math.sin(0.3 * k)) for k in range(30)]
        return states, [(-s[1], s[0]) for s in states]

    def test_linear_coefficients_at_all_scales(self) -> None:
        """Terms ``x`` and ``y`` get ``-1`` and ``+1`` at every scale."""
        dictionary = ro.polynomial_dictionary(2, 1)
        for sc in (1e-250, 1e-200, 1e-170, 1e-100, 1.0, 1e100, 1e160, 1e200, 1e250):
            with self.subTest(scale=sc):
                states, ders = self.circle(sc)
                fit = ro.fit_sindy(states, ders, dictionary, threshold=0.05)
                self.assertEqual(fit.converged, (True, True))
                self.assertAlmostEqual(fit.coefficients[0][2], -1.0, places=6)
                self.assertAlmostEqual(fit.coefficients[0][1], 0.0, places=6)
                self.assertAlmostEqual(fit.coefficients[1][1], 1.0, places=6)
                self.assertAlmostEqual(fit.coefficients[1][2], 0.0, places=6)
                for const in (fit.coefficients[0][0], fit.coefficients[1][0]):
                    self.assertLessEqual(abs(const), 1e-9 * sc)
                for rel in fit.relative_residuals:
                    self.assertLess(rel, 1e-9)

    def test_unnormalised_underflow_is_refused(self) -> None:
        """Without column scaling, squares that underflow raise ValueError."""
        dictionary = ro.polynomial_dictionary(2, 1)
        states, ders = self.circle(1e-200)
        with self.assertRaisesRegex(ValueError, "magnitude"):
            ro.fit_sindy(states, ders, dictionary, threshold=0.05, normalize=False)

    def test_unnormalised_moderate_scale_unchanged(self) -> None:
        """Without column scaling, a moderate scale still gives exact coefficients."""
        dictionary = ro.polynomial_dictionary(2, 1)
        states, ders = self.circle(1.0)
        fit = ro.fit_sindy(states, ders, dictionary, threshold=0.05, normalize=False)
        self.assertAlmostEqual(fit.coefficients[0][2], -1.0, places=9)
        self.assertAlmostEqual(fit.coefficients[1][1], 1.0, places=9)

    def test_derivative_scale_differs_from_state_scale(self) -> None:
        """For ``x' = -k y, y' = k x`` the coefficients are ``-k`` and ``+k``."""
        dictionary = ro.polynomial_dictionary(2, 1)
        for sc in (1e-200, 1.0, 1e100):
            for k in (0.5, 7.5, 1e3):
                with self.subTest(scale=sc, rate=k):
                    states, ders = self.circle(sc)
                    ders = [(k * a, k * b) for a, b in ders]
                    fit = ro.fit_sindy(states, ders, dictionary, threshold=0.05)
                    self.assertAlmostEqual(fit.coefficients[0][2] / k, -1.0, places=6)
                    self.assertAlmostEqual(fit.coefficients[1][1] / k, 1.0, places=6)

    def test_unnormalised_small_states_with_unit_derivatives_refused(self) -> None:
        """States of 1e-200 against derivatives of 1 must not become a zero model."""
        dictionary = ro.polynomial_dictionary(2, 1)
        states, _ = self.circle(1e-200)
        ders = [(math.cos(0.3 * k), math.sin(0.3 * k)) for k in range(30)]
        with self.assertRaisesRegex(ValueError, "magnitude"):
            ro.fit_sindy(states, ders, dictionary, threshold=0.05, normalize=False)

    def test_operator_inference_residual_is_scale_free(self) -> None:
        """The relative residual of an exact linear fit is tiny at all scales."""
        base = [
            (math.cos(0.3 * k), math.sin(0.3 * k), 0.5 * math.cos(0.3 * k))
            for k in range(12)
        ]
        rates = [
            (
                -0.3 * math.sin(0.3 * k),
                0.3 * math.cos(0.3 * k),
                -0.15 * math.sin(0.3 * k),
            )
            for k in range(12)
        ]
        for sc in (1e-200, 1e-100, 1.0, 1e100, 1e200):
            with self.subTest(scale=sc):
                snaps = [tuple(sc * v for v in row) for row in base]
                ders = [tuple(sc * v for v in row) for row in rates]
                basis = ro.fit_pod(snaps, rank=2)
                fit = ro.fit_operator_inference(basis, snaps, ders, regularization=0.0)
                self.assertLess(fit.relative_residual, 1e-8)


class SimulateOverflowTests(unittest.TestCase):
    """``ReducedModel.simulate`` must report an overflow, not raise it."""

    def test_overflowing_linear_operator_stops_and_reports(self) -> None:
        """Entries of 1e200 make the first stage overflow: ``completed`` is False."""
        model = ro.ReducedModel(
            (0.0, 0.0), ((1e200, -1e200), (1e200, 1e200)), None, None
        )
        run = model.simulate((1.0, 1.0), step=1.0, steps=3)
        self.assertFalse(run.completed)
        self.assertEqual(len(run.states), 1)
        self.assertIn("overflow", run.stop_reason)

    def test_moderate_operator_still_completes(self) -> None:
        """Decay ``a' = -a`` for 10 steps of 0.1 gives ``exp(-1)`` within RK4 error."""
        model = ro.ReducedModel((0.0,), ((-1.0,),), None, None)
        run = model.simulate((1.0,), step=0.1, steps=10)
        self.assertTrue(run.completed)
        self.assertAlmostEqual(run.states[-1][0], math.exp(-1.0), places=6)

    def test_shape_errors_are_not_swallowed(self) -> None:
        """A wrong initial length is still a ValueError about the dimension."""
        model = ro.ReducedModel((0.0,), ((-1.0,),), None, None)
        with self.assertRaisesRegex(ValueError, "reduced dimension"):
            model.simulate((1.0, 2.0), step=0.1, steps=2)

    def test_rhs_overflow_is_an_overflow_error(self) -> None:
        """The right-hand side itself raises the documented OverflowError."""
        model = ro.ReducedModel(
            (0.0, 0.0), ((1e200, -1e200), (1e200, 1e200)), None, None
        )
        with self.assertRaises(OverflowError):
            model.rhs((1e200, 1e200))


class RegularizationSelectionInputTests(unittest.TestCase):
    """Input errors of the selection are raised as such, before any candidate."""

    def setUp(self) -> None:
        """Build a rank-2 basis and a rotating trajectory with exact derivatives."""
        self.snaps = [
            (math.cos(0.3 * k), math.sin(0.3 * k), 0.5 * math.cos(0.3 * k))
            for k in range(12)
        ]
        self.ders = [
            (
                -0.3 * math.sin(0.3 * k),
                0.3 * math.cos(0.3 * k),
                -0.15 * math.sin(0.3 * k),
            )
            for k in range(12)
        ]
        self.basis = ro.fit_pod(self.snaps, rank=2)

    def select(self, **overrides: object) -> object:
        """Call the selection with the shared data and the given overrides."""
        args: dict[str, object] = {
            "snapshots": self.snaps,
            "derivatives": self.ders,
            "step": 0.3,
            "candidates": [0.0, 1e-6],
        }
        args.update(overrides)
        return ro.select_operator_inference_regularization(self.basis, **args)  # type: ignore[arg-type]

    def test_valid_input_selects(self) -> None:
        """The neighbour case with consistent shapes still returns a selection."""
        result = self.select()
        self.assertIn(result.selected, (0.0, 1e-6))  # type: ignore[attr-defined]

    def test_shape_errors_name_the_shape(self) -> None:
        """Short, long, narrow derivatives and a wrong basis width are shape errors."""
        cases = {
            "short": {"derivatives": self.ders[:3]},
            "long": {"derivatives": self.ders + self.ders[:2]},
            "narrow": {"derivatives": [d[:2] for d in self.ders]},
            "basis width": {
                "snapshots": [s[:2] for s in self.snaps],
                "derivatives": [d[:2] for d in self.ders],
            },
        }
        for name, overrides in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(ValueError) as caught:
                    self.select(**overrides)
                self.assertNotIn("every candidate", str(caught.exception))
                self.assertRegex(str(caught.exception), "same|width|dimension")

    def test_too_many_parameters_names_the_size(self) -> None:
        """More parameters than training samples is a size error, not a failure."""
        with self.assertRaises(ValueError) as caught:
            self.select(quadratic=True, validation_fraction=0.7)
        self.assertNotIn("every candidate", str(caught.exception))
        self.assertIn("parameters", str(caught.exception))


class EigenGeneralScaleTests(unittest.TestCase):
    """``eigen_general`` of ``sc * A`` has ``sc`` times the eigenvalues of ``A``."""

    A = ((2.0, 1.0, 0.0), (0.0, 3.0, 1.0), (1.0, 0.0, 1.0))

    def test_eigenpairs_at_all_scales(self) -> None:
        """Roots of ``det(A - l I) = (2-l)(3-l)(1-l) + 1`` and ``|A v - l v|`` small."""
        for sc in (
            1e-300,
            1e-200,
            1e-160,
            1e-100,
            1.0,
            1e100,
            1e150,
            1e160,
            1e200,
            1e300,
        ):
            with self.subTest(scale=sc):
                matrix = [[sc * x for x in row] for row in self.A]
                values, vectors = ro.eigen_general(matrix)
                self.assertEqual(len(values), 3)
                for lam, vec in zip(values, vectors, strict=True):
                    unit = lam / sc
                    det = (2.0 - unit) * (3.0 - unit) * (1.0 - unit) + 1.0
                    self.assertLess(abs(det), 1e-9)
                    resid = max(
                        abs(
                            sum(a * v for a, v in zip(row, vec, strict=True))
                            - unit * vec[i]
                        )
                        for i, row in enumerate(self.A)
                    )
                    self.assertLess(resid / 3.0, 1e-8)

    def test_unrepresentable_eigenvalue_is_refused(self) -> None:
        """Eigenvalue 2e308 of a matrix of 1e308 entries is not a finite float."""
        with self.assertRaisesRegex(ValueError, "representable"):
            ro.eigen_general([[1e308, 1e308], [1e308, 1e308]])


class GaussianBumpScaleTests(unittest.TestCase):
    """The Gaussian radial dictionary must not depend on the unit of the state."""

    def test_small_width_at_every_scale(self) -> None:
        """``exp(-d^2 / (2 w^2))`` with ``d = k w`` is ``exp(-k^2 / 2)``."""
        for width in (1e-250, 1e-200, 1e-100, 1.0, 1e100):
            for k in (0.0, 0.5, 1.0, 2.0):
                with self.subTest(width=width, offset=k):
                    features = ro.rbf_dictionary([(0.0, 0.0)], width)((k * width, 0.0))
                    self.assertAlmostEqual(
                        features[1], math.exp(-0.5 * k * k), places=12
                    )

    def test_far_state_gives_zero_not_an_exception(self) -> None:
        """A state astronomically far from the centre gives a bump of exactly 0."""
        features = ro.rbf_dictionary([(0.0,)], 1.0)((1e200,))
        self.assertEqual(features[1], 0.0)


class SindyResidualCostTests(unittest.TestCase):
    """The residual of the fit scans each library column a fixed number of times."""

    def test_scale_lookups_do_not_grow_with_the_sample_count(self) -> None:
        """The number of column-scale lookups is the same for 40 and 160 samples.

        The scale of a column is its largest magnitude, found by a pass over
        the column. Looking it up once per sample makes the fit quadratic in
        the number of samples; the count of lookups must depend on the numbers
        of columns and equations only.
        """
        original = ro._binary_exponent
        counts = []
        for samples in (40, 160):
            times = [0.05 * k for k in range(samples)]
            states = [
                (math.exp(-0.1 * t) * math.cos(t), math.exp(-0.1 * t) * math.sin(t))
                for t in times
            ]
            ders = [(-0.1 * x - y, x - 0.1 * y) for x, y in states]
            calls = 0

            def counting(values: Sequence[float]) -> int:
                nonlocal calls
                calls += 1
                return original(values)

            ro._binary_exponent = counting  # type: ignore[assignment]
            try:
                fit = ro.fit_sindy(
                    states, ders, ro.polynomial_dictionary(2, 1), threshold=0.05
                )
            finally:
                ro._binary_exponent = original  # type: ignore[assignment]
            counts.append(calls)
            self.assertAlmostEqual(fit.coefficients[0][1], -0.1, delta=1e-9)
            self.assertAlmostEqual(fit.coefficients[0][2], -1.0, delta=1e-9)
            self.assertLess(max(fit.relative_residuals), 1e-12)
        self.assertEqual(counts[0], counts[1])
        self.assertLess(counts[1], 40)


if __name__ == "__main__":
    unittest.main()
