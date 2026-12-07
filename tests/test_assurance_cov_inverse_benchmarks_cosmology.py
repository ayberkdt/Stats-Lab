"""Refusals, failed evaluations and closed forms of the cosmology benchmarks.

The expected values come from closed forms and independent identities. For
bin values ``b_j`` the dark-energy factor inside the first bin is ``X(z) =
(1 + z)^(3 b)`` and the equation of state is ``-1 + b`` there and ``-1``
beyond the last edge. The comoving distance is ``c / H0`` times the integral
of ``1 / E``, which an adaptive quadrature of the library evaluates
independently of the model's fixed Gauss-Legendre panels. The volume distance
of the BAO model is ``(z D_M^2 c / H)^(1/3)`` with ``D_M`` the comoving
distance and ``H = H0 E``. The vector-Jacobian product is the adjoint of the
Jacobian-vector product, ``<J'w, v> = <w, Jv>``. The oscillating truth is
projected on the bins by the integral ``int (1 + w) / (1 + t) dt / ln((1 + b)
/ (1 + a))``. The remaining cases are refusals, checked by exception type and
a fragment of the message that names the reason.
"""

from __future__ import annotations

import math
import unittest

from uncertis.inverse.benchmarks.cosmology import (
    BaoDistanceModel,
    CalibrationNoise,
    ExpansionHistoryModel,
    JointExpansionModel,
    greedy_redshift_design,
    interval_calibration,
    synthetic_expansion_history_benchmark,
)
from uncertis.numerics import integrate
from uncertis.numerics.linalg import DiagonalCovariance, ScaledIdentityCovariance

C_KM_S = 299792.458


def _model(**kwargs: object) -> ExpansionHistoryModel:
    """Return a one-bin distance-modulus model at two redshifts."""
    return ExpansionHistoryModel([0.5, 1.0], "piecewise_constant", [0.0, 1.0], **kwargs)  # type: ignore[arg-type]


class ModelArgumentTests(unittest.TestCase):
    """Constructor and input checks of :class:`ExpansionHistoryModel`."""

    def test_constructor_refusals(self) -> None:
        """No redshifts, no edges and a string for the nuisance list."""
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            ExpansionHistoryModel([], "piecewise_constant", [0.0, 1.0])
        with self.assertRaisesRegex(ValueError, "bin_edges is required"):
            ExpansionHistoryModel([0.5], "piecewise_constant", None)
        with self.assertRaisesRegex(TypeError, "sequence of names"):
            ExpansionHistoryModel(
                [0.5], "piecewise_constant", [0.0, 1.0], nuisance="omega_m"
            )

    def test_parameter_vector_type(self) -> None:
        """A string, a number and a boolean entry are not parameter vectors."""
        model = _model()
        with self.assertRaisesRegex(TypeError, "sequence of reals"):
            model.value("0")  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "sequence of reals"):
            model.value(0.0)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "real numbers"):
            model.value([True])

    def test_overflowing_exponent(self) -> None:
        """A bin value of 1e4 overflows ``exp(3 s)``.

        ``value`` then returns an all-nan vector (a rejected trial), while the
        Jacobian products refuse with the reason named.
        """
        model = _model()
        out = model.value([1e4])
        self.assertEqual(len(out), 2)
        self.assertTrue(all(math.isnan(v) for v in out))
        with self.assertRaisesRegex(ValueError, "overflows"):
            model.jvp([1e4], [1.0])
        with self.assertRaisesRegex(ValueError, "overflows"):
            model.vjp([1e4], [1.0, 1.0])

    def test_adjoint_weights(self) -> None:
        """The weights must be a sequence of the output length."""
        model = _model()
        with self.assertRaisesRegex(TypeError, "w must be a sequence"):
            model.vjp([0.1], 1.0)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "w must have length 2"):
            model.vjp([0.1], [1.0])


class ClosedFormTests(unittest.TestCase):
    """Equation of state, dark-energy factor, expansion rate and distance."""

    def test_equation_of_state_and_factor(self) -> None:
        """``w = -1 + b`` inside the bin, ``-1`` beyond; ``X = (1 + z)^(3 b)``."""
        model = _model()
        w = model.equation_of_state([0.2], [0.5, 2.0])
        self.assertAlmostEqual(w[0], -0.8, delta=1e-15)
        self.assertEqual(w[1], -1.0)
        factor = model.dark_energy_factor([0.2], [0.5, 1.0])
        self.assertAlmostEqual(factor[0] / 1.5**0.6, 1.0, delta=1e-13)
        self.assertAlmostEqual(factor[1] / 2.0**0.6, 1.0, delta=1e-13)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            model.equation_of_state([0.2], [-0.1])
        with self.assertRaisesRegex(ValueError, "non-negative"):
            model.dark_energy_factor([0.2], [-0.1])

    def test_expansion_rate_of_lambda_cdm(self) -> None:
        """At ``b = 0``: ``E = sqrt(Om (1 + z)^3 + 1 - Om)``."""
        model = _model()
        rate = model.expansion_rate([0.0], [0.5, 1.0])
        for z, value in zip((0.5, 1.0), rate, strict=True):
            expected = math.sqrt(0.3 * (1.0 + z) ** 3 + 0.7)
            self.assertAlmostEqual(value / expected, 1.0, delta=1e-14)

    def test_comoving_distance_against_adaptive_quadrature(self) -> None:
        """``D_C = c / H0 int_0^z dt / E(t)`` for lambda-CDM, relative 1e-10.

        The model uses fixed 5-point Gauss-Legendre panels (four per segment)
        on a smooth integrand, whose error is far below 1e-10; the adaptive
        quadrature is requested to 1e-13.
        """
        model = _model()
        distances = model.comoving_distance([0.0])
        for z, value in zip((0.5, 1.0), distances, strict=True):
            integral = integrate(
                lambda t: 1.0 / math.sqrt(0.3 * (1.0 + t) ** 3 + 0.7),
                0.0,
                z,
                rel_tol=1e-13,
            ).value
            expected = C_KM_S / 70.0 * integral
            self.assertAlmostEqual(value / expected, 1.0, delta=1e-10)

    def test_matter_density_outside_the_unit_interval(self) -> None:
        """A free ``omega_m`` of 1.5 is refused by the rate and the distance."""
        model = _model(nuisance=("omega_m",))
        with self.assertRaisesRegex(ValueError, "omega_m must lie in"):
            model.expansion_rate([0.0, 1.5], [0.5])
        with self.assertRaisesRegex(ValueError, "omega_m must lie in"):
            model.comoving_distance([0.0, 1.5])


class SyntheticBenchmarkTests(unittest.TestCase):
    """Argument checks and the oscillating truth of the A02 benchmark."""

    def test_default_grid_needs_z_max_above_the_first_point(self) -> None:
        """The default grid starts at 0.05, so ``z_max <= 0.05`` is empty."""
        with self.assertRaisesRegex(ValueError, "must exceed 0.05"):
            synthetic_expansion_history_benchmark(z_max=0.05)

    def test_edges_must_reach_the_largest_redshift(self) -> None:
        """Explicit edges ending below the data are refused."""
        with self.assertRaisesRegex(ValueError, "must reach the largest redshift"):
            synthetic_expansion_history_benchmark(
                redshifts=[0.2, 0.9], bins=[0.0, 0.5, 0.8]
            )

    def test_relative_noise_sets_the_level(self) -> None:
        """The noise sd is ``r ||b|| / sqrt(m)`` for the exact data ``b``."""
        bench = synthetic_expansion_history_benchmark(
            count=5, bins=2, relative_noise=0.01
        )
        expected = 0.01 * math.hypot(*bench.exact_data) / math.sqrt(5)
        self.assertAlmostEqual(bench.noise_level / expected, 1.0, delta=1e-14)

    def test_oscillating_truth_is_projected_on_the_bins(self) -> None:
        """Bin values are the projection of ``1 + w = 0.2 sin(4 pi t)``.

        Each value is ``int (1+w)/(1+t) dt / ln((1+b)/(1+a))`` over the bin.

        The integral is evaluated by the library's adaptive quadrature to
        1e-13; the benchmark projects with 40 sub-panels of 5-point
        Gauss-Legendre per bin, accurate to far below 1e-10.
        """
        edges = [0.0, 0.5, 1.0]
        bench = synthetic_expansion_history_benchmark(
            truth="oscillating", count=6, z_max=1.0, bins=edges
        )
        self.assertFalse(bench.same_discretization)
        self.assertIn("model_misspecification", bench.pathologies)
        for j, (a, b) in enumerate(zip(edges, edges[1:], strict=False)):
            integral = integrate(
                lambda t: 0.2 * math.sin(4.0 * math.pi * t) / (1.0 + t),
                a,
                b,
                rel_tol=1e-13,
            ).value
            expected = integral / math.log((1.0 + b) / (1.0 + a))
            self.assertAlmostEqual(bench.truth[j], expected, delta=1e-10)


class BaoModelTests(unittest.TestCase):
    """The distance-ratio model and its Jacobian products."""

    def _model(self, **kwargs: object) -> BaoDistanceModel:
        """Return a one-bin BAO model at two redshifts."""
        return BaoDistanceModel(
            [0.5, 1.0],
            "piecewise_constant",
            [0.0, 1.0],
            **kwargs,  # type: ignore[arg-type]
        )

    def test_nuisance_must_be_a_list_of_names(self) -> None:
        """A bare string is not a list of nuisance names."""
        with self.assertRaisesRegex(TypeError, "sequence of names"):
            self._model(nuisance="omega_m")

    def test_volume_distance_closed_form(self) -> None:
        """``D_V = (z D_M^2 c / H)^(1/3)`` with ``D_M`` and ``H`` of the inner model.

        The model reaches it through ``10^((mu - 25)/5)`` and a cube root;
        the round trip through ``log10`` and ``exp`` keeps 1e-12 relative.
        """
        bao = self._model()
        inner = _model()
        x = [0.1]
        dv = bao.volume_distance(x)
        dm = inner.comoving_distance(x)
        rate = inner.expansion_rate(x, [0.5, 1.0])
        for z, d, e, v in zip((0.5, 1.0), dm, rate, dv, strict=True):
            expected = (z * d * d * C_KM_S / (70.0 * e)) ** (1.0 / 3.0)
            self.assertAlmostEqual(v / expected, 1.0, delta=1e-12)
        ratio = bao.value(x)
        self.assertEqual(bao.redshifts, (0.5, 1.0))
        for v, r in zip(dv, ratio, strict=True):
            self.assertAlmostEqual(v / (147.0 * r), 1.0, delta=1e-14)

    def test_sound_horizon_nuisance_and_adjoint_identity(self) -> None:
        """With ``log10_rs`` free: ``<J'w, v> = <w, Jv>`` and the horizon scales ``y``.

        ``y = D_V / r_s`` so ``d y / d log10 r_s = -ln 10 y``; the adjoint
        identity holds to rounding (1e-12 relative to the larger product).
        """
        bao = self._model(nuisance=("log10_rs",))
        x = [0.1, math.log10(147.0)]
        v = [0.3, -0.2]
        w = [0.7, -1.1]
        jv = bao.jvp(x, v)
        jtw = bao.vjp(x, w)
        left = sum(a * b for a, b in zip(jtw, v, strict=True))
        right = sum(a * b for a, b in zip(w, jv, strict=True))
        self.assertAlmostEqual(left / right, 1.0, delta=1e-12)
        y = bao.value(x)
        only_rs = bao.jvp(x, [0.0, 1.0])
        for yi, di in zip(y, only_rs, strict=True):
            self.assertAlmostEqual(di / (-math.log(10.0) * yi), 1.0, delta=1e-12)

    def test_adjoint_identity_without_nuisance(self) -> None:
        """With only the bin free, ``<J'w, v> = <w, Jv>`` to rounding (1e-12)."""
        bao = self._model()
        x = [0.1]
        jv = bao.jvp(x, [0.4])
        jtw = bao.vjp(x, [0.7, -1.1])
        left = jtw[0] * 0.4
        right = sum(a * b for a, b in zip([0.7, -1.1], jv, strict=True))
        self.assertAlmostEqual(left / right, 1.0, delta=1e-12)

    def test_argument_checks(self) -> None:
        """Vector type, direction length and weight length."""
        bao = self._model()
        with self.assertRaisesRegex(TypeError, "sequence of reals"):
            bao.value("0")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "v must have length 1"):
            bao.jvp([0.1], [0.1, 0.2])
        with self.assertRaisesRegex(ValueError, "w must have length 2"):
            bao.vjp([0.1], [1.0])


class _FakeMember:
    """A member model with arbitrary parameter names."""

    output_dimension = 1

    def __init__(self, names: tuple[str, ...]) -> None:
        """Store the parameter names."""
        self.parameter_names = names


class JointModelTests(unittest.TestCase):
    """Validation of the joint model and its vectors."""

    def test_models_argument(self) -> None:
        """A string is not a list of models; an unknown nuisance is refused."""
        with self.assertRaisesRegex(TypeError, "sequence of models"):
            JointExpansionModel("models")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "unknown nuisance name"):
            JointExpansionModel([_FakeMember(("x1", "bogus"))])

    def test_vector_lengths(self) -> None:
        """A parameter vector or weight vector of the wrong length is refused."""
        joint = JointExpansionModel([_model(), _model()])
        self.assertEqual(joint.output_dimension, 4)
        with self.assertRaisesRegex(ValueError, "vector must have length 1"):
            joint.value([0.0, 0.0])
        with self.assertRaisesRegex(ValueError, "w must have length 4"):
            joint.vjp([0.0], [1.0, 1.0])


class DesignAndCalibrationTests(unittest.TestCase):
    """Greedy design arguments and interval calibration."""

    def test_base_redshifts_must_be_a_sequence(self) -> None:
        """A string is not a list of base redshifts."""
        with self.assertRaisesRegex(TypeError, "base_redshifts must be a sequence"):
            greedy_redshift_design(
                "0.1",  # type: ignore[arg-type]
                [0.3, 0.6],
                1,
                bin_edges=[0.0, 1.0],
                calibration=CalibrationNoise(0.1),
            )

    def test_empty_base_has_zero_information(self) -> None:
        """With no existing data the baseline information gain is exactly 0."""
        design = greedy_redshift_design(
            [],
            [0.3, 0.6, 0.9],
            2,
            bin_edges=[0.0, 1.0],
            calibration=CalibrationNoise(0.1),
        )
        self.assertEqual(design.base_eig, 0.0)
        self.assertEqual(len(design.selected), 2)
        self.assertLess(design.telescoping_error, 1e-12)

    def test_interval_calibration_checks_and_identity(self) -> None:
        """Prior and noise sizes are validated; equal noises give ratio 1.

        For equal true and assumed noise the mean-square error equals the
        nominal posterior covariance, so the ratio is 1 to rounding (1e-9).
        """
        model = _model()
        x = [0.0]
        noise = ScaledIdentityCovariance(2, 0.01)
        with self.assertRaisesRegex(ValueError, "prior_sd must be positive"):
            interval_calibration(model, x, noise, noise, [0.5, 0.5])
        with self.assertRaisesRegex(ValueError, "prior_sd must be positive"):
            interval_calibration(model, x, noise, noise, [0.0])
        with self.assertRaisesRegex(ValueError, "noise dimensions"):
            interval_calibration(
                model, x, ScaledIdentityCovariance(3, 0.01), noise, [0.5]
            )
        with self.assertRaisesRegex(ValueError, "noise dimensions"):
            interval_calibration(
                model, x, noise, DiagonalCovariance([0.01, 0.01, 0.01]), [0.5]
            )
        result = interval_calibration(model, x, noise, noise, [0.5])
        self.assertAlmostEqual(result.ratio[0], 1.0, delta=1e-9)


if __name__ == "__main__":
    unittest.main()
