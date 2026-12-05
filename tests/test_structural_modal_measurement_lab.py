"""Regression tests of the structural modal measurement laboratory.

The lab (``examples/structural_modal_measurement_lab.py``) identifies a
synthetic two-mass chain from accelerometer records and updates its stiffness.
The tests import the lab without running ``main`` and use these oracles:

- ``FX-16-LAB-BASELINES``: the natural frequencies of the unit chain
  (3 -+ sqrt 5) / 2 under a square root, recomputed here at relative 1e-12,
  the stored values to half a unit of their last digit, and the first-order
  frequency uncertainty 0.002394 and 0.006267 rad/s, with the Monte Carlo of
  the lab judged within four standard errors;
- ``FX-10-PSD-WHITE``: the one-sided density ``2 sigma^2 / fs`` of white
  noise (0.0018 for 0.3 and 100 Hz) and the Parseval power;
- closed forms recomputed here: the accelerance at resonance of an isolated
  mode, the real-part variance of the H1 estimate, the mass-loading shift of
  an eigenvalue and the mirror symmetry of a symmetric chain;
- recovery checks against the synthetic truth in standard errors, and seeded
  Monte Carlo studies judged by their standard error, never by a pinned
  value. Every case is synthetic.

References:
    [REF-JCGM-100-2008], [REF-WELCH-1967], [REF-BECK-KATAFYGIOTIS-1998].

"""

from __future__ import annotations

import importlib.util
import json
import math
import random
import sys
import unittest
from pathlib import Path
from types import ModuleType
from typing import Any

from uncertis.inverse import ModalStructure, ModalUpdatingProblem
from uncertis.inverse.identification.modal import generalized_eigen
from uncertis.measurement import TwoDofChain, welch_psd

ROOT = Path(__file__).resolve().parents[1]
LAB_PATH = ROOT / "examples" / "structural_modal_measurement_lab.py"
FIXTURES = ROOT / "docs" / "research" / "measurement-roadmap" / "data" / "fixtures.json"
_ALL: dict[str, dict[str, Any]] = {
    f["id"]: f for f in json.loads(FIXTURES.read_text(encoding="utf-8"))["fixtures"]
}
RTOL = 1e-12


def fixture(fixture_id: str) -> dict[str, Any]:
    """Return one fixture record by its ID.

    Args:
        fixture_id: Identifier such as ``"FX-16-LAB-BASELINES"``.

    Returns:
        The fixture dictionary.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return _ALL[fixture_id]


def half_unit(value: float) -> float:
    """Return half a unit in the last digit of a stored decimal.

    Args:
        value: The stored number as parsed from the fixture file.

    Returns:
        ``0.5 * 10**(-decimals)`` from the shortest repr of ``value``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    text = repr(float(value)).lower()
    mantissa, _, exponent = text.partition("e")
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    if mantissa.endswith(".0"):
        decimals = 0
    return 0.5 * 10.0 ** (-decimals + (int(exponent) if exponent else 0))


def load_lab() -> ModuleType:
    """Import the lab script as a module without running ``main``.

    Returns:
        The imported module.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    name = "_structural_modal_measurement_lab_under_test"
    spec = importlib.util.spec_from_file_location(name, LAB_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


lab = load_lab()


class StoredValueMixin(unittest.TestCase):
    """Assertion against a stored decimal."""

    def assertStored(self, actual: float, stored: float, extra: float = 0.0) -> None:
        """Assert ``actual`` equals ``stored`` to half its last digit.

        Args:
            actual: Computed value.
            stored: Value from the fixture.
            extra: Additional absolute allowance.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - stored), half_unit(stored) + extra, msg=f"{actual} vs {stored}"
        )


class BaselineTests(StoredValueMixin):
    """Fixture FX-16-LAB-BASELINES: the unit chain."""

    def test_fx_16_lab_baselines_closed_form_frequencies(self) -> None:
        """The frequencies sqrt((3 -+ sqrt 5) / 2) at 1e-12 and as stored."""
        out = fixture("FX-16-LAB-BASELINES")["outputs"]
        expected = tuple(math.sqrt((3.0 - s * math.sqrt(5.0)) / 2.0) for s in (1, -1))
        got = lab.closed_form_omega()
        for g, e in zip(got, expected, strict=True):
            self.assertLessEqual(abs(g - e), RTOL * e)
        for g, stored in zip(got, out["omega"], strict=True):
            self.assertStored(g, stored)
        self.assertLessEqual(
            abs(got[1] / got[0] - out["omega_ratio"]), half_unit(out["omega_ratio"])
        )

    def test_fx_16_lab_baselines_library_eigen_solver(self) -> None:
        """The generalized eigen-solver reproduces the eigenvalues at 1e-12."""
        structure = ModalStructure.spring_mass_chain((1.0, 1.0), (1.0, 1.0))
        values = structure.modes((1.0, 1.0)).eigenvalues
        for v, s in zip(values, (-1.0, 1.0), strict=True):
            expected = (3.0 + s * math.sqrt(5.0)) / 2.0
            self.assertLessEqual(abs(v - expected), RTOL * expected)

    def test_fx_16_lab_baselines_shape_convention(self) -> None:
        """Library and chain shapes agree with the sign convention, at 1e-12."""
        structure = ModalStructure.spring_mass_chain((1.0, 1.0), (1.0, 1.0))
        solution = structure.modes((1.0, 1.0))
        for j, shape in enumerate(TwoDofChain().modes().shapes):
            got = solution.shape(j)
            self.assertGreater(max(got, key=abs), 0.0)
            for a, b in zip(got, shape, strict=True):
                self.assertLessEqual(abs(a - b), 1e-12)
        values, matrix = generalized_eigen(
            ((2.0, -1.0), (-1.0, 1.0)), ((1.0, 0.0), (0.0, 1.0))
        )
        norm = math.fsum(matrix[i][0] ** 2 for i in range(2))
        self.assertLessEqual(abs(norm - 1.0), 1e-12)
        self.assertLessEqual(abs(values[0] - (3.0 - math.sqrt(5.0)) / 2.0), 1e-12)

    def test_fx_16_lab_baselines_first_order_uncertainty(self) -> None:
        """First-order u(omega) as stored; Monte Carlo within four standard errors."""
        out = fixture("FX-16-LAB-BASELINES")["outputs"]
        check = lab.baseline_check(random.Random(2085))
        for m in range(2):
            self.assertStored(check.u_first_order[m], out["u_omega_first_order"][m])
            gap = abs(check.u_monte_carlo[m] - check.u_first_order[m])
            self.assertLess(gap, 4.0 * check.u_standard_error[m])
        self.assertLessEqual(check.max_relative_difference, 1e-12)

    def test_first_order_uncertainty_by_formula(self) -> None:
        """u(omega) = sqrt(sum (phi^T dK phi)^2 u(k)^2) / (2 omega), recomputed."""
        chain = TwoDofChain()
        modes = chain.modes()
        got = chain.omega_uncertainty(0.01, 0.01)
        for j in range(2):
            p1, p2 = modes.shapes[j]
            var = (p1 * p1 * 0.01) ** 2 + ((p1 - p2) ** 2 * 0.01) ** 2
            expected = math.sqrt(var) / (2.0 * modes.omega[j])
            self.assertLessEqual(abs(got[j] - expected), RTOL * expected)


class SpectrumTests(unittest.TestCase):
    """Normalization of the spectra and the closed forms of the FRF model."""

    def test_fx_10_psd_white_density_formula(self) -> None:
        """The one-sided density of white noise is 2 sigma^2 / fs (0.0018)."""
        out = fixture("FX-10-PSD-WHITE")
        sigma = out["inputs"]["sigma"]
        fs = out["inputs"]["fs_Hz"]
        got = lab.noise_density(sigma, fs)
        self.assertLessEqual(
            abs(got - out["outputs"]["psd_level_expected_units2_per_Hz"]), 1e-12
        )
        self.assertLessEqual(abs(got - 2.0 * sigma * sigma / fs), RTOL * got)

    def test_fx_10_psd_white_welch_on_the_lab_noise(self) -> None:
        """The Welch density of the lab noise is within four standard errors."""
        check = lab.psd_check(random.Random(7))
        self.assertLess(
            abs(check.estimated - check.expected), 4.0 * check.standard_error
        )
        self.assertLess(abs(check.power - check.variance), 0.03 * check.variance)

    def test_fx_10_psd_white_parseval(self) -> None:
        """The integral of the Welch density equals the mean square exactly."""
        rng = random.Random(3)
        record = [rng.gauss(0.0, 0.3) for _ in range(4096)]
        density = welch_psd(record, 100.0, segment_length=1024)
        mean_square = math.fsum(v * v for v in record) / len(record)
        self.assertLessEqual(abs(density.power - mean_square), 1e-12)

    def test_accelerance_at_resonance_of_an_isolated_mode(self) -> None:
        """A single mode gives i phi_i phi_d / (2 zeta) at its frequency."""
        phi = ((0.6, 0.8),)
        omega = (30.0,)
        zeta = (0.02,)
        value = lab.accelerance(phi, omega, zeta, 0, 1, 30.0)
        expected = 1j * 0.6 * 0.8 / (2.0 * 0.02)
        self.assertLessEqual(abs(value - expected), RTOL * abs(expected))
        self.assertLessEqual(
            abs(lab.peak_accelerance(0.8, 0.02) - 0.8 * 0.8 / 0.04), RTOL * 16.0
        )

    def test_accelerance_tends_to_the_inverse_mass(self) -> None:
        """At high frequency the modal sum tends to M^-1 (feedthrough)."""
        structure = lab.chain(sensors=True)
        solution = structure.modes((1.0, 1.0))
        omega = [math.sqrt(v) for v in solution.eigenvalues]
        shapes = [solution.shape(j) for j in range(2)]
        value = lab.accelerance(shapes, omega, lab.ZETA, 1, 1, 1.0e6)
        expected = 1.0 / (lab.STRUCTURE_MASS + lab.SENSOR_MASS)
        self.assertLess(abs(value.real - expected), 1e-6 * expected)

    def test_h1_component_standard_deviation_by_regression(self) -> None:
        """Given the force spectrum, Re(H1 - H) has variance S_nn / (2 K S_ff)."""
        rng = random.Random(11)
        segments, trials = 4, 6000
        h_true = 0.7 - 0.2j
        squares = []
        for _ in range(trials):
            num = 0j
            den = 0.0
            for _ in range(segments):
                x = complex(rng.gauss(0, 1), rng.gauss(0, 1))
                noise = complex(rng.gauss(0, 0.5), rng.gauss(0, 0.5))
                num += x.conjugate() * (h_true * x + noise)
                den += abs(x) ** 2
            # complex variances: E|noise|^2 = 0.5; the realized density of the
            # force is the mean of |x|^2 over the segments
            predicted = lab.frf_component_sd(0.5, den / segments, segments)
            squares.append(((num / den - h_true).real / predicted) ** 2)
        mean_square = math.fsum(squares) / trials
        self.assertLess(abs(mean_square - 1.0), 4.0 * math.sqrt(2.0 / trials))

    def test_force_gain_scale_factor(self) -> None:
        """The shape norm scales as (1 + e)^(-1/2), recomputed."""
        self.assertLessEqual(abs(lab.force_gain_scale(0.015) - 1.015**-0.5), RTOL)
        self.assertEqual(lab.force_gain_scale(0.0), 1.0)


class MassAndMirrorTests(unittest.TestCase):
    """Mass loading and mirror symmetry in closed form."""

    def test_mass_loading_first_order_shift(self) -> None:
        """The shift of an eigenvalue is -lambda sum phi^2 m, within second order."""
        bare = lab.chain(sensors=False)
        loaded = lab.chain(sensors=True)
        theta = lab.THETA_TRUE
        shift = lab.mass_loading_shift(bare, theta, (lab.SENSOR_MASS,) * 2)
        lam0 = bare.modes(theta).eigenvalues
        phi = [bare.modes(theta).shape(j) for j in range(2)]
        for j in range(2):
            expected = -lam0[j] * (phi[j][0] ** 2 + phi[j][1] ** 2) * lab.SENSOR_MASS
            self.assertLessEqual(abs(shift[j] - expected), RTOL * abs(expected))
            exact = loaded.modes(theta).eigenvalues[j] - lam0[j]
            self.assertLess(abs(shift[j] - exact), 2.0 * lab.SENSOR_MASS * abs(exact))

    def test_single_mass_eigenvalue_is_exact_for_one_dof(self) -> None:
        """One degree of freedom: lambda = k / (m + dm), first order -lambda dm."""
        structure = ModalStructure.spring_mass_chain((1.0,), (100.0,))
        shift = lab.mass_loading_shift(structure, (1.0,), (0.01,))
        exact = 100.0 / 1.01 - 100.0
        self.assertLess(abs(shift[0] - exact), 2e-2 * abs(exact))
        self.assertLessEqual(abs(shift[0] - (-100.0 * 0.01)), RTOL * 1.0)

    def test_mirror_symmetry_of_the_frequencies(self) -> None:
        """Swapping the wall springs leaves both frequencies equal at 1e-12."""
        structure = ModalStructure.spring_mass_chain(
            (1.04, 1.04), (4000.0,) * 3, grounded="both", updated=(0, 2)
        )
        theta = lab.MIRROR_THETA
        a = structure.modes(theta).eigenvalues
        b = structure.modes(lab.mirror_pair(theta)).eigenvalues
        for x, y in zip(a, b, strict=True):
            self.assertLessEqual(abs(x - y), RTOL * x)
        s1 = structure.modes(theta).shape(0)
        s2 = structure.modes(lab.mirror_pair(theta)).shape(0)
        self.assertGreater(abs(s1[0] - s2[0]), 1e-3)


class IdentificationTests(unittest.TestCase):
    """Recovery of the synthetic truth through the whole chain."""

    @classmethod
    def setUpClass(cls) -> None:
        """Run the analysis once."""
        cls.results = lab.run_analysis()

    def test_design_chooses_the_driven_mass_and_shows_the_ridge(self) -> None:
        """Mass 2 drives the weaker mode better; mode 1 alone leaves a ridge."""
        design = self.results.design
        self.assertEqual(design.excitation, 1)
        self.assertGreater(min(design.peaks[1]), min(design.peaks[0]))
        rows = {r.label: r for r in design.rows}
        self.assertGreater(rows["mode 1 frequency only"].worst_ratio, 0.95)
        self.assertLess(rows["both frequencies"].worst_ratio, 0.2)
        both = rows["both frequencies"].sd_theta
        shapes = rows["both frequencies and shapes"].sd_theta
        self.assertTrue(all(s <= b for s, b in zip(shapes, both, strict=True)))

    def test_modal_fits_converge_and_noise_is_declared_correctly(self) -> None:
        """chi-square per dof near one for the declared sensor noise."""
        fits = [f for subs in self.results.acquisition.fits for f in subs]
        self.assertEqual(len(fits), lab.MOUNTINGS * lab.SUBRECORDS)
        self.assertTrue(all(f.converged for f in fits))
        mean = math.fsum(f.chi2_per_dof for f in fits) / len(fits)
        self.assertLess(abs(mean - 1.0), 0.1)

    def test_identified_frequencies_follow_the_mounting_effect(self) -> None:
        """Grand means agree with the truth at the mean mounting within 4 u."""
        acq = self.results.acquisition
        mean_effect = math.fsum(acq.mountings) / len(acq.mountings)
        theta = [t * (1.0 + mean_effect) for t in lab.THETA_TRUE]
        truth = lab.chain(sensors=True).modes(theta).frequencies_hz
        for m in range(2):
            comp = acq.components[f"f{m + 1}"]
            # the effect is random per mounting; the mean over mountings is
            # exact for the mean effect up to the second-order term
            self.assertLess(abs(comp.mean - truth[m]), 0.3 * comp.u_mean)
            self.assertLess(comp.p_value, 0.01)
            self.assertLess(comp.within_sd, 0.1 * comp.between_sd)

    def test_shape_scale_carries_the_force_gain_error(self) -> None:
        """The norm equals the truth times (1 + e)^(-1/2) within 0.3 %."""
        acq = self.results.acquisition
        truth = lab.chain(sensors=True).modes(lab.THETA_TRUE)
        for m in range(2):
            expected = math.hypot(*truth.shape(m)) * acq.gain_scale_expected
            got = acq.components[f"s{m + 1}"].mean
            self.assertLess(abs(got - expected) / expected, 0.003)

    def test_shape_angle_matches_the_truth(self) -> None:
        """The identified shape angle is within 4 standard errors of the truth."""
        acq = self.results.acquisition
        truth = lab.chain(sensors=True).modes(lab.THETA_TRUE)
        for m in range(2):
            phi = truth.shape(m)
            angle = math.atan2(phi[1], phi[0])
            comp = acq.components[f"alpha{m + 1}"]
            self.assertLess(abs(comp.mean - angle), 4.0 * max(comp.u_mean, 1e-4))

    def test_update_recovers_the_stiffness(self) -> None:
        """With the sensor mass the truth is within 3 posterior sd, both data sets."""
        for result in (self.results.full, self.results.frequencies_only):
            self.assertTrue(result.converged)
            for z in result.z_truth:
                self.assertLess(abs(z), 3.0)
        for full, freq in zip(
            self.results.full.sd, self.results.frequencies_only.sd, strict=True
        ):
            self.assertLess(full, freq)

    def test_ignoring_the_sensor_mass_is_biased_and_the_formula_predicts_it(
        self,
    ) -> None:
        """The bias is over 10 posterior sd and the first-order formula is close."""
        bad = self.results.ignored_mass
        self.assertTrue(all(abs(z) > 10.0 for z in bad.z_truth))
        observed = [bad.theta[q] - self.results.full.theta[q] for q in range(2)]
        for q in range(2):
            self.assertLess(observed[q], 0.0)
            gap = abs(observed[q] - self.results.bias_first_order[q])
            self.assertLess(gap, 0.1 * abs(observed[q]))

    def test_held_out_condition(self) -> None:
        """The model with sensor mass predicts the loaded structure; the other fails."""
        good = self.results.held_correct
        bad = self.results.held_ignored
        self.assertTrue(all(abs(z) < 3.0 for z in good.z))
        self.assertGreater(max(abs(z) for z in bad.z), 3.0)

    def test_prediction_uncertainty_against_monte_carlo(self) -> None:
        """First-order u of the held-out prediction within 4 MCSE of sampling."""
        result = self.results.full
        fit = result.fit
        cov = fit.covariance_u
        assert cov is not None
        structure = lab.chain(sensors=True, added=lab.ADDED_MASS)
        rng = random.Random(5)
        draws = 3000
        # Cholesky of the 2 x 2 covariance
        l11 = math.sqrt(cov[0][0])
        l21 = cov[1][0] / l11
        l22 = math.sqrt(cov[1][1] - l21 * l21)
        freqs: list[list[float]] = [[], []]
        for _ in range(draws):
            z1, z2 = rng.gauss(0, 1), rng.gauss(0, 1)
            u = (
                fit.u_map[0] + l11 * z1,
                fit.u_map[1] + l21 * z1 + l22 * z2,
            )
            f = structure.modes((math.exp(u[0]), math.exp(u[1]))).frequencies_hz
            freqs[0].append(f[0])
            freqs[1].append(f[1])
        for j in range(2):
            mean = math.fsum(freqs[j]) / draws
            sd = math.sqrt(math.fsum((v - mean) ** 2 for v in freqs[j]) / (draws - 1))
            predicted = self.results.held_correct.u_predicted[j]
            self.assertLess(abs(sd - predicted), 4.0 * sd / math.sqrt(2.0 * draws))

    def test_coverage_over_seeds_within_monte_carlo_error(self) -> None:
        """The 95 % intervals cover within four binomial standard errors."""
        cov = self.results.coverage
        for p in cov.covered:
            self.assertLess(abs(p - 0.95), 4.0 * cov.standard_error)

    def test_mirror_ambiguity_and_its_resolution_by_shapes(self) -> None:
        """Frequencies alone give two equal solutions; shapes pick the true one."""
        mir = self.results.mirror
        self.assertLessEqual(mir.frequency_difference, 1e-12)
        self.assertLess(abs(mir.gap_frequencies), 1e-4)
        self.assertLess(abs(mir.weight_frequencies - 0.5), 1e-4)
        a, b = mir.theta_frequencies, mir.theta_frequencies_mirror
        self.assertLess(abs(a[0] - b[1]), 1e-4)
        self.assertLess(abs(a[1] - b[0]), 1e-4)
        self.assertLess(mir.gap_shapes, -100.0)
        self.assertGreater(mir.weight_shapes, 1.0 - 1e-9)
        for t, truth in zip(mir.theta_shapes, mir.truth, strict=True):
            self.assertLess(abs(t - truth), 0.02)

    def test_problem_is_the_library_modal_updating_problem(self) -> None:
        """The update uses the library problem with the lab's lognormal prior."""
        self.assertIsInstance(self.results.full.fit.problem, ModalUpdatingProblem)
        self.assertEqual(self.results.full.fit.problem.dimension, 2)


if __name__ == "__main__":
    unittest.main()
