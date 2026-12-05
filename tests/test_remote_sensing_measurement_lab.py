"""Regression tests of the remote sensing measurement laboratory.

The lab (``examples/remote_sensing_measurement_lab.py``) propagates a
synthetic two-channel radiance grid with common, structured and independent
errors to an area mean. The tests import the lab without running ``main`` and
use these oracles:

- ``FX-16-LAB25-BASELINES``: the mean of ten pixels with common 0.10,
  exponentially correlated 0.20 (length 2) and independent 0.30 errors,
  ``u = 0.1795`` and ``0.11832`` for independent pixels (stored values to
  half a unit of their last digit, formulas recomputed at relative 1e-12),
  with the vector GUM at 1e-12 and the Monte Carlo of the lab within four
  standard errors;
- ``FX-09-INTERP-COV``: the variance 0.158125 of a linearly interpolated value
  from correlated samples with a shared term 0.04, and 0.095625 without
  correlation and shared term, through the library and through the
  processing operator of the lab;
- closed forms recomputed here: the inverse Planck law, the split-window
  quantity, the true area mean of the scene (``T`` plus a constant), the
  first-order sandwich by central differences, the component budget and the
  effective number of pixels;
- seeded Monte Carlo and coverage studies judged by their standard error,
  never by a pinned value. Every case is synthetic.

References:
    [REF-JCGM-100-2008], [REF-JCGM-101-2008], [REF-MITTAZ-2019].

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

from uncertis.measurement import interpolate_with_covariance, pixel_covariance
from uncertis.numerics.linalg import cholesky, symmetric_eigen
from uncertis.uq import propagate_gum

ROOT = Path(__file__).resolve().parents[1]
LAB_PATH = ROOT / "examples" / "remote_sensing_measurement_lab.py"
FIXTURES = ROOT / "docs" / "research" / "measurement-roadmap" / "data" / "fixtures.json"
_ALL: dict[str, dict[str, Any]] = {
    f["id"]: f for f in json.loads(FIXTURES.read_text(encoding="utf-8"))["fixtures"]
}
RTOL = 1e-12


def fixture(fixture_id: str) -> dict[str, Any]:
    """Return one fixture record by its ID.

    Args:
        fixture_id: Identifier such as ``"FX-16-LAB25-BASELINES"``.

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
    name = "_remote_sensing_measurement_lab_under_test"
    spec = importlib.util.spec_from_file_location(name, LAB_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


lab = load_lab()
N = lab.ROWS * lab.COLS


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


def valid_flags(*invalid: tuple[int, int]) -> list[bool]:
    """Return row-by-row valid flags with the given pixels invalid.

    Args:
        *invalid: ``(row, column)`` pairs.

    Returns:
        One flag per pixel of the lab grid.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    flags = [True] * N
    for r, c in invalid:
        flags[r * lab.COLS + c] = False
    return flags


class SharedRun(StoredValueMixin):
    """Base class that runs the lab once for all tests of a group."""

    results: Any

    @classmethod
    def setUpClass(cls) -> None:
        """Run the laboratory with a reduced Monte Carlo size."""
        cls.results = run_once()


_RESULTS: Any = None


def run_once() -> Any:
    """Return the shared reduced lab run.

    Returns:
        The lab results with 4000 draws and 600 coverage realizations.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    global _RESULTS
    if _RESULTS is None:
        _RESULTS = lab.run_analysis(draws=4000, coverage_runs=600)
    return _RESULTS


class BaselineTests(SharedRun):
    """Fixture FX-16-LAB25-BASELINES: the mean of ten pixels."""

    def test_fx_16_lab25_pixel_mean_stored_and_formula(self) -> None:
        """The values 0.1795 and 0.11832 as stored; formulas recomputed at 1e-12."""
        out = fixture("FX-16-LAB25-BASELINES")["outputs"]
        b = self.results.baseline
        self.assertStored(b.u_closed_form, out["u_area_mean"])
        self.assertStored(b.u_independent, out["u_area_mean_if_independent"])
        n = 10
        mean_r = (
            math.fsum(math.exp(-abs(i - j) / 2.0) for i in range(n) for j in range(n))
            / n**2
        )
        expected = math.sqrt(0.1**2 + 0.2**2 * mean_r + 0.3**2 / n)
        self.assertLessEqual(abs(b.u_closed_form - expected), RTOL * expected)
        independent = math.sqrt(0.14 / n)
        self.assertLessEqual(abs(b.u_independent - independent), RTOL * independent)

    def test_fx_16_lab25_vector_gum_matches_closed_form(self) -> None:
        """The vector GUM of the mean reproduces the closed form at 1e-12."""
        b = self.results.baseline
        self.assertLessEqual(abs(b.u_gum - b.u_closed_form), RTOL * b.u_closed_form)

    def test_fx_16_lab25_monte_carlo_within_four_standard_errors(self) -> None:
        """The Monte Carlo of the lab, and the stored 0.17973, agree with 0.1795."""
        out = fixture("FX-16-LAB25-BASELINES")["outputs"]
        b = self.results.baseline
        self.assertLess(
            abs(b.u_monte_carlo - b.u_closed_form), 4.0 * b.u_standard_error
        )
        self.assertLess(
            abs(out["u_area_mean_MC"] - b.u_closed_form),
            4.0 * b.u_closed_form / math.sqrt(2.0 * 400_000),
            msg="stored Monte Carlo value is within 4 standard errors of 400000 draws",
        )

    def test_one_row_grid_covariance_is_the_library_covariance(self) -> None:
        """The grid covariance of one row reproduces ``pixel_covariance``."""
        self.assertLessEqual(self.results.baseline.covariance_difference, 1e-15)
        ref = pixel_covariance(10, 0.1, 0.2, 2.0, 0.3)
        one_row = lab.grid_covariance(
            1, 10, u_cal=(0.1, 0.0), u_structured=(0.2, 0.0), u_noise=(0.3, 0.0)
        )
        for i in range(10):
            for j in range(10):
                self.assertLessEqual(abs(one_row[i][j] - ref[i][j]), 1e-15)


class InterpolationTests(SharedRun):
    """Fixture FX-09-INTERP-COV: interpolation with a shared term."""

    def test_fx_09_interp_cov_stored_values(self) -> None:
        """0.158125, shared 0.04 and 0.095625 as stored and by formula."""
        out = fixture("FX-09-INTERP-COV")["outputs"]
        i = self.results.interpolation
        self.assertStored(i.variance, out["variance_interpolated"])
        self.assertStored(i.shared_part, out["shared_part"])
        self.assertStored(
            i.variance_independent, out["variance_if_independent_and_no_shared"]
        )
        w = 0.25
        expected = (
            (1 - w) ** 2 * 0.16 + w**2 * 0.09 + 2 * w * (1 - w) * 0.5 * 0.4 * 0.3 + 0.04
        )
        self.assertLessEqual(abs(i.variance - expected), RTOL * expected)

    def test_fx_09_interp_cov_monte_carlo(self) -> None:
        """The Monte Carlo variance is within four standard errors."""
        i = self.results.interpolation
        self.assertLess(
            abs(i.variance_monte_carlo - i.variance), 4.0 * i.standard_error
        )

    def test_fx_09_interp_cov_through_the_operator(self) -> None:
        """The processing operator gives 0.158125 on a two-pixel grid."""
        op = lab.interpolation_operator(1, 2, [True, True], (0.25,), name="two")
        cov = [
            [0.16 + 0.04, 0.06 + 0.04, 0.0, 0.0],
            [0.06 + 0.04, 0.09 + 0.04, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
        got = lab.operator_covariance(op, cov)
        self.assertLessEqual(abs(got[0][0] - 0.158125), RTOL * 0.158125)
        self.assertEqual([w for _, w in op.pixels[0]], [0.75, 0.25])


class CovarianceTests(unittest.TestCase):
    """The covariance of the radiance grid."""

    def test_symmetric_positive_definite(self) -> None:
        """Symmetric, positive definite (Cholesky and smallest eigenvalue)."""
        cov = lab.grid_covariance(lab.ROWS, lab.COLS)
        for i in range(2 * N):
            for j in range(2 * N):
                self.assertEqual(cov[i][j], cov[j][i])
        cholesky(cov)
        values = symmetric_eigen(cov)[0]
        self.assertGreater(min(values), 0.0)

    def test_parts_add_up(self) -> None:
        """The three source matrices add to the full covariance."""
        full = lab.grid_covariance(lab.ROWS, lab.COLS)
        parts = [
            lab.grid_covariance(lab.ROWS, lab.COLS, parts=(name,)) for name in lab.PARTS
        ]
        for i in range(2 * N):
            for j in range(2 * N):
                self.assertLessEqual(
                    abs(sum(p[i][j] for p in parts) - full[i][j]), 1e-15
                )

    def test_entries_by_formula(self) -> None:
        """Entries recomputed from the definition at 1e-12."""
        cov = lab.grid_covariance(lab.ROWS, lab.COLS)
        # same pixel, same channel: all three terms
        want = lab.U_CAL[0] ** 2 + lab.U_STR[0] ** 2 + lab.U_NOISE[0] ** 2
        self.assertLessEqual(abs(cov[0][0] - want), RTOL * want)
        # same pixel, different channels: no noise term
        want = (
            lab.RHO_CAL * lab.U_CAL[0] * lab.U_CAL[1]
            + lab.RHO_STR * lab.U_STR[0] * lab.U_STR[1]
        )
        self.assertLessEqual(abs(cov[0][N] - want), RTOL * want)
        # pixels (0, 0) and (1, 2): distance sqrt 5, channel 2
        d = math.sqrt(5.0)
        want = lab.U_CAL[1] ** 2 + lab.U_STR[1] ** 2 * math.exp(-d / lab.LENGTH)
        j = 1 * lab.COLS + 2
        self.assertLessEqual(abs(cov[N][N + j] - want), RTOL * want)

    def test_draws_have_the_declared_covariance(self) -> None:
        """Sample variances of 4000 draws are within 4 standard errors."""
        cov = lab.grid_covariance(lab.ROWS, lab.COLS)
        draws = lab.draw_errors(cholesky(cov), random.Random(7), 4000)
        again = lab.draw_errors(cholesky(cov), random.Random(7), 3)
        self.assertEqual(draws[:3], again)
        for index in (0, 7, N + 3):
            values = [d[index] for d in draws]
            var = math.fsum(v * v for v in values) / len(values)
            se = cov[index][index] * math.sqrt(2.0 / len(values))
            self.assertLess(abs(var - cov[index][index]), 4.0 * se)

    def test_unsupported_inputs_raise(self) -> None:
        """Bad sizes, signs, correlations, lengths and part names are refused."""
        with self.assertRaises(ValueError):
            lab.grid_covariance(0, 3)
        with self.assertRaises(ValueError):
            lab.grid_covariance(True, 3)
        with self.assertRaises(ValueError):
            lab.grid_covariance(2, 2, u_cal=(-0.1, 0.1))
        with self.assertRaises(ValueError):
            lab.grid_covariance(2, 2, u_noise=(0.1,))
        with self.assertRaises(ValueError):
            lab.grid_covariance(2, 2, rho_cal=1.5)
        with self.assertRaises(ValueError):
            lab.grid_covariance(2, 2, length=0.0)
        with self.assertRaises(ValueError):
            lab.grid_covariance(2, 2, parts=("calibration", "drift"))


class DerivedQuantityTests(unittest.TestCase):
    """Inverse Planck law, the split-window quantity and the sensitivities."""

    def test_planck_round_trip(self) -> None:
        """Brightness temperature inverts the Planck radiance at 1e-12."""
        for nu in lab.NU:
            for t in (250.0, 288.0, 300.0):
                got = lab.brightness_temperature(lab.planck_radiance(t, nu), nu)
                self.assertLessEqual(abs(got - t), RTOL * t)

    def test_planck_by_formula(self) -> None:
        """The radiance equals ``c1 nu^3 / (exp(c2 nu / T) - 1)`` at 1e-12."""
        nu, t = 900.0, 290.0
        expected = lab.C1 * nu**3 / (math.exp(lab.C2 * nu / t) - 1.0)
        self.assertLessEqual(
            abs(lab.planck_radiance(t, nu) - expected), RTOL * expected
        )

    def test_split_window_formula(self) -> None:
        """``S = T1 + A (T1 - T2)`` at 1e-12."""
        got = lab.split_window(290.0, 289.2)
        want = 290.0 + lab.SPLIT_COEFFICIENT * 0.8
        self.assertLessEqual(abs(got - want), RTOL * want)

    def test_true_area_mean_is_temperature_plus_constant(self) -> None:
        """True split-window mean equals mean T plus A times the channel offset."""
        op = lab.selection_operator(lab.ROWS, lab.COLS, [True] * N)
        model = lab.area_mean_model(N)
        got = model(lab.apply_operator(op, lab.true_radiances()))
        mean_t = (
            math.fsum(
                lab.scene_temperature(r, c)
                for r in range(lab.ROWS)
                for c in range(lab.COLS)
            )
            / N
        )
        want = mean_t + lab.SPLIT_COEFFICIENT * lab.CHANNEL_OFFSET
        self.assertLessEqual(abs(got - want), 1e-9)

    def test_gum_sandwich_by_central_differences(self) -> None:
        """Right and independent uncertainties recomputed from finite differences."""
        x = lab.true_radiances()
        cov = lab.grid_covariance(lab.ROWS, lab.COLS)
        model = lab.area_mean_model(N)
        grad = []
        for i in range(2 * N):
            h = 1e-4 * x[i]
            up, down = list(x), list(x)
            up[i] += h
            down[i] -= h
            grad.append((model(up) - model(down)) / (2.0 * h))
        right = math.sqrt(
            math.fsum(
                grad[i] * cov[i][j] * grad[j]
                for i in range(2 * N)
                for j in range(2 * N)
            )
        )
        wrong = math.sqrt(math.fsum(grad[i] ** 2 * cov[i][i] for i in range(2 * N)))
        got = propagate_gum(model, x, cov)
        diag = [
            [cov[i][j] if i == j else 0.0 for j in range(2 * N)] for i in range(2 * N)
        ]
        got_wrong = propagate_gum(model, x, diag)
        self.assertLess(abs(got.standard_uncertainties[0] - right) / right, 1e-6)
        self.assertLess(abs(got_wrong.standard_uncertainties[0] - wrong) / wrong, 1e-6)

    def test_linear_mean_of_radiance_is_the_quadratic_form(self) -> None:
        """For the mean of channel-1 radiances the GUM is ``w^T Sigma w`` at 1e-12."""
        cov = lab.grid_covariance(lab.ROWS, lab.COLS)
        got = propagate_gum(
            lambda x: sum(x[:N]) / N, lab.true_radiances(), cov
        ).standard_uncertainties[0]
        want = math.sqrt(math.fsum(cov[i][j] for i in range(N) for j in range(N))) / N
        self.assertLessEqual(abs(got - want), RTOL * want)

    def test_unsupported_inputs_raise(self) -> None:
        """Non-positive temperature, wavenumber and pixel count are refused."""
        with self.assertRaises(ValueError):
            lab.planck_radiance(0.0, 900.0)
        with self.assertRaises(ValueError):
            lab.planck_radiance(290.0, -1.0)
        with self.assertRaises(ValueError):
            lab.area_mean_model(0)


class OperatorTests(unittest.TestCase):
    """Selection, fill and resample operators."""

    def test_weights_sum_to_one(self) -> None:
        """Every processed pixel is a weighted mean (weights sum to 1)."""
        valid = valid_flags((1, 2), (2, 1), (0, 3))
        fill = lab.interpolation_operator(
            lab.ROWS, lab.COLS, valid, tuple(map(float, range(lab.COLS))), name="f"
        )
        resample = lab.interpolation_operator(
            lab.ROWS,
            lab.COLS,
            valid,
            tuple(c + 0.5 for c in range(lab.COLS - 1)),
            name="r",
        )
        for op in (fill, resample):
            for pixel in op.pixels:
                self.assertLessEqual(abs(math.fsum(w for _, w in pixel) - 1.0), RTOL)

    def test_fill_keeps_valid_pixels_and_averages_a_hole(self) -> None:
        """Valid pixels pass unchanged; a one-pixel hole is the neighbour mean."""
        valid = valid_flags((1, 2))
        fill = lab.interpolation_operator(
            lab.ROWS, lab.COLS, valid, tuple(map(float, range(lab.COLS))), name="f"
        )
        self.assertEqual(fill.pixels[0], ((0, 1.0),))
        hole = fill.pixels[1 * lab.COLS + 2]
        self.assertEqual(
            sorted(hole), [(1 * lab.COLS + 1, 0.5), (1 * lab.COLS + 3, 0.5)]
        )

    def test_operator_covariance_matches_library_interpolation(self) -> None:
        """``P Sigma P^T`` equals the library ``A Sigma A^T`` for one channel row."""
        cols = 5
        cov = lab.grid_covariance(1, cols)
        valid = [True, True, False, True, True]
        targets = (0.5, 1.5, 2.0, 3.5)
        op = lab.interpolation_operator(1, cols, valid, targets, name="x")
        got = lab.operator_covariance(op, cov)
        times = [0.0, 1.0, 3.0, 4.0]
        block = [[cov[p][q] for q in (0, 1, 3, 4)] for p in (0, 1, 3, 4)]
        lib = interpolate_with_covariance(
            times, (0.0,) * 4, block, targets, max_gap=2.0
        )
        m = len(targets)
        for a in range(m):
            for b in range(m):
                self.assertLessEqual(
                    abs(got[a][b] - lib.covariance[a][b]), RTOL * lib.covariance[a][b]
                )

    def test_common_term_passes_through_unchanged(self) -> None:
        """With calibration error alone every processed entry is ``u_cal^2``."""
        cov = lab.grid_covariance(lab.ROWS, lab.COLS, parts=("calibration",))
        valid = valid_flags((1, 2), (2, 1))
        op = lab.interpolation_operator(
            lab.ROWS,
            lab.COLS,
            valid,
            tuple(c + 0.5 for c in range(lab.COLS - 1)),
            name="r",
        )
        got = lab.operator_covariance(op, cov)
        m = len(op.pixels)
        for a in range(m):
            for b in range(m):
                self.assertLessEqual(abs(got[a][b] - lab.U_CAL[0] ** 2), 1e-12)
                self.assertLessEqual(
                    abs(got[a][m + b] - lab.RHO_CAL * lab.U_CAL[0] * lab.U_CAL[1]),
                    1e-12,
                )

    def test_interpolated_pixels_are_dependent(self) -> None:
        """Noise alone: neighbouring resampled pixels share a native pixel."""
        cov = lab.grid_covariance(lab.ROWS, lab.COLS, parts=("noise",))
        valid = [True] * N
        op = lab.interpolation_operator(
            lab.ROWS,
            lab.COLS,
            valid,
            tuple(c + 0.5 for c in range(lab.COLS - 1)),
            name="r",
        )
        got = lab.operator_covariance(op, cov)
        want = 0.25 * lab.U_NOISE[0] ** 2
        self.assertLessEqual(abs(got[0][1] - want), RTOL * want)
        self.assertEqual(got[0][2], 0.0)

    def test_unsupported_inputs_raise(self) -> None:
        """Extrapolation, thin rows, wide gaps and wrong lengths are refused."""
        targets = tuple(map(float, range(lab.COLS)))
        with self.assertRaises(ValueError):
            lab.interpolation_operator(
                lab.ROWS, lab.COLS, valid_flags((1, 4)), targets, name="edge"
            )
        thin = valid_flags(*[(0, c) for c in range(1, lab.COLS)])
        with self.assertRaises(ValueError):
            lab.interpolation_operator(lab.ROWS, lab.COLS, thin, targets, name="thin")
        with self.assertRaises(ValueError):
            lab.interpolation_operator(
                lab.ROWS, lab.COLS, valid_flags((1, 1), (1, 2)), targets, name="gap"
            )
        with self.assertRaises(ValueError):
            lab.interpolation_operator(lab.ROWS, lab.COLS, [True], targets, name="n")
        with self.assertRaises(ValueError):
            lab.selection_operator(lab.ROWS, lab.COLS, [False] * N)
        with self.assertRaises(ValueError):
            lab.selection_operator(lab.ROWS, lab.COLS, [True])
        op = lab.selection_operator(lab.ROWS, lab.COLS, [True] * N)
        with self.assertRaises(ValueError):
            lab.apply_operator(op, [1.0])
        with self.assertRaises(ValueError):
            lab.operator_covariance(op, [[1.0]])


class FlagTests(unittest.TestCase):
    """Saturation, masks and the shift of a dropped warm pixel."""

    def test_flags_follow_the_limits_and_the_mask(self) -> None:
        """A pixel over the channel-1 or channel-2 limit is saturated."""
        x = lab.true_radiances()
        x[3] = lab.SATURATION[0] + 0.01
        x[N + 4] = lab.SATURATION[1] + 0.01
        saturated, masked = lab.flag_pixels(x)
        self.assertEqual([p for p, s in enumerate(saturated) if s], [3, 4, 7])
        self.assertEqual(
            [(p // lab.COLS, p % lab.COLS) for p, m in enumerate(masked) if m],
            sorted(lab.MASKED),
        )
        with self.assertRaises(ValueError):
            lab.flag_pixels([1.0, 2.0])

    def test_true_scene_has_one_warm_pixel_over_the_limit(self) -> None:
        """Only the centre of the warm patch (row 1, column 2) exceeds a limit."""
        saturated, _ = lab.flag_pixels(lab.true_radiances())
        self.assertEqual([p for p, s in enumerate(saturated) if s], [1 * lab.COLS + 2])

    def test_dropping_the_warm_pixel_lowers_the_mean(self) -> None:
        """True valid-pixel mean by formula; the shift is negative."""
        valid = valid_flags((1, 2))
        everything, kept = lab.selection_shift(lab.true_radiances(), valid)
        temps = [
            lab.scene_temperature(r, c)
            for r in range(lab.ROWS)
            for c in range(lab.COLS)
        ]
        offset = lab.SPLIT_COEFFICIENT * lab.CHANNEL_OFFSET
        want_all = math.fsum(temps) / N + offset
        keep = [t for p, t in enumerate(temps) if valid[p]]
        want_kept = math.fsum(keep) / len(keep) + offset
        self.assertLessEqual(abs(everything - want_all), 1e-9)
        self.assertLessEqual(abs(kept - want_kept), 1e-9)
        self.assertLess(kept, everything)


class LabRunTests(SharedRun):
    """The cases of the laboratory."""

    def test_flagged_pixels_of_the_run(self) -> None:
        """One saturated and two masked pixels, 17 valid."""
        r = self.results
        self.assertEqual(
            [p for p, s in enumerate(r.saturated) if s], [1 * lab.COLS + 2]
        )
        self.assertEqual(
            sorted((p // lab.COLS, p % lab.COLS) for p, m in enumerate(r.masked) if m),
            sorted(lab.MASKED),
        )
        self.assertEqual([c.pixels for c in r.cases], [20, 17, 20, 16])

    def test_gum_matches_monte_carlo_for_every_case(self) -> None:
        """The vector GUM is within four Monte Carlo standard errors of the draws."""
        for case in self.results.cases:
            with self.subTest(case=case.name):
                gap = abs(case.u_monte_carlo - case.u_gum)
                self.assertLess(gap, 4.0 * case.standard_error)

    def test_operator_route_equals_processed_route(self) -> None:
        """GUM from the native covariance equals that from ``P Sigma P^T``."""
        for case in self.results.cases:
            with self.subTest(case=case.name):
                self.assertLessEqual(abs(case.u_native - case.u_gum), 1e-9 * case.u_gum)

    def test_independent_pixels_understate(self) -> None:
        """The independent-pixel uncertainty is below the correct one in all cases."""
        for case in self.results.cases:
            with self.subTest(case=case.name):
                self.assertLess(case.ratio, 0.75)
                self.assertLess(case.effective_pixels, 0.6 * case.pixels)

    def test_effective_pixels_by_definition(self) -> None:
        """``n_eff = n (u_independent / u)^2`` at 1e-12."""
        for case in self.results.cases:
            want = case.pixels * (case.u_independent / case.u_gum) ** 2
            self.assertLessEqual(abs(case.effective_pixels - want), RTOL * want)

    def test_coverage_of_the_two_answers(self) -> None:
        """The covariance interval covers near 95 %; the independent one does not."""
        runs = self.results.coverage_runs
        se = math.sqrt(0.95 * 0.05 / runs)
        complete = self.results.cases[0]
        self.assertLess(abs(complete.coverage - 0.95), 4.0 * se)
        for case in self.results.cases:
            with self.subTest(case=case.name):
                self.assertLess(case.coverage_independent, 0.85)
                self.assertGreater(case.coverage, case.coverage_independent + 0.1)

    def test_budget_adds_in_variance(self) -> None:
        """Source variances add to the total variance at 1e-12."""
        g = self.results.budget
        total = math.sqrt(g.u_calibration**2 + g.u_structured**2 + g.u_noise**2)
        self.assertLessEqual(abs(total - g.u_total), RTOL * g.u_total)
        self.assertLessEqual(
            abs(g.u_total - self.results.cases[0].u_gum), 1e-9 * g.u_total
        )

    def test_channel_correlation_lowers_the_split_window_uncertainty(self) -> None:
        """Positively correlated channels cancel in ``T_1 + A (T_1 - T_2)``."""
        g = self.results.budget
        self.assertGreater(g.u_no_channel_correlation, g.u_total)

    def test_noise_alone_is_nearly_independent(self) -> None:
        """For detector noise only the independent answer is exact."""
        x = lab.true_radiances()
        cov = lab.grid_covariance(lab.ROWS, lab.COLS, parts=("noise",))
        model = lab.area_mean_model(N)
        right = propagate_gum(model, x, cov).standard_uncertainties[0]
        diag = [
            [cov[i][j] if i == j else 0.0 for j in range(2 * N)] for i in range(2 * N)
        ]
        wrong = propagate_gum(model, x, diag).standard_uncertainties[0]
        self.assertLessEqual(abs(right - wrong), RTOL * right)

    def test_dropping_the_saturated_pixel_biases_the_mean(self) -> None:
        """The valid-pixel estimate is below the full-area truth by the shift."""
        r = self.results
        valid_case = r.cases[1]
        self.assertLess(r.truth_valid, r.truth_all)
        self.assertEqual(valid_case.target, r.truth_all)


if __name__ == "__main__":
    unittest.main()
