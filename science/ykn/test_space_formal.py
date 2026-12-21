"""Optional Lean kernel and axiom check of the astrodynamics theorems."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

_ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def _compile_imports(
    source: str, formal: Path, tmp_path: Path, environment: dict[str, str]
) -> None:
    """Compile the modules of this repository that a source imports, deepest first."""
    for needed in re.findall(r"^import StatsLabFormal\.(\w+)$", source, re.MULTILINE):
        local = tmp_path / "StatsLabFormal" / f"{needed}.lean"
        if local.exists():
            continue
        shutil.copyfile(formal / "StatsLabFormal" / f"{needed}.lean", local)
        _compile_imports(local.read_text("utf-8"), formal, tmp_path, environment)
        subprocess.run(
            ["lean", "-o", str(local.with_suffix(".olean")), str(local)],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            timeout=600,
            check=True,
        )


def _audit(tmp_path: Path, module: str, theorems: tuple[str, ...]) -> None:
    """Compile one checked-in module and check the axioms of its theorems.

    References:
        [EQ-AERO-RELEQ-002], [EQ-AERO-CORR-002], [EQ-FILT-REM-002],
        [EQ-AERO-AVOID-002], [EQ-AERO-HOVER-002],
        [EQ-AERO-VHOLD-001], [EQ-AERO-VTARGET-001],
        [EQ-AERO-VTARGET-002], [EQ-AERO-SKFLOOR-001],
        [EQ-AERO-SKFLOOR-002], [EQ-AERO-SKBOUND-001],
        [EQ-AERO-SKBOUND-002], [EQ-AERO-SKBOUND-003],
        [EQ-AERO-SKCERT-001], [EQ-AERO-SKIMP-001],
        [EQ-AERO-SKFIX-001]. Lean proof audit.

    """
    setting = os.environ.get("MATHLIB_PACKAGES")
    if not setting or shutil.which("lean") is None:
        pytest.skip("requires Lean and a built MATHLIB_PACKAGES checkout")
    libraries = [
        package / ".lake" / "build" / "lib" / "lean"
        for package in sorted(Path(setting).resolve().iterdir())
    ]
    if not any((library / "Mathlib").is_dir() for library in libraries):
        pytest.skip("configured Mathlib package has no compiled modules")
    formal = Path(__file__).resolve().parents[2] / "formal"
    source = (formal / "StatsLabFormal" / f"{module}.lean").read_text("utf-8")
    shutil.copyfile(formal / "lean-toolchain", tmp_path / "lean-toolchain")
    path = os.pathsep.join([str(tmp_path), *(str(p) for p in libraries if p.is_dir())])
    environment = {**os.environ, "LEAN_PATH": path}
    (tmp_path / "StatsLabFormal").mkdir()
    _compile_imports(source, formal, tmp_path, environment)
    commands = "".join(f"#print axioms {name}\n" for name in theorems)
    (tmp_path / "Audit.lean").write_text(source + "\n" + commands, encoding="utf-8")
    process = subprocess.run(
        ["lean", "Audit.lean"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=600,
        check=False,
    )
    print(process.stdout, process.stderr)
    assert process.returncode == 0
    assert "sorry" not in process.stdout
    for name in theorems:
        found = re.search(
            rf"'{re.escape(name)}' depends on axioms: \[([^\]]*)\]", process.stdout
        )
        if found is None:
            assert f"'{name}' does not depend on any axioms" in process.stdout
            continue
        axioms = {axiom.strip() for axiom in found[1].split(",")}
        assert axioms <= _ALLOWED_AXIOMS, f"{name}: {axioms}"


def test_frequency_sum_kernel_and_axioms(tmp_path: Path) -> None:
    """Check the characteristic cubic and the frequency sum rule."""
    names = ("det_pencil", "freq_sq_sum", "freq_sq_sum_vacuum", "det_bound")
    _audit(
        tmp_path,
        "EquilibriumFrequencySum",
        tuple(f"StatsLab.EquilibriumFrequency.{name}" for name in names),
    )


def test_nonlinear_measurement_kernel_and_axioms(tmp_path: Path) -> None:
    """Check the threshold, the minimax gain and the splitting bound."""
    names = (
        "second_moment_le",
        "second_moment_attained",
        "no_gain_helps",
        "improves",
        "gain_optimal",
        "gain_clipped",
        "split_bound",
    )
    _audit(
        tmp_path,
        "NonlinearMeasurement",
        tuple(f"StatsLab.NonlinearMeasurement.{name}" for name in names),
    )


def test_avoidance_timing_kernel_and_axioms(tmp_path: Path) -> None:
    """Check the expected shortfall and the best single decision time."""
    names = (
        "shortfall",
        "best_time",
        "best_time_no_margin",
        "best_time_margin",
        "best_time_tracking",
        "mistiming",
    )
    _audit(
        tmp_path,
        "AvoidanceTiming",
        tuple(f"StatsLab.AvoidanceTiming.{name}" for name in names),
    )


def test_hover_gain_kernel_and_axioms(tmp_path: Path) -> None:
    """Check the stiffness condition and the gain budget."""
    names = (
        "energy_antitone",
        "stiffness_nonneg",
        "det_companion",
        "trace_ge",
        "gain_budget",
        "budget_attained",
        "no_passive_capture",
    )
    _audit(
        tmp_path,
        "HoverGain",
        tuple(f"StatsLab.HoverGain.{name}" for name in names),
    )


def test_velocity_targeting_kernel_and_axioms(tmp_path: Path) -> None:
    """Check the two-coast rule, its condition and its least error."""
    names = (
        "constant_deviation",
        "two_coasts",
        "coast_invertible",
        "holdable_iff",
        "error_ge",
        "error_eq",
        "axis_errors",
    )
    _audit(
        tmp_path,
        "VelocityTargeting",
        tuple(f"StatsLab.VelocityTargeting.{name}" for name in names),
    )


def test_station_keeping_floor_kernel_and_axioms(tmp_path: Path) -> None:
    """Check the least fuel, the best band and the error of the best filter."""
    names = (
        "hasDerivAt_dawson",
        "exists_edge",
        "dawson_lt",
        "slope_abs_le",
        "slope_generator",
        "rate_ge",
        "band_eq",
        "band_ge",
        "error_fixed",
        "measured_fixed",
        "velocity_of_mode",
    )
    _audit(
        tmp_path,
        "StationKeepingFloor",
        tuple(f"StatsLab.StationKeepingFloor.{name}" for name in names),
    )


def test_station_keeping_orbit_kernel_and_axioms(tmp_path: Path) -> None:
    """Check the normal form, the moving price and the envelope."""
    names = (
        "hasDerivAt_size",
        "size_period",
        "size_pos",
        "scaled_mode",
        "clock_total",
        "edge_unique",
        "hasDerivAt_slope_edge",
        "dual_ge",
        "universal",
        "envelope_ge",
        "envelope_least",
        "envelope_lag",
        "envelope_bounds",
        "defer",
    )
    _audit(
        tmp_path,
        "StationKeepingOrbit",
        tuple(f"StatsLab.StationKeepingOrbit.{name}" for name in names),
    )


def test_station_keeping_pareto_kernel_and_axioms(tmp_path: Path) -> None:
    """Check the least fuel for a given mean square."""
    names = (
        "cost_slope",
        "slope_mem",
        "outside",
        "band_cost",
        "front",
    )
    _audit(
        tmp_path,
        "StationKeepingPareto",
        tuple(f"StatsLab.StationKeepingPareto.{name}" for name in names),
    )


def test_station_keeping_spiral_kernel_and_axioms(tmp_path: Path) -> None:
    """Check the cost function of a growing oscillation."""
    names = (
        "exists_root",
        "radial_generator",
        "slope_le",
        "slope_edge",
        "outside_ge",
    )
    _audit(
        tmp_path,
        "StationKeepingSpiral",
        tuple(f"StatsLab.StationKeepingSpiral.{name}" for name in names),
    )


def test_station_keeping_certificate_kernel_and_axioms(tmp_path: Path) -> None:
    """Check the steps of the certificates."""
    names = (
        "push_le",
        "floor_of_balance",
        "ceiling_of_balance",
        "long_run",
        "final_price",
        "bernstein_two",
        "bernstein_three",
        "interval_gain",
        "wait_same",
        "wait_error",
        "noise_convex",
        "two_modes",
        "two_modes_across",
    )
    _audit(
        tmp_path,
        "StationKeepingCertificate",
        tuple(f"StatsLab.StationKeepingCertificate.{name}" for name in names),
    )


def test_station_keeping_impulse_kernel_and_axioms(tmp_path: Path) -> None:
    """Check the rules with a smallest impulse or a fixed cost."""
    names = (
        "continuous_dawson",
        "dawson_mono",
        "dawson_anti",
        "integral_nonpos_of",
        "level",
        "most_above",
        "window_least",
        "fixed_least",
        "trial_gain",
        "outer_gain",
        "share",
    )
    _audit(
        tmp_path,
        "StationKeepingImpulse",
        tuple(f"StatsLab.StationKeepingImpulse.{name}" for name in names),
    )


def test_station_keeping_fixes_kernel_and_axioms(tmp_path: Path) -> None:
    """Check the bounds for corrections after fixes at given times."""
    names = (
        "mean_after_fix",
        "floor_with_cost",
        "floor",
        "accuracy_floor",
        "ceiling",
        "beyond",
        "rise_right",
        "rise_left",
        "size_is_not_enough",
        "dual_step",
        "dual_floor",
        "centre_step",
        "mean_size",
    )
    _audit(
        tmp_path,
        "StationKeepingFixes",
        tuple(f"StatsLab.StationKeepingFixes.{name}" for name in names),
    )


def test_velocity_hold_kernel_and_axioms(tmp_path: Path) -> None:
    """Check the limit of velocity feedback and the smallest position gain."""
    names = (
        "growing_mode",
        "rate_le",
        "assign_diagonal",
        "assign",
        "fastest",
        "gain_gt",
        "gain_attained",
        "trace_sq",
        "sphere_det",
    )
    _audit(
        tmp_path,
        "VelocityHold",
        tuple(f"StatsLab.VelocityHold.{name}" for name in names),
    )


def test_correction_timing_kernel_and_axioms(tmp_path: Path) -> None:
    """Check the best interval, its window, the 2 % rule and the filter law."""
    names = (
        "cost_min",
        "window",
        "one_efold_regret",
        "mix_ratio",
        "root_exists",
        "exec_fixed_point",
        "exec_diverges",
        "schedule_floor",
        "schedule_floor_attained",
        "exec_shortens",
        "filtered_correction",
        "filtered_rate_floor",
    )
    _audit(
        tmp_path,
        "StationKeeping",
        tuple(f"StatsLab.StationKeeping.{name}" for name in names),
    )
