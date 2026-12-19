"""Optional Lean kernel and axiom check for the M1 pilot's gradient identity."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

_THEOREMS = (
    "StatsLab.Orbit.hasDerivAt_sma_position",
    "StatsLab.Orbit.hasDerivAt_sma_velocity",
)
_MODULES = ("OrbitMeanMotion", "SmaGradient")
_ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
_PROOF_FLAGS = ("-DwarningAsError=true", "-Dlinter.unusedVariables=false")


def test_sma_cartesian_kernel_and_axioms(tmp_path: Path) -> None:
    """Compile the checked-in proofs and audit the two real-coordinate claims.

    References:
        [EQ-AERO-ORBUQ-001]. Lean sources and the proof-to-code matrix are
        linked in the method's YKN contract.

    """
    setting = os.environ.get("MATHLIB_PACKAGES")
    if not setting or shutil.which("lean") is None or shutil.which("git") is None:
        pytest.skip("requires Lean, Git and a built MATHLIB_PACKAGES checkout")
    packages = Path(setting).resolve()
    mathlib = packages / "mathlib"
    if not (mathlib / ".lake" / "build" / "lib" / "lean" / "Mathlib").is_dir():
        pytest.skip("configured Mathlib package has no compiled modules")

    formal = Path(__file__).resolve().parents[2] / "formal"
    shutil.copyfile(formal / "lean-toolchain", tmp_path / "lean-toolchain")
    expected_toolchain = (formal / "lean-toolchain").read_text(encoding="utf-8").strip()
    dependencies = tomllib.loads((formal / "lakefile.toml").read_text(encoding="utf-8"))
    mathlib_tag = next(
        dep["rev"] for dep in dependencies["require"] if dep["name"] == "mathlib"
    )

    compiled = [
        p / ".lake" / "build" / "lib" / "lean" for p in sorted(packages.iterdir())
    ]
    env = {
        **os.environ,
        "LEAN_PATH": os.pathsep.join(
            str(p) for p in [tmp_path, *compiled] if p.is_dir()
        ),
    }

    def run(*args: str, cwd: Path = tmp_path) -> str:
        """Capture build output in the test log and reject failed checks.

        References:
            [EQ-AERO-ORBUQ-001]. Lean proof audit.

        """
        process = subprocess.run(
            args,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=240,
            check=False,
        )
        if process.returncode:
            print(process.stdout)
            print(process.stderr)
        assert process.returncode == 0, (
            f"{Path(args[0]).name} exited {process.returncode}"
        )
        return process.stdout.strip()

    prefix = Path(run("lean", "--print-prefix", cwd=formal))
    lean = str(prefix / "bin" / ("lean.exe" if os.name == "nt" else "lean"))
    lean_version = run(lean, "--version")
    assert f"version {expected_toolchain.rsplit(':v', 1)[-1]}," in lean_version
    mathlib_commit = run("git", "-C", str(mathlib), "rev-parse", "HEAD")
    assert mathlib_commit == run(
        "git", "-C", str(mathlib), "rev-parse", f"refs/tags/{mathlib_tag}^{{commit}}"
    )
    assert not run(
        "git", "-C", str(mathlib), "status", "--short", "--untracked-files=no"
    )

    project = tmp_path / "StatsLabFormal"
    project.mkdir()
    source_digests = {}
    for module in _MODULES:
        name = f"StatsLabFormal/{module}.lean"
        source = (formal / name).read_bytes()
        (tmp_path / name).write_bytes(source)
        source_digests[name] = "sha256:" + hashlib.sha256(source).hexdigest()
        run(lean, *_PROOF_FLAGS, "-o", f"StatsLabFormal/{module}.olean", name)

    commands = ["import StatsLabFormal.SmaGradient"]
    for theorem in _THEOREMS:
        commands.extend([f"#check {theorem}", f"#print axioms {theorem}"])
    (tmp_path / "PilotAudit.lean").write_text(
        "\n".join(commands) + "\n", encoding="utf-8"
    )
    audit = run(lean, *_PROOF_FLAGS, "PilotAudit.lean")
    print(audit)
    axiom_sets = {}
    for theorem in _THEOREMS:
        line = re.search(
            rf"(?m)^'{re.escape(theorem)}' depends on axioms: \[([^\]]*)\]$", audit
        )
        if line is None:
            assert f"'{theorem}' does not depend on any axioms" in audit
            axioms: set[str] = set()
        else:
            axioms = {axiom.strip() for axiom in line[1].split(",") if axiom.strip()}
        assert axioms <= _ALLOWED_AXIOMS, f"{theorem} has unexpected axioms {axioms}"
        axiom_sets[theorem] = sorted(axioms)
    print(
        json.dumps(
            {
                "lean": lean_version,
                "mathlib_tag": mathlib_tag,
                "mathlib_commit": mathlib_commit,
                "proof_flags": _PROOF_FLAGS,
                "source_digests": source_digests,
                "axioms": axiom_sets,
            }
        )
    )
