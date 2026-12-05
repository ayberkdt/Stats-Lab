"""Run textual mutants of ``src/`` against named tests, on a temporary copy.

A mutant is one exact text replacement in one source file (a sign flipped, a
line dropped). The runner copies ``src/`` into a temporary directory, applies
the replacement to the copy, runs the named tests against the copy and reports
whether the tests noticed:

* ``killed``: the tests ran and at least one failed or raised an error;
* ``survived``: every named test passed on the mutated copy (a finding: the
  tests do not pin the behaviour that the mutant changes);
* ``invalid``: the replacement did not apply (text absent or not unique), the
  path lies outside the copy, or the mutated file no longer compiles, so the run
  says nothing about the tests;
* ``error``: the tests could not be run (timeout, import failure, no test
  executed; a set whose tests are all skipped counts as none).

The source tree is never edited. Before a mutant is judged, the same tests are
run on an unmutated copy (the baseline); a failing baseline makes every
verdict of that test set ``error``, because a killed mutant would prove
nothing. :func:`tree_digest` hashes the source and test trees so that a caller
can show that they are byte-identical before and after a run (the unit tests
do).

Usage::

    python tools/mutation_check.py              # run every listed mutant
    python tools/mutation_check.py --list       # print the list only
    python tools/mutation_check.py --only saga  # mutants whose name contains it
    python tools/mutation_check.py --json out.json

The exit status is 0 when every mutant is killed and 1 otherwise. Tests are
unittest ids (module, class or method) resolved with ``tests/`` on the path;
the Python used is the one that runs this script.

Complement, not replacement: ``tests/oracle_mutations.py`` replaces whole
functions in memory (``unittest.mock``) for the oracle registry; this runner
changes a line of source text, so a mutant can be as small as one sign, at the
price of one subprocess per mutant.

Assumptions:
    The mutated tree is imported in a fresh interpreter whose ``PYTHONPATH``
    starts with the copy, so no module of the real ``src/`` is loaded;
    ``check_mutants`` checks this with a probe before the first judgement
    (``run_mutant`` runs neither the probe nor the baseline).

Common pitfalls:
    - A replacement text must be unique in its file (or ``count`` states how
      many times it occurs); line endings of the file (LF or CRLF) are kept.
    - ``survived`` can also mean that the mutation is equivalent (it changes no
      observable behaviour). Read the mutant before calling it a test gap.

"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

__all__ = [
    "DEFAULT_MUTANTS",
    "Mutant",
    "MutantResult",
    "apply_replacement",
    "check_mutants",
    "run_mutant",
    "tree_digest",
]

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Mutant:
    """One textual mutation and the tests that must notice it.

    Attributes:
        name: Short unique identifier.
        path: File to change, relative to ``src/`` (``uncertis/...``).
        old: Exact text to replace (LF line endings; matched against the file
            with its line endings normalised).
        new: Replacement text.
        tests: unittest ids (module, ``module.Class`` or
            ``module.Class.method``) that must fail on the mutant.
        count: How many times ``old`` occurs in the file (default one).
        origin: Where the mutant comes from (a review or a note).
        meaning: What defect the mutant models.

    """

    name: str
    path: str
    old: str
    new: str
    tests: tuple[str, ...]
    count: int = 1
    origin: str = ""
    meaning: str = ""


@dataclass(frozen=True)
class MutantResult:
    """Outcome of one mutant.

    Attributes:
        name: The mutant's name.
        verdict: ``killed``, ``survived``, ``invalid`` or ``error``.
        detail: Why (the first failing test, the reason it was invalid, ...).
        tests_run: Number of tests the mutated run executed (0 if unknown).
        failures: Number of failures plus errors reported on the mutant.
        seconds: Wall time of the mutated run.
        failed: First failing test ids (at most five).

    """

    name: str
    verdict: str
    detail: str = ""
    tests_run: int = 0
    failures: int = 0
    seconds: float = 0.0
    failed: tuple[str, ...] = field(default_factory=tuple)


def apply_replacement(text: str, old: str, new: str, count: int = 1) -> str:
    """Return ``text`` with ``old`` replaced by ``new``.

    Line endings are preserved: if the file uses CRLF, ``old`` and ``new`` are
    taken as LF text and converted before matching.

    Args:
        text: File content.
        old: Text to replace (LF).
        new: Replacement (LF).
        count: Required number of occurrences of ``old``.

    Returns:
        The mutated text.

    Raises:
        ValueError: If ``old`` is empty, equals ``new``, or does not occur
            exactly ``count`` times.

    """
    if not old or old == new:
        raise ValueError("a mutation needs a non-empty text that changes")
    crlf = "\r\n" in text
    work = text.replace("\r\n", "\n") if crlf else text
    found = work.count(old)
    if found != count:
        raise ValueError(f"expected {count} occurrence(s) of the text, found {found}")
    work = work.replace(old, new)
    return work.replace("\n", "\r\n") if crlf else work


def tree_digest(*roots: Path) -> str:
    """Return a SHA-256 over the relative names and bytes of the given trees.

    ``__pycache__`` folders and ``.pyc`` files are skipped. The digest depends
    on file names, sorted, and file bytes, nothing else (no mtimes).

    Args:
        roots: Directories to hash, in the given order.

    Returns:
        Hex digest.

    """
    digest = hashlib.sha256()
    for root in roots:
        digest.update(b"ROOT\0" + root.name.encode() + b"\0")
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            parts = path.relative_to(root).parts
            if "__pycache__" in parts or path.suffix == ".pyc":
                continue
            digest.update("/".join(parts).encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


_EXECUTED = re.compile(r"^MUTATION_CHECK_EXECUTED (\d+)$", re.MULTILINE)

_DRIVER = """
import sys
import unittest


class Counting(unittest.TextTestResult):
    executed = 0

    def addSuccess(self, test):
        Counting.executed += 1
        super().addSuccess(test)

    def addFailure(self, test, err):
        Counting.executed += 1
        super().addFailure(test, err)

    def addError(self, test, err):
        Counting.executed += 1
        super().addError(test, err)

    def addExpectedFailure(self, test, err):
        Counting.executed += 1
        super().addExpectedFailure(test, err)

    def addUnexpectedSuccess(self, test):
        Counting.executed += 1
        super().addUnexpectedSuccess(test)

    def addSubTest(self, test, subtest, err):
        if err is not None:
            Counting.executed += 1
        super().addSubTest(test, subtest, err)


suite = unittest.defaultTestLoader.loadTestsFromNames(sys.argv[1:])
runner = unittest.TextTestRunner(verbosity=2, resultclass=Counting)
result = runner.run(suite)
sys.stdout.write("\\nMUTATION_CHECK_EXECUTED %d\\n" % Counting.executed)
sys.exit(0 if result.wasSuccessful() else 1)
"""
_FAIL = re.compile(r"^(?:FAIL|ERROR): (\S+) \(([^)]*)\)", re.MULTILINE)
_SUMMARY = re.compile(r"^FAILED \((.*)\)", re.MULTILINE)


def _environment(src: Path, root: Path) -> dict[str, str]:
    """Return the environment of a test subprocess (copy first on the path)."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join((str(src), str(root / "tests")))
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    # Bytecode of the copy and of the real tests goes to a folder beside the
    # copy, never into the source or test tree; importing without it costs
    # seconds per run.
    env["PYTHONPYCACHEPREFIX"] = str(src.parent / "pycache")
    return env


_STAMP = itertools.count(1_000_000_000, 7)


def _write(path: Path, data: bytes) -> None:
    """Write ``data`` and give the file a fresh, distinct modification time.

    Bytecode is validated by size and whole-second modification time; two
    versions of a file written within one second, of the same size (a flipped
    sign), would share a stale ``.pyc`` without the distinct stamp.
    """
    path.write_bytes(data)
    stamp = next(_STAMP)
    os.utime(path, (stamp, stamp))


def _run_tests(
    src: Path, root: Path, tests: Sequence[str], python: str, timeout: float
) -> tuple[int, str, float]:
    """Run unittest ids against ``src``; return (code, combined output, seconds)."""
    started = time.perf_counter()
    try:
        done = subprocess.run(
            [python, "-c", _DRIVER, *tests],
            cwd=root,
            env=_environment(src, root),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return -1, f"timeout after {timeout} s", time.perf_counter() - started
    return done.returncode, done.stdout + done.stderr, time.perf_counter() - started


def _tests_run(output: str) -> int:
    """Return how many tests executed (passed, failed or errored) in a report.

    The tests run through a small driver whose result class counts every
    success, failure, error, expected failure, unexpected success and failing
    subtest, and prints the total on a marker line; a skipped test does not
    count, so a set whose tests are all skipped has zero. The count does not
    depend on the layout of the report or on text that tests write to the
    streams.
    """
    match = _EXECUTED.search(output)
    return int(match.group(1)) if match else 0


def _probe_copy(src: Path, root: Path, python: str) -> None:
    """Check that a fresh interpreter imports ``uncertis`` from the copy."""
    code = "import uncertis, sys; print(uncertis.__file__)"
    done = subprocess.run(
        [python, "-c", code],
        cwd=root,
        env=_environment(src, root),
        capture_output=True,
        text=True,
        check=False,
    )
    where = done.stdout.strip()
    if done.returncode != 0 or not Path(where).resolve().is_relative_to(src.resolve()):
        raise RuntimeError(f"uncertis is not imported from the copy: {where!r}")


def _copy_src(root: Path, parent: Path) -> Path:
    """Copy ``root/src`` below ``parent`` and return the new ``src`` path."""
    target = parent / "src"
    shutil.copytree(
        root / "src",
        target,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"),
    )
    return target


def run_mutant(
    mutant: Mutant,
    root: Path = ROOT,
    *,
    python: str = sys.executable,
    timeout: float = 600.0,
    scratch: Path | None = None,
) -> MutantResult:
    """Apply one mutant to a temporary copy of ``src/`` and run its tests.

    Args:
        mutant: The mutation.
        root: Repository root (contains ``src`` and ``tests``).
        python: Interpreter for the test subprocess.
        timeout: Seconds allowed for the mutated test run.
        scratch: Parent for the temporary directory (default: the system
            temporary directory, which honours ``TMP``/``TEMP``).

    Returns:
        The :class:`MutantResult`. The baseline is not run here; use
        :func:`check_mutants` to include it.

    """
    with tempfile.TemporaryDirectory(dir=scratch, prefix="mutant_") as tmp:
        src = _copy_src(root, Path(tmp))
        return _judge(mutant, src, root, python, timeout)


def _judge(
    mutant: Mutant, src: Path, root: Path, python: str, timeout: float
) -> MutantResult:
    """Apply ``mutant`` to the copy ``src``, run its tests, restore the file."""
    target = (src / mutant.path).resolve()
    if not target.is_relative_to(src.resolve()):
        return MutantResult(
            mutant.name, "invalid", f"path {mutant.path!r} lies outside the copy"
        )
    if not target.is_file():
        return MutantResult(mutant.name, "invalid", f"no file {mutant.path}")
    original = target.read_bytes()
    try:
        mutated = apply_replacement(
            original.decode("utf-8"), mutant.old, mutant.new, mutant.count
        )
    except ValueError as error:
        return MutantResult(mutant.name, "invalid", str(error))
    try:
        _write(target, mutated.encode("utf-8"))
        try:
            py_compile.compile(
                str(target), cfile=str(src.parent / "x.pyc"), doraise=True
            )
        except py_compile.PyCompileError as error:
            return MutantResult(mutant.name, "invalid", f"does not compile: {error}")
        code, output, seconds = _run_tests(src, root, mutant.tests, python, timeout)
    finally:
        _write(target, original)
    return _verdict(mutant, code, output, seconds)


def _verdict(mutant: Mutant, code: int, output: str, seconds: float) -> MutantResult:
    """Turn the outcome of a mutated test run into a :class:`MutantResult`."""
    ran = _tests_run(output)
    failed = tuple(dict.fromkeys(m.group(2) for m in _FAIL.finditer(output)))
    if code == -1:
        return MutantResult(mutant.name, "error", output, 0, 0, seconds)
    if "_FailedTest" in output or ran == 0:
        return MutantResult(
            mutant.name,
            "error",
            "tests did not load: " + output[-300:],
            ran,
            0,
            seconds,
        )
    if code == 0:
        return MutantResult(
            mutant.name, "survived", "all named tests passed", ran, 0, seconds
        )
    return MutantResult(
        mutant.name,
        "killed",
        failed[0] if failed else "non-zero exit",
        ran,
        len(failed),
        seconds,
        failed[:5],
    )


def check_mutants(
    mutants: Iterable[Mutant],
    root: Path = ROOT,
    *,
    python: str = sys.executable,
    timeout: float = 600.0,
    scratch: Path | None = None,
) -> tuple[MutantResult, ...]:
    """Run the baseline of every distinct test set, then every mutant.

    A mutant whose test set fails on the unmutated copy gets the verdict
    ``error`` (its kill would prove nothing).

    Args:
        mutants: The mutants.
        root: Repository root.
        python: Interpreter for the test subprocesses.
        timeout: Seconds per test run.
        scratch: Parent for temporary directories.

    Returns:
        One result per mutant, in order.

    """
    listed = tuple(mutants)
    baseline: dict[tuple[str, ...], str | None] = {}
    results: list[MutantResult] = []
    with tempfile.TemporaryDirectory(dir=scratch, prefix="mutants_") as tmp:
        src = _copy_src(root, Path(tmp))
        _probe_copy(src, root, python)
        for mutant in listed:
            if mutant.tests in baseline:
                continue
            code, output, _ = _run_tests(src, root, mutant.tests, python, timeout)
            ok = code == 0 and _tests_run(output) > 0
            baseline[mutant.tests] = None if ok else output[-300:]
        for mutant in listed:
            problem = baseline[mutant.tests]
            if problem is not None:
                results.append(
                    MutantResult(mutant.name, "error", "baseline fails: " + problem)
                )
            else:
                results.append(_judge(mutant, src, root, python, timeout))
    return tuple(results)


DEFAULT_MUTANTS: tuple[Mutant, ...] = (
    Mutant(
        name="saga_mean_update_sign",
        path="uncertis/numerics/optimize/stochastic/variance_reduced.py",
        old="mean = [a + d / n for a, d in zip(mean, delta, strict=True)]",
        new="mean = [a - d / n for a, d in zip(mean, delta, strict=True)]",
        tests=("test_variance_reduced",),
        origin="negative control of ADR-0437 (SAGA running mean)",
        meaning="the SAGA running mean of the gradient table moves the wrong way",
    ),
    Mutant(
        name="saga_table_update_sign",
        path="uncertis/numerics/optimize/stochastic/variance_reduced.py",
        old="table[index] = g_new\n            epochs_done += 1",
        new="table[index] = [-v for v in g_new]\n            epochs_done += 1",
        tests=("test_variance_reduced",),
        origin="negative control of ADR-0437 (SAGA table)",
        meaning="the SAGA table stores the negated fresh gradient",
    ),
    Mutant(
        name="saga_difference_reversed",
        path="uncertis/numerics/optimize/stochastic/variance_reduced.py",
        old="delta = [a - b for a, b in zip(g_new, old, strict=True)]",
        new="delta = [b - a for a, b in zip(g_new, old, strict=True)]",
        tests=("test_variance_reduced",),
        origin="negative control of ADR-0437 (SAGA difference)",
        meaning="the SAGA correction uses old minus new instead of new minus old",
    ),
    Mutant(
        name="svrg_correction_sign",
        path="uncertis/numerics/optimize/stochastic/variance_reduced.py",
        old="step_size * (a - b + c)",
        new="step_size * (a + b + c)",
        tests=("test_variance_reduced",),
        origin="negative control of ADR-0437 (SVRG direction)",
        meaning="the SVRG direction adds the snapshot gradient instead of removing it",
    ),
    Mutant(
        name="evaluation_cache_set_key_keeps_entries",
        path="uncertis/numerics/autodiff/cache.py",
        old="self._key = key\n        self._entries.clear()",
        new="self._key = key",
        tests=("test_evaluation_cache",),
        origin="negative control of ADR-0432 (evaluation context)",
        meaning="a change of environment key leaves the stale entries in place",
    ),
    Mutant(
        name="orbit_cache_key_ignores_steps",
        path="uncertis/inverse/benchmarks/orbit.py",
        old="            self.steps_per_interval,\n        )\n        if self._cache",
        new="        )\n        if self._cache",
        tests=("test_benchmark_orbit.LinearizationCacheTest",),
        origin="stale-cache defect fixed under ADR-0393",
        meaning="the linearization cache ignores steps_per_interval",
    ),
    Mutant(
        name="status_unknown_maps_to_converged",
        path="uncertis/core/solver_status.py",
        old="return table.get(name, UNSUPPORTED)",
        new="return table.get(name, CONVERGED)",
        tests=("test_solver_status.MappingTests",),
        origin="negative control of ADR-0432 (solver status)",
        meaning="an unknown external status name reads as success",
    ),
    Mutant(
        name="lbfgs_two_loop_coefficient_sign",
        path="uncertis/numerics/optimize/unconstrained/lbfgs.py",
        old="coefficient = alpha - beta",
        new="coefficient = beta - alpha",
        tests=("test_lbfgs_box.TwoLoopTests",),
        origin="review of the L-BFGS two-loop recursion (ADR-0387)",
        meaning="the second loop of the two-loop recursion has the wrong sign",
    ),
)


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--list", action="store_true", help="print the mutants only")
    parser.add_argument("--only", default="", help="name substring filter")
    parser.add_argument("--json", default="", help="write the results to this file")
    parser.add_argument("--timeout", type=float, default=600.0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the default mutants; return 0 if all are killed, else 1."""
    args = _parse(argv)
    chosen = tuple(m for m in DEFAULT_MUTANTS if args.only in m.name)
    if args.list:
        for mutant in chosen:
            print(f"{mutant.name}: {mutant.path} [{mutant.origin}] {mutant.meaning}")
        return 0
    before = tree_digest(ROOT / "src", ROOT / "tests")
    results = check_mutants(chosen, timeout=args.timeout)
    after = tree_digest(ROOT / "src", ROOT / "tests")
    for result in results:
        print(
            f"{result.verdict:9s} {result.name:42s} tests={result.tests_run} "
            f"failing={result.failures} {result.seconds:.1f}s {result.detail[:60]}"
        )
    print(f"source and tests tree unchanged: {before == after} ({before[:16]})")
    if args.json:
        Path(args.json).write_text(
            json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8"
        )
    clean = before == after and all(r.verdict == "killed" for r in results)
    return 0 if clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
