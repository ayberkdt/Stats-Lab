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
price of one subprocess per mutant. The two lists keep their own formats (an
in-memory defect is a context manager, a text mutant is data, and the first
cannot be written as the second without losing the wrappers that reach names
imported by value); they are linked by name instead: a mutant may carry the
``registry_key`` of the in-memory defect it models, and :func:`catalogue`
(``--catalogue``) prints both lists in one table, each row with its
counterpart in the other list.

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
    "CatalogueRow",
    "MutantResult",
    "apply_replacement",
    "catalogue",
    "check_mutants",
    "memory_mutations",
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
        registry_key: Key of the in-memory defect of
            ``tests/oracle_mutations.py`` that this mutant models in source
            text (empty when there is none); :func:`catalogue` resolves it.

    """

    name: str
    path: str
    old: str
    new: str
    tests: tuple[str, ...]
    count: int = 1
    origin: str = ""
    meaning: str = ""
    registry_key: str = ""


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
    Mutant(
        name="sparse_rmatvec_dispatch_swapped",
        path="uncertis/numerics/linalg/sparse.py",
        old=(
            "out = self._scatter(checked) if self._ROW_MAJOR else self._gather(checked)"
        ),
        new=(
            "out = self._gather(checked) if self._ROW_MAJOR else self._scatter(checked)"
        ),
        tests=("test_linalg_sparse",),
        origin="wave M5, ADR-0459: numerics/linalg/sparse.py",
        meaning=(
            "the transpose product of a compressed matrix uses the product's "
            "loop (a wrong transpose)"
        ),
    ),
    Mutant(
        name="gmres_rotation_sign",
        path="uncertis/numerics/linalg/gmres.py",
        old="h[i + 1] = -s * upper + c * lower",
        new="h[i + 1] = s * upper + c * lower",
        tests=("test_linalg_gmres",),
        origin="wave M5, ADR-0459: numerics/linalg/gmres.py",
        meaning=(
            "a Givens rotation applied to the Hessenberg column has the wrong sign"
        ),
    ),
    Mutant(
        name="kkt_two_by_two_block_inertia",
        path="uncertis/numerics/linalg/kkt.py",
        old=(
            "if det < 0.0:\n"
            "                positive += 1\n"
            "                negative += 1"
        ),
        new=("if det < 0.0:\n                positive += 2"),
        tests=("test_kkt_equality_qp",),
        origin="wave M5, ADR-0459: numerics/linalg/kkt.py",
        meaning=(
            "a 2x2 pivot block of negative determinant is counted as two "
            "positive eigenvalues"
        ),
    ),
    Mutant(
        name="equality_qp_residual_multiplier_sign",
        path="uncertis/numerics/optimize/convex/equality_qp.py",
        old="math.fsum([g, c, t])",
        new="math.fsum([g, c, -t])",
        tests=("test_kkt_equality_qp",),
        origin="wave M5, ADR-0459: numerics/optimize/convex/equality_qp.py",
        meaning="the stationarity residual subtracts A' lambda instead of adding it",
    ),
    Mutant(
        name="spd_inner_product_denominator",
        path="uncertis/numerics/optimize/manifold/spd.py",
        old="ut[i][j] * vt[j][i] / (values[i] * values[j])",
        new="ut[i][j] * vt[j][i] / values[i]",
        tests=("test_riemannian_spd_trust_region",),
        origin="wave M5, ADR-0459: numerics/optimize/manifold/spd.py",
        meaning="the affine-invariant inner product divides by one eigenvalue only",
    ),
    Mutant(
        name="spd_riemannian_gradient_one_sided",
        path="uncertis/numerics/optimize/manifold/spd.py",
        old="_symmetric_part(matmul(matmul(p, g), p))",
        new="_symmetric_part(matmul(g, p))",
        tests=("test_riemannian_spd_trust_region",),
        origin="wave M5, ADR-0459: numerics/optimize/manifold/spd.py",
        meaning="the Riemannian gradient P sym(G) P loses the left factor P",
    ),
    Mutant(
        name="spd_trust_region_actual_reduction_sign",
        path="uncertis/numerics/optimize/manifold/trust_region.py",
        old="actual = f - f_trial",
        new="actual = f_trial - f",
        tests=("test_riemannian_spd_trust_region",),
        origin="wave M5, ADR-0459: numerics/optimize/manifold/trust_region.py",
        meaning="the actual reduction of the trust-region ratio has the wrong sign",
    ),
    Mutant(
        name="implicit_kkt_gradient_sign",
        path="uncertis/numerics/implicit/kkt.py",
        old="tuple(q - r for q, r in zip(q_theta, rt_a, strict=True))",
        new="tuple(q + r for q, r in zip(q_theta, rt_a, strict=True))",
        tests=("test_solution_derivatives",),
        origin="wave M5, ADR-0459: numerics/implicit/kkt.py",
        meaning="the total derivative adds the adjoint term instead of subtracting it",
    ),
    Mutant(
        name="implicit_kkt_wrong_transpose",
        path="uncertis/numerics/implicit/kkt.py",
        old="matrix = self._transposed() if transpose else self._k",
        new="matrix = self._k if transpose else self._transposed()",
        tests=("test_solution_derivatives",),
        origin="wave M5, ADR-0459: numerics/implicit/kkt.py",
        meaning="the adjoint solve uses K and the tangent solve uses K'",
    ),
    Mutant(
        name="reduced_adjoint_rhs_sign",
        path="uncertis/inverse/adjoint/reduced.py",
        old="model.state_solve(u, point, [-x for x in q_u], True)",
        new="model.state_solve(u, point, [x for x in q_u], True)",
        tests=("test_reduced_functional",),
        origin="wave M5, ADR-0459: inverse/adjoint/reduced.py",
        meaning="the adjoint equation has the right-hand side +Q_u instead of -Q_u",
    ),
    Mutant(
        name="reduced_gradient_term_sign",
        path="uncertis/inverse/adjoint/reduced.py",
        old="grad = tuple(a + b for a, b in zip(q_m, rm, strict=True))",
        new="grad = tuple(a - b for a, b in zip(q_m, rm, strict=True))",
        tests=("test_reduced_functional",),
        origin="wave M5, ADR-0459: inverse/adjoint/reduced.py",
        meaning="the reduced gradient subtracts the state-path term",
    ),
    Mutant(
        name="ilu0_elimination_sign",
        path="uncertis/numerics/linalg/incomplete_factorization.py",
        old="val[target] -= factor * val[q]",
        new="val[target] += factor * val[q]",
        tests=("test_incomplete_factorization",),
        origin="wave M5, ADR-0459: numerics/linalg/incomplete_factorization.py",
        meaning="the ILU(0) update adds the eliminated row instead of subtracting it",
    ),
    Mutant(
        name="ic0_pivot_sign",
        path="uncertis/numerics/linalg/incomplete_factorization.py",
        old="pivot -= v * v",
        new="pivot += v * v",
        tests=("test_incomplete_factorization",),
        origin="wave M5, ADR-0459: numerics/linalg/incomplete_factorization.py",
        meaning="the IC(0) pivot adds the squared row entries",
    ),
    Mutant(
        name="sparse_cholesky_schur_sign",
        path="uncertis/numerics/linalg/sparse_factorization.py",
        old="d -= lki * lki",
        new="d += lki * lki",
        tests=("test_sparse_factorization",),
        origin="wave M5, ADR-0459: numerics/linalg/sparse_factorization.py",
        meaning="the sparse Cholesky pivot adds the squared multiplier",
    ),
    Mutant(
        name="sparse_cholesky_forward_update_sign",
        path="uncertis/numerics/linalg/sparse_factorization.py",
        old="y[index[p]] -= values[p] * yj",
        new="y[index[p]] += values[p] * yj",
        tests=("test_sparse_factorization",),
        origin="wave M5, ADR-0459: numerics/linalg/sparse_factorization.py",
        meaning="the forward solve adds the column update",
    ),
    Mutant(
        name="sparse_lu_transpose_upper_sign",
        path="uncertis/numerics/linalg/sparse_lu.py",
        old="s -= ux[p] * w[ui[p]]",
        new="s += ux[p] * w[ui[p]]",
        tests=("test_sparse_lu",),
        origin="wave M5, ADR-0459: numerics/linalg/sparse_lu.py",
        meaning="the transposed solve with U adds the update",
    ),
    Mutant(
        name="minres_qlp_lanczos_alpha_sign",
        path="uncertis/numerics/linalg/minres_qlp.py",
        old="ph - alpha * zi - ((beta / beta_old) * zo if k > 1 else 0.0)",
        new="ph + alpha * zi - ((beta / beta_old) * zo if k > 1 else 0.0)",
        tests=("test_minres_qlp",),
        origin="wave M5, ADR-0459: numerics/linalg/minres_qlp.py",
        meaning="the Lanczos three-term recurrence adds the alpha term",
    ),
    Mutant(
        name="sphere_retraction_unnormalised",
        path="uncertis/numerics/optimize/manifold/embedded.py",
        old="return tuple(value / length for value in s)",
        new="return tuple(value for value in s)",
        tests=("test_riemannian",),
        origin="wave M5, ADR-0459: numerics/optimize/manifold/embedded.py",
        meaning="the sphere retraction returns x + v without normalising",
    ),
    Mutant(
        name="sgd_momentum_sign",
        path="uncertis/numerics/optimize/stochastic/sgd.py",
        old="xi + momentum * vi - step * gi",
        new="xi - momentum * vi - step * gi",
        tests=("test_sgd_saa",),
        origin="wave M5, ADR-0459: numerics/optimize/stochastic/sgd.py",
        meaning="heavy-ball momentum subtracts the velocity",
    ),
    Mutant(
        name="box_projection_swapped_bounds",
        path="uncertis/numerics/optimize/unconstrained/box_projected.py",
        old=(
            "return tuple(min(max(xi, a), b) for xi, a, b in zip(x, lo, hi, "
            "strict=True))"
        ),
        new=(
            "return tuple(max(min(xi, a), b) for xi, a, b in zip(x, lo, hi, "
            "strict=True))"
        ),
        tests=("test_lbfgs_box",),
        origin="wave M5, ADR-0459: numerics/optimize/unconstrained/box_projected.py",
        meaning="the box projection applies the bounds in the wrong order",
    ),
    Mutant(
        name="cvar_ru_excess_side",
        path="uncertis/engineering/risk/measures/cvar_optimization.py",
        old=(
            "p * (v - center)\n"
            "        for v, p in zip(values, probabilities, strict=True)\n"
            "        if v > center"
        ),
        new=(
            "p * (v - center)\n"
            "        for v, p in zip(values, probabilities, strict=True)\n"
            "        if v < center"
        ),
        tests=("test_risk_cvar_dro",),
        origin="wave M5, ADR-0459: engineering/risk/measures/cvar_optimization.py",
        meaning="the Rockafellar-Uryasev excess sums the losses below the threshold",
    ),
    Mutant(
        name="sparse_scatter_loop_bound_off_by_one",
        path="uncertis/numerics/linalg/sparse.py",
        old=(
            "for position in range(pointer[major], pointer[major + 1]):\n"
            "                out[index[position]] += data[position] * weight"
        ),
        new=(
            "for position in range(pointer[major], pointer[major + 1] - 1):\n"
            "                out[index[position]] += data[position] * weight"
        ),
        tests=("test_linalg_sparse",),
        origin="wave M5, ADR-0459: numerics/linalg/sparse.py",
        meaning="the scatter product skips the last stored entry of every slice",
    ),
    Mutant(
        name="qp_active_set_blocking_rate_side",
        path="uncertis/numerics/optimize/convex/inequality_qp.py",
        old="if rate > threshold:",
        new="if rate < -threshold:",
        tests=("test_qp_active_set",),
        origin="wave M5, ADR-0459: numerics/optimize/convex/inequality_qp.py",
        meaning="the ratio test looks at constraints the step moves away from",
    ),
    Mutant(
        name="interior_point_fraction_to_boundary",
        path="uncertis/numerics/optimize/constrained/interior_point.py",
        old="alpha = min(alpha, -tau * v / d)",
        new="alpha = min(alpha, -v / d)",
        tests=("test_interior_point",),
        origin="wave M5, ADR-0459: numerics/optimize/constrained/interior_point.py",
        meaning="the step goes to the boundary of the positive orthant (no fraction)",
    ),
    Mutant(
        name="interior_point_sigma_inverted",
        path="uncertis/numerics/optimize/constrained/interior_point.py",
        old="sigma = tuple(a / b for a, b in zip(nu, s, strict=True))",
        new="sigma = tuple(b / a for a, b in zip(nu, s, strict=True))",
        tests=("test_interior_point",),
        origin="wave M5, ADR-0459: numerics/optimize/constrained/interior_point.py",
        meaning="the barrier curvature uses s / nu instead of nu / s",
    ),
    Mutant(
        name="sqp_merit_penalty_sign",
        path="uncertis/numerics/optimize/constrained/sqp.py",
        old="phi0 = state.f + rho * theta0",
        new="phi0 = state.f - rho * theta0",
        tests=("test_sqp",),
        origin="wave M5, ADR-0459: numerics/optimize/constrained/sqp.py",
        meaning="the l1 merit function subtracts the penalised violation",
    ),
    Mutant(
        name="implicit_adjoint_term_sign",
        path="uncertis/numerics/implicit/tangent_adjoint.py",
        old=(
            "+ math.fsum(lam * c for lam, c in zip(adjoint, correction, strict=True))"
        ),
        new=(
            "- math.fsum(lam * c for lam, c in zip(adjoint, correction, strict=True))"
        ),
        tests=("test_implicit_derivatives",),
        origin="wave M5, ADR-0459: numerics/implicit/tangent_adjoint.py",
        meaning=(
            "the adjoint contribution to the total derivative has the wrong sign "
            "(text form of flip-implicit-adjoint)"
        ),
        registry_key="flip-implicit-adjoint",
    ),
    Mutant(
        name="welch_satterthwaite_dof_doubled",
        path="uncertis/uq/gum/propagation.py",
        old="nu_eff = math.inf if denominator == 0.0 else uc**4 / denominator",
        new=("nu_eff = math.inf if denominator == 0.0 else 2.0 * uc**4 / denominator"),
        tests=("test_uq_gum",),
        origin="wave M5, ADR-0459: uq/gum/propagation.py",
        meaning=(
            "the effective degrees of freedom are doubled (text form of "
            "double-welch-satterthwaite-dof)"
        ),
        registry_key="double-welch-satterthwaite-dof",
    ),
    Mutant(
        name="vjp_seed_sign",
        path="uncertis/numerics/autodiff/reverse.py",
        old="seeds[index] = seeds.get(index, 0.0) + weight",
        new="seeds[index] = seeds.get(index, 0.0) - weight",
        tests=("test_derivative_products",),
        origin="wave M5, ADR-0459: numerics/autodiff/reverse.py",
        meaning=(
            "the reverse sweep is seeded with the negated cotangent (text form "
            "of flip-vjp)"
        ),
        registry_key="flip-vjp",
    ),
    Mutant(
        name="log_det_spd_omitted",
        path="uncertis/numerics/linalg/dense.py",
        old=(
            "return 2.0 * math.fsum(math.log(lower[i][i]) for i in range(len(lower)))"
        ),
        new=(
            "return 0.0 * math.fsum(math.log(lower[i][i]) for i in range(len(lower)))"
        ),
        tests=(
            "test_engineering_acceptance_fixtures.Af01SpdFactorisationTest",
            "test_engineering_acceptance_fixtures.Af05LinearGaussianPosteriorTest",
        ),
        origin="wave M5, ADR-0459: numerics/linalg/dense.py",
        meaning="the SPD log-determinant is zero (text form of omit-logdet)",
        registry_key="omit-logdet",
    ),
    # --- numerical assurance waves: defects repaired by ADR-0478 to ADR-0494 ---
    Mutant(
        name="adr0478_anova_exact_centre_dropped",
        path="uncertis/stats/inference/testing/parametric.py",
        old='            exact(value, f"groups[{gi}][{vi}]") - centre\n',
        new='            exact(value, f"groups[{gi}][{vi}]")\n',
        tests=("test_numerical_regressions_round3.AnovaExactCentringTests",),
        origin="defect 1 of ADR-0478",
        meaning=(
            "exact observations are converted to binary64 without the exact shift by "
            "the first one, so the rounding near 1e12 reaches the sums of squares"
        ),
    ),
    Mutant(
        name="adr0478_lm_overflow_not_a_rejected_step",
        path="uncertis/numerics/optimize/least_squares/nonlinear_least_squares.py",
        old=(
            "            except (ValueError, ArithmeticError):\n"
            "                # A trial point outside the residual's domain"
        ),
        new=(
            "            except ValueError:\n"
            "                # A trial point outside the residual's domain"
        ),
        tests=("test_numerical_regressions_round3.LevenbergMarquardtTests",),
        origin="defect 2 of ADR-0478",
        meaning=(
            "the trial-step loop catches only ValueError, so a residual that "
            "overflows at a trial point crashes the solve"
        ),
    ),
    Mutant(
        name="adr0478_lm_damping_follows_current_columns",
        path="uncertis/numerics/optimize/least_squares/nonlinear_least_squares.py",
        old=(
            "            diag = [max(d, value) for d, value in zip(diag, columns, "
            "strict=True)]\n"
        ),
        new="            diag = [value if value > 0.0 else 1.0 for value in columns]\n",
        tests=("test_numerical_regressions_round3.LevenbergMarquardtTests",),
        origin="defect 2 of ADR-0478",
        meaning=(
            "the damping scale follows the current column norms instead of their "
            "running maximum, so it fades with the columns far from the data"
        ),
    ),
    Mutant(
        name="adr0478_jacobian_typical_scale_not_forwarded",
        path="uncertis/numerics/optimize/least_squares/nonlinear_least_squares.py",
        old=(
            "        matrix, used = central_jacobian(residual, point, "
            "typical_scale=typical_scale)\n"
        ),
        new="        matrix, used = central_jacobian(residual, point)\n",
        tests=("test_numerical_regressions_round3.LevenbergMarquardtTests",),
        origin="defect 3 of ADR-0478",
        meaning=(
            "the finite-difference step ignores the caller's typical scale, so small "
            "parameters get steps many times their size"
        ),
    ),
    Mutant(
        name="adr0478_covariance_from_gram_matrix",
        path="uncertis/numerics/optimize/least_squares/nonlinear_least_squares.py",
        old=(
            "    upper, _ = _qr_reduce(j, [0.0] * m)\n"
            "    for i in range(n):\n"
            "        column = math.hypot"
        ),
        new=(
            "    from uncertis.numerics.linalg.dense import cholesky as "
            "_gram_cholesky\n"
            "\n"
            "    gram = [\n"
            "        [math.fsum(row[a] * row[b] for row in j) for b in range(n)]\n"
            "        for a in range(n)\n"
            "    ]\n"
            "    upper = [list(row) for row in zip(*_gram_cholesky(gram), "
            "strict=True)]\n"
            "    for i in range(n):\n"
            "        column = math.hypot"
        ),
        tests=("test_numerical_regressions_round3.GaussNewtonCovarianceTests",),
        origin="defect 4 of ADR-0478",
        meaning=(
            "the parameter covariance is built from a Cholesky factor of J'J, which "
            "squares the condition number"
        ),
    ),
    Mutant(
        name="adr0478_entry_planet_is_earth",
        path="uncertis/engineering/aerospace/entry_reconstruction.py",
        old="    return setup.planet_radius, setup.gravitational_parameter\n",
        new="    return EARTH_RADIUS, EARTH_MU\n",
        tests=("test_numerical_regressions_round3.EntryPlanetTests",),
        origin="defect 5 of ADR-0478",
        meaning=(
            "the equations of motion use Earth's radius and gravitational parameter "
            "whatever the setup says"
        ),
    ),
    Mutant(
        name="adr0478_directional_cubature_one_point",
        path="uncertis/measurement/estimation/directional_cubature.py",
        old="    if line_points < 2:\n",
        new="    if line_points < 1:\n",
        tests=("test_measurement_directional_cubature",),
        origin="defect 6 of ADR-0478",
        meaning=(
            "the directional transform accepts one line point, whose node carries no "
            "variance along the direction"
        ),
    ),
    Mutant(
        name="adr0479_qp_start_band_uses_minimizer_length",
        path="uncertis/numerics/optimize/convex/inequality_qp.py",
        old=(
            "        band = cfg.feasibility_tolerance * max(\n"
            "            constraint_length or cfg.length, _inf(x_start)\n"
            "        )\n"
            "        # A violation inside the band is the one the feasibility "
            "tolerance\n"
            "        # accepted, and the row is held where it is. A positive slack "
            "is\n"
            "        # different: a row that starts in the working set keeps its "
            "slack to\n"
            "        # the end, so only a slack at the rounding of the row's own "
            "terms\n"
            "        # counts as zero. Any other row is reached by a step, which "
            "stops on\n"
            "        # it exactly.\n"
            "        terms = max(\n"
            "            abs(g_rhs[k]),\n"
            "            sum(abs(a * b) for a, b in zip(g_rows[k], x_start, "
            "strict=True)),\n"
            "        )\n"
            "        active = -band <= slack <= 8.0 * _EPS * terms\n"
        ),
        new=(
            "        band = cfg.feasibility_tolerance * max(cfg.length, "
            "_inf(x_start))\n"
            "        active = abs(slack) <= band\n"
        ),
        tests=("test_assurance_convex_qp_scale",),
        origin="defect 1 of ADR-0479",
        meaning=(
            "the band that decides which rows contain the start uses the length that "
            "holds ||q|| / ||H||, and any slack inside it counts as active, so a "
            "large linear term puts the start on a row it is not on"
        ),
    ),
    Mutant(
        name="adr0479_qp_stationarity_whole_problem_norm",
        path="uncertis/numerics/optimize/convex/inequality_qp.py",
        old="        scaled_stationarity=row_stationarity,\n",
        new="        scaled_stationarity=stationarity / s_scale,\n",
        tests=("test_assurance_convex_qp_scale",),
        origin="defect 2 of ADR-0479",
        meaning=(
            "the stationarity residual is divided by one norm of the whole problem "
            "instead of the size of each row's own terms"
        ),
    ),
    Mutant(
        name="adr0479_qp_inequality_whole_problem_norm",
        path="uncertis/numerics/optimize/convex/inequality_qp.py",
        old="        scaled_inequality=row_inequality,\n",
        new="        scaled_inequality=inequality / g_scale,\n",
        tests=("test_assurance_convex_qp_scale",),
        origin="defect 2 of ADR-0479",
        meaning=(
            "the inequality violation is divided by one norm of the whole problem, so "
            "a bound violated beside a huge variable is hidden"
        ),
    ),
    Mutant(
        name="adr0479_saddle_block_residuals_ignored",
        path="uncertis/numerics/linalg/kkt.py",
        old=(
            "    if result.converged and relative <= accept and stationarity > "
            "accept:\n"
            '        status, reason = "stagnation", "stationarity_residual"\n'
            "    elif result.converged and relative <= accept and feasibility > "
            "accept:\n"
            '        status, reason = "stagnation", "feasibility_residual"\n'
            "    elif result.converged and relative <= accept:\n"
        ),
        new="    if result.converged and relative <= accept:\n",
        tests=("test_assurance_saddle_point_residual",),
        origin="defect 3 of ADR-0479",
        meaning=(
            "convergence is judged on the stacked residual alone, which a constraint "
            "row of size 1e12 dominates"
        ),
    ),
    Mutant(
        name="adr0479_bfgs_relative_gradient_gate_off",
        path="uncertis/numerics/optimize/unconstrained/bfgs.py",
        old="            if relative_gradient > _RELATIVE_GRADIENT_TOLERANCE:\n",
        new="            if relative_gradient > math.inf:\n",
        tests=("test_assurance_unbounded_objectives",),
        origin="defect 4 of ADR-0479",
        meaning=(
            "the relative step test alone declares convergence, so BFGS stops "
            "'converged' on an objective with no minimum"
        ),
    ),
    Mutant(
        name="adr0479_nelder_mead_divergence_bound_off",
        path="uncertis/numerics/optimize/unconstrained/nelder_mead.py",
        old="            max(abs(c) for c in simplex[0]) > divergence_bound\n",
        new="            max(abs(c) for c in simplex[0]) > math.inf\n",
        tests=("test_assurance_unbounded_objectives",),
        origin="defect 4 of ADR-0479",
        meaning=(
            "a simplex that runs off to a huge coordinate is never declared "
            "divergent, so the simplex tolerance accepts it"
        ),
    ),
    Mutant(
        name="adr0479_symmetrize_absolute_floor",
        path="uncertis/numerics/linalg/dense.py",
        old=(
            "    tolerance = relative_tolerance * max(abs(value) for row in matrix "
            "for value in row)\n"
        ),
        new=(
            "    tolerance = relative_tolerance * max(\n"
            "        1.0, max(abs(value) for row in matrix for value in row)\n"
            "    )\n"
        ),
        tests=("test_assurance_dense_scale",),
        origin="defect 5 of ADR-0479",
        meaning=(
            "the mirror-mismatch tolerance has an absolute floor of one, so a matrix "
            "of size 1e-12 is judged symmetric whatever its entries"
        ),
    ),
    Mutant(
        name="adr0479_semidefinite_pivot_floor_absolute",
        path="uncertis/numerics/linalg/dense.py",
        old="    pivot_floor = tolerance * math.sqrt(largest)\n",
        new="    pivot_floor = tolerance * max(1.0, largest)\n",
        tests=("test_assurance_dense_scale",),
        origin="defect 5 of ADR-0479",
        meaning=(
            "the pivot floor of the semidefinite factor has an absolute floor, so the "
            "off-diagonal entry of a matrix of size 1e-26 is dropped"
        ),
    ),
    Mutant(
        name="adr0479_semidefinite_remainder_floor_absolute",
        path="uncertis/numerics/linalg/dense.py",
        old="    threshold = tolerance * largest\n",
        new="    threshold = tolerance * max(1.0, largest)\n",
        tests=("test_assurance_dense_scale",),
        origin="defect 5 of ADR-0479",
        meaning=(
            "the negative-remainder floor has an absolute floor, so a materially "
            "indefinite matrix of small size is accepted"
        ),
    ),
    Mutant(
        name="adr0479_log_beta_plain_difference",
        path="uncertis/core/_scalar.py",
        old="    if large < _LOG_BETA_STIRLING_MIN:\n",
        new="    if large < math.inf:\n",
        tests=("test_assurance_scalar_kernels",),
        origin="defect 6 of ADR-0479",
        meaning=(
            "log_beta always takes lgamma(a) + lgamma(b) - lgamma(a + b), which "
            "cancels for a large argument"
        ),
    ),
    Mutant(
        name="adr0479_variance_rounded_mean",
        path="uncertis/stats/descriptive/descriptive.py",
        old=(
            "    scaled, exponent = _scaled_deviations(sample, "
            "_refined_center(sample))\n"
            "    return scaled, max(0.0, _corrected_cross_sum(scaled, scaled)), "
            "exponent\n"
        ),
        new=(
            "    scaled, exponent = _scaled_deviations(sample, _sample_mean(sample))\n"
            "    return scaled, math.fsum(v * v for v in scaled), exponent\n"
        ),
        tests=("test_assurance_descriptive_scale",),
        origin="defect 7 of ADR-0479",
        meaning=(
            "the rounded mean is subtracted without the second-pass correction, so "
            "the variance of 1e15 + i is wrong"
        ),
    ),
    Mutant(
        name="adr0479_variance_no_power_of_two_scaling",
        path="uncertis/stats/descriptive/descriptive.py",
        old="    exponent = math.frexp(peak)[1]\n",
        new="    exponent = 0\n",
        tests=("test_assurance_descriptive_scale",),
        origin="defect 7 of ADR-0479",
        meaning=(
            "deviations are not rescaled by a power of two, so the spread of data of "
            "size 1e-170 underflows to zero and 1e160 overflows"
        ),
    ),
    Mutant(
        name="adr0479_quantile_difference_overflows",
        path="uncertis/stats/descriptive/order.py",
        old="    return _interpolate(ordered[lower], ordered[upper], fraction)\n",
        new=(
            "    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])\n"
        ),
        tests=("test_assurance_descriptive_scale",),
        origin="defect 7 of ADR-0479",
        meaning=(
            "neighbouring order statistics are interpolated through their difference, "
            "so the median of [-1e308, 1e308] is infinite"
        ),
    ),
    Mutant(
        name="adr0479_weighted_moments_no_weight_rescaling",
        path="uncertis/stats/descriptive/streaming.py",
        old="    return exponent if abs(exponent) > _WEIGHT_KEEP_LIMIT else 0\n",
        new="    return 0\n",
        tests=("test_assurance_descriptive_scale",),
        origin="defect 7 of ADR-0479",
        meaning=(
            "weights of extreme magnitude are stored as given, so their squares "
            "underflow or overflow in the weighted running moments"
        ),
    ),
    Mutant(
        name="adr0479_log_diff_exp_local_form",
        path="uncertis/inverse/forward/non_gaussian_laws.py",
        old=(
            "from uncertis.stats.distributions._continuous import log_diff_exp as "
            "_log_diff_exp\n"
        ),
        new=(
            "def _log_diff_exp(upper: float, lower: float) -> float:\n"
            '    """Return log(exp(upper) - exp(lower)) by the unguarded '
            'form."""\n'
            "    return math.log(math.exp(upper) - math.exp(lower))\n"
            "\n"
            "\n"
        ),
        tests=("test_assurance_scalar_kernels",),
        origin="defect 8 of ADR-0479",
        meaning=(
            "the truncated-law log-difference is log(exp(a) - exp(b)), which raises "
            "for nearly equal arguments and loses digits"
        ),
    ),
    Mutant(
        name="adr0479_svd_no_exact_scaling",
        path="uncertis/numerics/linalg/svd.py",
        old="    exponent = _scale_exponent(checked)\n",
        new="    exponent = 0\n",
        tests=("test_assurance_dense_scale",),
        origin="defect 9 of ADR-0479",
        meaning=(
            "the matrix is not scaled by a power of two before the sweeps, so squared "
            "column norms underflow below 1e-154"
        ),
    ),
    Mutant(
        name="adr0479_tanh_forward_derivative_difference",
        path="uncertis/numerics/autodiff/forward.py",
        old=(
            "        return _new(value, _scaled(x.tangent, _sech_squared(x.value)), "
            "x.order)\n"
        ),
        new=(
            "        return _new(value, _scaled(x.tangent, 1.0 - value * value), "
            "x.order)\n"
        ),
        tests=("test_assurance_autodiff_tails",),
        origin="defect 10 of ADR-0479",
        meaning=(
            "the forward derivative of tanh is 1 - tanh(x)^2, which has no correct "
            "digit at x = 20"
        ),
    ),
    Mutant(
        name="adr0479_tanh_reverse_derivative_difference",
        path="uncertis/numerics/autodiff/reverse.py",
        old="    return x._unary(value, _sech_squared(x.value))\n",
        new="    return x._unary(value, 1.0 - value * value)\n",
        tests=("test_assurance_autodiff_tails",),
        origin="defect 10 of ADR-0479",
        meaning=(
            "the reverse partial of tanh is 1 - tanh(x)^2, which has no correct digit "
            "at x = 20"
        ),
    ),
    Mutant(
        name="adr0479_atan2_squared_radius_always",
        path="uncertis/numerics/autodiff/forward.py",
        old="    if 1e-280 < abs(cast(float, _primal(squared))) < 1e280:\n",
        new="    if abs(cast(float, _primal(squared))) >= 0.0:\n",
        tests=("test_assurance_autodiff_tails",),
        origin="defect 10 of ADR-0479",
        meaning=(
            "the atan2 gradient always forms x^2 + y^2, which underflows below 1e-154 "
            "and overflows above 1e154"
        ),
    ),
    Mutant(
        name="adr0479_implicit_gate_infinity_norm",
        path="uncertis/numerics/implicit/tangent_adjoint.py",
        old=(
            "        relative = max(\n"
            "            (abs(d) / max(a, u_floor) for d, a in zip(delta, magnitudes, "
            "strict=True)),\n"
            "            default=0.0,\n"
            "        )\n"
        ),
        new="        relative = _norm_vector(delta) / max(_norm_vector(u), u_floor)\n",
        tests=("test_assurance_autodiff_tails",),
        origin="defect 11 of ADR-0479",
        meaning=(
            "the convergence gate compares the Newton correction with the largest "
            "component of the state, so a small root passes"
        ),
    ),
    Mutant(
        name="adr0479_solve_lower_short_right_hand_side",
        path="uncertis/numerics/linalg/dense.py",
        old=(
            "    size = len(lower)\n"
            '    _require_vector_length(right_hand_side, size, "right_hand_side")\n'
            "    solution: list[float] = []\n"
            "    for row, target in enumerate(right_hand_side):\n"
        ),
        new=(
            "    size = len(lower)\n"
            "    solution: list[float] = []\n"
            "    for row, target in enumerate(right_hand_side):\n"
        ),
        tests=("test_assurance_dense_scale",),
        origin="defect 12 of ADR-0479",
        meaning=(
            "solve_lower does not check the length of the right-hand side and returns "
            "a truncated solution"
        ),
    ),
    Mutant(
        name="adr0479_cholesky_leading_block_of_rectangle",
        path="uncertis/numerics/linalg/dense.py",
        old=(
            "    size = len(matrix)\n"
            '    _require_square_rows(matrix, size, "matrix")\n'
            "    if symmetry_tolerance is not None:\n"
        ),
        new=("    size = len(matrix)\n    if symmetry_tolerance is not None:\n"),
        tests=("test_assurance_dense_scale",),
        origin="defect 12 of ADR-0479",
        meaning=(
            "cholesky does not check that the matrix is square and factorises the "
            "leading block of a 2 x 3 argument"
        ),
    ),
    Mutant(
        name="adr0479_symmetric_eigen_leading_block_of_rectangle",
        path="uncertis/numerics/linalg/dense.py",
        old=(
            '    _require_square_rows(matrix, size, "matrix")\n'
            "    if not all(math.isfinite(value) for row in matrix for value in "
            "row):\n"
            '        raise ValueError("matrix must be finite")\n'
            "    exponent = _scale_exponent(matrix) if size else 0\n"
        ),
        new="    exponent = _scale_exponent(matrix) if size else 0\n",
        tests=("test_assurance_dense_scale",),
        origin="defect 12 of ADR-0479",
        meaning=(
            "symmetric_eigen does not check the shape and finiteness of its argument "
            "and uses the leading block of a 2 x 3 matrix"
        ),
    ),
    Mutant(
        name="adr0480_checked_jacobian_no_break",
        path="uncertis/numerics/optimize/finite_differences.py",
        old=(
            "                    if last - 1 > start[i] and now > _BREAK_FACTOR * "
            "max(before, noise):\n"
        ),
        new="                    if last - 1 > start[i] and now > math.inf:\n",
        tests=("test_assurance_checked_jacobian",),
        origin="defect 1 of ADR-0480",
        meaning=(
            "a change more than eight times the previous one no longer discards the "
            "coarser levels, so a sequence that agreed across a kink or by "
            "coincidence of phases is chosen as the plateau"
        ),
    ),
    Mutant(
        name="adr0480_checked_jacobian_no_finer_agreement",
        path="uncertis/numerics/optimize/finite_differences.py",
        old=(
            "            error = max(error, abs(value - quotients[finer]) - 3.0 * "
            "noise[finer])\n"
        ),
        new="            error = error\n",
        tests=("test_assurance_checked_jacobian",),
        origin="defect 1 of ADR-0480",
        meaning=(
            "the estimate of a level is not raised to its disagreement with the finer "
            "quotients, so a coarse level whose last change was small wins"
        ),
    ),
    Mutant(
        name="adr0480_checked_jacobian_no_offlattice_probe",
        path="uncertis/numerics/optimize/finite_differences.py",
        old='                if excess[i] > 0.0 and chosen[i][3] == "plateau"\n',
        new='                if excess[i] > math.inf and chosen[i][3] == "plateau"\n',
        tests=("test_assurance_checked_jacobian",),
        origin="defect 1 of ADR-0480",
        meaning=(
            "the probe at a step off the halving lattice is ignored, so a sequence "
            "aliased as a whole is reported as a plateau"
        ),
    ),
    Mutant(
        name="adr0480_checked_jacobian_kinks_are_plateaus",
        path="uncertis/numerics/optimize/finite_differences.py",
        old=(
            "    smooth = bend <= 0.75 * levels[best - 1][3][output] or bend <= 4.0 * "
            "noise[best]\n"
        ),
        new="    smooth = True\n",
        tests=("test_assurance_checked_jacobian",),
        origin="defect 1 of ADR-0480",
        meaning=(
            "the scaled second difference is not required to shrink with the step, so "
            "a kink or a jump can be reported as a resolved entry"
        ),
    ),
    Mutant(
        name="adr0481_gauss_kronrod_zero_target_converges",
        path="uncertis/numerics/quadrature/gauss_kronrod.py",
        old=(
            "    converged = (\n"
            "        finished(estimate, error_estimate)\n"
            "        and max(absolute_target, relative_target * abs(estimate)) > 0.0\n"
            "    )\n"
        ),
        new="    converged = finished(estimate, error_estimate)\n",
        tests=("test_assurance_quadrature_support",),
        origin="defect 1 of ADR-0481",
        meaning=(
            "an estimate of exactly zero from an integrand that vanishes at every "
            "node is reported converged, so a narrow peak between the nodes passes"
        ),
    ),
    Mutant(
        name="adr0481_double_exponential_zero_target_converges",
        path="uncertis/numerics/quadrature/transforms.py",
        old="            converged = max(abs_tol, rel_tol * abs(total)) > 0.0\n",
        new="            converged = True\n",
        tests=("test_assurance_quadrature_support",),
        origin="defect 2 of ADR-0481",
        meaning=(
            "the double-exponential rule reports converged on all-zero samples, as a "
            "very long interval such as [0, 1e308] gives"
        ),
    ),
    Mutant(
        name="adr0481_auto_prefers_blind_value",
        path="uncertis/numerics/quadrature/integration.py",
        old=(
            "        prefer_first = blind and first.error_estimate < abs(first.value)\n"
        ),
        new="        prefer_first = blind\n",
        tests=("test_assurance_quadrature_support",),
        origin="defect 3 of ADR-0481",
        meaning=(
            "method='auto' prefers the double-exponential value whenever "
            "Gauss-Kronrod looks blind, even when that value is meaningless"
        ),
    ),
    Mutant(
        name="adr0481_gauss_hermite_weights_from_eigenvectors",
        path="uncertis/uq/modeling/inputs.py",
        old=(
            "    starts, _ = symmetric_eigen(jacobi)\n"
            "    half = order // 2\n"
            "    upper_nodes: list[float] = []\n"
            "    upper_weights: list[float] = []\n"
            "    for start in starts[half:]:\n"
            "        if order % 2 == 1 and len(upper_nodes) == 0:\n"
            "            x = 0.0\n"
            "        else:\n"
            "            x = _hermite_polish(abs(start), order)\n"
            "        values = _hermite_orthonormal_values(x, order - 1)\n"
            "        upper_nodes.append(x)\n"
            "        upper_weights.append(1.0 / math.fsum(v * v for v in values))\n"
        ),
        new=(
            "    starts, vectors = symmetric_eigen(jacobi)\n"
            "    half = order // 2\n"
            "    upper_nodes: list[float] = []\n"
            "    upper_weights: list[float] = []\n"
            "    for start in starts[half:]:\n"
            "        if order % 2 == 1 and len(upper_nodes) == 0:\n"
            "            x = 0.0\n"
            "        else:\n"
            "            x = _hermite_polish(abs(start), order)\n"
            "        upper_nodes.append(x)\n"
            "        upper_weights.append(vectors[0][half + len(upper_nodes) - 1] ** "
            "2)\n"
        ),
        tests=("test_assurance_gauss_rules",),
        origin="defect 4 of ADR-0481",
        meaning=(
            "the Gauss-Hermite weights are the squared first eigenvector components, "
            "which have absolute accuracy only"
        ),
    ),
    Mutant(
        name="adr0481_symmetric_eigen_no_exact_scaling",
        path="uncertis/numerics/linalg/dense.py",
        old="    exponent = _scale_exponent(matrix) if size else 0\n",
        new="    exponent = 0\n",
        tests=("test_assurance_eigen_scale",),
        origin="defect 5 of ADR-0481",
        meaning=(
            "the matrix is not scaled by a power of two before the rotations, so "
            "squared entries underflow at 1e-170 and overflow at 1e154"
        ),
    ),
    Mutant(
        name="adr0481_spline_exact_line_not_recognised",
        path="uncertis/stats/inference/smoothing/splines.py",
        old="        line = _straight_line_fit(xs, ys, ws, chosen)\n",
        new="        line = None\n",
        tests=("test_assurance_smoothing_spline",),
        origin="defect 6 of ADR-0481",
        meaning=(
            "data on an exact line are sent to the criterion search, which has no "
            "minimizer (REML raises, GCV interpolates)"
        ),
    ),
    Mutant(
        name="adr0481_gauss_legendre_benchmark_order_unchecked",
        path="uncertis/inverse/benchmarks/_shared.py",
        old=(
            "    if isinstance(order, bool) or not isinstance(order, int) or order < "
            "1:\n"
            '        raise ValueError("order must be an integer of at least 1")\n'
            "    nodes: list[float] = []\n"
            "    weights: list[float] = []\n"
            "    for i in range(order):\n"
        ),
        new=(
            "    nodes: list[float] = []\n"
            "    weights: list[float] = []\n"
            "    for i in range(order):\n"
        ),
        tests=("test_assurance_gauss_rules",),
        origin="defect 7 of ADR-0481",
        meaning=(
            "the private Gauss-Legendre builder returns an empty rule for order 0 or "
            "-1 and a one-node rule for True"
        ),
    ),
    Mutant(
        name="adr0481_gauss_legendre_testing_order_unchecked",
        path="uncertis/stats/inference/testing/_shared.py",
        old=(
            "    if isinstance(order, bool) or not isinstance(order, int) or order < "
            "1:\n"
            '        raise ValueError("order must be an integer of at least 1")\n'
            "    nodes: list[float] = []\n"
        ),
        new="    nodes: list[float] = []\n",
        tests=("test_assurance_gauss_rules",),
        origin="defect 7 of ADR-0481",
        meaning=(
            "the second private Gauss-Legendre builder returns an empty rule for "
            "order 0 or -1 and a one-node rule for True"
        ),
    ),
    Mutant(
        name="adr0481_parseval_residual_unscaled",
        path="uncertis/measurement/signal/signal.py",
        old="    exponent = math.frexp(largest)[1] if largest > 0.0 else 0\n",
        new="    exponent = 0\n",
        tests=("test_assurance_eigen_scale",),
        origin="defect 8 of ADR-0481",
        meaning=(
            "the Parseval energies are formed without the exact power-of-two scaling, "
            "so they overflow at 1e300 and underflow at 1e-160"
        ),
    ),
    Mutant(
        name="adr0481_event_step_screen_off_by_default",
        path="uncertis/numerics/ode/fixed_step.py",
        old="    event_samples: int = 3,\n",
        new="    event_samples: int = 0,\n",
        tests=("test_assurance_ode_events",),
        origin="defect 9 of ADR-0481",
        meaning=(
            "steps are not screened for a dip of the event function inside the step, "
            "so the first of two zeros in one step is skipped"
        ),
    ),
    Mutant(
        name="adr0481_fixed_step_time_may_stall",
        path="uncertis/numerics/ode/fixed_step.py",
        old="    if t_new == t:\n",
        new="    if t_new < t:\n",
        tests=("test_assurance_ode_events",),
        origin="defect 10 of ADR-0481",
        meaning=(
            "a step that does not advance the floating-point time is accepted, so "
            "grid times repeat from t0 = 1e16"
        ),
    ),
    Mutant(
        name="adr0481_adaptive_minimum_step_not_checked_against_span",
        path="uncertis/inverse/adjoint/adaptive.py",
        old="    if min_step is None and hmin >= span:\n",
        new="    if min_step is None and hmin > math.inf:\n",
        tests=("test_assurance_ode_adaptive",),
        origin="defect 10 of ADR-0481",
        meaning=(
            "the default minimum step is not compared with the interval, so a span of "
            "5 at t0 = 1e15 fails with a misleading step-size message"
        ),
    ),
    Mutant(
        name="adr0481_adaptive_rtol_of_one_hundred_percent",
        path="uncertis/inverse/adjoint/adaptive.py",
        old="    if tol_r >= 1.0:\n",
        new="    if tol_r >= math.inf:\n",
        tests=("test_assurance_ode_adaptive",),
        origin="defect 11 of ADR-0481",
        meaning=(
            "a relative tolerance of 100 percent or more is accepted and returns a "
            "meaningless solution"
        ),
    ),
    Mutant(
        name="adr0481_adaptive_unresolved_components_not_listed",
        path="uncertis/inverse/adjoint/adaptive.py",
        old="            i for i, size in enumerate(peak) if 0.0 < size <= tol_a\n",
        new="            i for i, size in enumerate(peak) if 0.0 < size <= 0.0\n",
        tests=("test_assurance_ode_adaptive",),
        origin="defect 11 of ADR-0481",
        meaning=(
            "a state component no larger than the absolute tolerance is not reported, "
            "so a solution without digits carries no warning"
        ),
    ),
    Mutant(
        name="adr0481_adaptive_rhs_arithmetic_error_escapes",
        path="uncertis/inverse/adjoint/adaptive.py",
        old=(
            "            except (ArithmeticError, ValueError) as error:\n"
            "                raise _RhsRaised(i, error) from error\n"
        ),
        new=(
            "            except ValueError as error:\n"
            "                raise _RhsRaised(i, error) from error\n"
        ),
        tests=("test_assurance_ode_adaptive",),
        origin="defect 12 of ADR-0481",
        meaning=(
            "an OverflowError raised by the right-hand side in a trial step escapes "
            "instead of rejecting the step"
        ),
    ),
    Mutant(
        name="adr0481_adaptive_rhs_wrong_length_unchecked",
        path="uncertis/inverse/adjoint/adaptive.py",
        old="            _check_rhs_length(raw, len(x))\n",
        new="            pass\n",
        tests=("test_assurance_ode_adaptive",),
        origin="defect 12 of ADR-0481",
        meaning=(
            "a right-hand side of the wrong length is not named as such and ends as a "
            "step that fell below the minimum"
        ),
    ),
    Mutant(
        name="adr0481_adaptive_norm_overflow_escapes",
        path="uncertis/inverse/adjoint/adaptive.py",
        old=("    except OverflowError:\n        total = math.inf\n"),
        new=("    except ZeroDivisionError:\n        total = math.inf\n"),
        tests=("test_assurance_ode_adaptive",),
        origin="defect 12 of ADR-0481",
        meaning=(
            "a tolerance of 1e-300 makes the squared error ratio overflow and the raw "
            "OverflowError escapes"
        ),
    ),
    Mutant(
        name="adr0482_gamma_q_small_shape_difference_from_one",
        path="uncertis/stats/distributions/_special.py",
        old="        if shape <= _GAMMA_UPPER_DIRECT_MAX_SHAPE:\n",
        new="        if shape <= 0.0:\n",
        tests=("test_assurance_incomplete_gamma_beta",),
        origin="defect 1 of ADR-0482",
        meaning=(
            "for a small shape the upper regularized gamma function is formed as one "
            "minus the lower one, which keeps fewer digits the smaller the shape"
        ),
    ),
    Mutant(
        name="adr0482_beta_pair_small_member_by_complement",
        path="uncertis/stats/distributions/_special.py",
        old="    if reflected <= _BETA_COMPLEMENT_MAX:\n",
        new="    if reflected <= math.inf:\n",
        tests=("test_assurance_incomplete_gamma_beta",),
        origin="defect 2 of ADR-0482",
        meaning=(
            "the small member of the beta pair is one minus a reflected value close "
            "to one, so it loses log10(1/value) digits"
        ),
    ),
    Mutant(
        name="adr0482_beta_large_shapes_no_quadrature_fallback",
        path="uncertis/stats/distributions/_special.py",
        old="        if min(first_shape, second_shape) < _QUADRATURE_MIN_SHAPE:\n",
        new="        if min(first_shape, second_shape) < math.inf:\n",
        tests=("test_assurance_incomplete_gamma_beta",),
        origin="defect 3 of ADR-0482",
        meaning=(
            "the continued fraction that reaches its iteration cap near the centre "
            "for two large shapes is not followed by the density integral"
        ),
    ),
    Mutant(
        name="adr0482_beta_overflowing_shape_sum_unnamed",
        path="uncertis/stats/distributions/_special.py",
        old="    if not math.isfinite(first_shape + second_shape):\n",
        new="    if False:\n",
        tests=("test_assurance_incomplete_gamma_beta",),
        origin="defect 3 of ADR-0482",
        meaning=(
            "shapes whose sum overflows are not refused by name, and fail with "
            "messages such as '-inf + inf in fsum'"
        ),
    ),
    Mutant(
        name="adr0482_poisson_log_pmf_lgamma_difference",
        path="uncertis/stats/distributions/discrete/poisson.py",
        old="        accurate = poisson_log_mass(k, primal(self.lam))\n",
        new=(
            "        accurate = (\n"
            "            k * math.log(primal(self.lam)) - primal(self.lam) - "
            "math.lgamma(k + 1.0)\n"
            "        )\n"
        ),
        tests=("test_assurance_discrete_pmf",),
        origin="defect 4 of ADR-0482",
        meaning=(
            "the Poisson log mass subtracts lgamma values of the size of the count, "
            "so its absolute error grows with the count"
        ),
    ),
    Mutant(
        name="adr0482_binomial_log_pmf_lgamma_difference",
        path="uncertis/stats/distributions/discrete/binomial.py",
        old="        accurate = binomial_log_mass(k, self.n, numerator, denominator)\n",
        new=(
            "        accurate = (\n"
            "            math.lgamma(self.n + 1.0)\n"
            "            - math.lgamma(k + 1.0)\n"
            "            - math.lgamma(self.n - k + 1.0)\n"
            "            + k * math.log(primal(self.p))\n"
            "            + (self.n - k) * math.log1p(-primal(self.p))\n"
            "        )\n"
        ),
        tests=("test_assurance_discrete_pmf",),
        origin="defect 4 of ADR-0482",
        meaning=(
            "the binomial log mass subtracts lgamma values of the size of the trial "
            "count, so its absolute error grows with it"
        ),
    ),
    Mutant(
        name="adr0482_negative_binomial_log_pmf_lgamma_difference",
        path="uncertis/stats/distributions/discrete/negative_binomial.py",
        old=(
            "        accurate = math.log(self.r / (self.r + k)) + binomial_log_mass(\n"
            "            self.r, self.r + k, numerator, denominator\n"
            "        )\n"
        ),
        new=(
            "        accurate = (\n"
            "            math.lgamma(k + self.r)\n"
            "            - math.lgamma(k + 1.0)\n"
            "            - math.lgamma(self.r)\n"
            "            + self.r * math.log(primal(self.p))\n"
            "            + k * math.log1p(-primal(self.p))\n"
            "        )\n"
        ),
        tests=("test_assurance_discrete_pmf",),
        origin="defect 4 of ADR-0482",
        meaning=(
            "the negative binomial log mass subtracts lgamma values of the size of "
            "the count, so its absolute error grows with it"
        ),
    ),
    Mutant(
        name="adr0482_hypergeometric_log_pmf_lgamma_difference",
        path="uncertis/stats/distributions/discrete/hypergeometric.py",
        old=(
            "        return math.fsum(\n"
            "            (\n"
            "                binomial_log_mass(k, good, n, n_total),\n"
            "                binomial_log_mass(n - k, n_total - good, n, n_total),\n"
            "                -binomial_log_mass(n, n_total, n, n_total),\n"
            "            )\n"
        ),
        new=(
            "        def _log_comb(a: int, b: int) -> float:\n"
            "            return math.lgamma(a + 1.0) - math.lgamma(b + 1.0) - "
            "math.lgamma(a - b + 1.0)\n"
            "\n"
            "        return math.fsum(\n"
            "            (\n"
            "                _log_comb(good, k),\n"
            "                _log_comb(n_total - good, n - k),\n"
            "                -_log_comb(n_total, n),\n"
            "            )\n"
        ),
        tests=("test_assurance_discrete_pmf",),
        origin="defect 4 of ADR-0482",
        meaning=(
            "the hypergeometric log mass is built from lgamma values of the "
            "population size, so its absolute error grows with it"
        ),
    ),
    Mutant(
        name="adr0482_negative_binomial_sf_through_complement",
        path="uncertis/stats/distributions/discrete/negative_binomial.py",
        old=(
            "        return regularized_beta_pair(\n"
            "            1.0 - self.p, self.p, cutoff + 1.0, float(self.r)\n"
            "        )\n"
        ),
        new=(
            "        return regularized_beta(1.0 - self.p, cutoff + 1.0, "
            "float(self.r))\n"
        ),
        tests=("test_assurance_discrete_pmf",),
        origin="defect 5 of ADR-0482",
        meaning=(
            "the negative binomial survival function passes 1 - p to the incomplete "
            "beta function, which loses the small p"
        ),
    ),
    Mutant(
        name="adr0482_gev_log_cdf_underflows_to_minus_infinity",
        path="uncertis/stats/distributions/extreme/gev.py",
        old="        return -self._exponent(y)\n",
        new="        return math.log(value) if value > 0.0 else -math.inf\n",
        tests=("test_assurance_log_tails",),
        origin="defect 6 of ADR-0482",
        meaning=(
            "the generalized extreme value log distribution function is the log of an "
            "underflowed probability, which is minus infinity"
        ),
    ),
    Mutant(
        name="adr0482_gev_log_sf_underflows_to_minus_infinity",
        path="uncertis/stats/distributions/extreme/gev.py",
        old=("        _, y = self._reduced(x)\n        return -y\n"),
        new="        return math.log(value) if value > 0.0 else -math.inf\n",
        tests=("test_assurance_log_tails",),
        origin="defect 6 of ADR-0482",
        meaning=(
            "the generalized extreme value log survival function is the log of an "
            "underflowed probability, which is minus infinity"
        ),
    ),
    Mutant(
        name="adr0482_truncated_normal_log_tail_underflows",
        path="uncertis/stats/distributions/bounded/truncated_normal.py",
        old="        return self._log_sf(x)\n",
        new="        return math.log(value) if value > 0.0 else -math.inf\n",
        tests=("test_assurance_log_tails",),
        origin="defect 6 of ADR-0482",
        meaning=(
            "the truncated normal log survival function far in the tail is the log of "
            "an underflowed probability, which is minus infinity"
        ),
    ),
    Mutant(
        name="adr0482_mixture_log_sf_underflows",
        path="uncertis/stats/distributions/derived/mixture.py",
        old='        return self._log_tail_sum(x, "log_sf", "sf")\n',
        new="        return math.log(value) if value > 0.0 else -math.inf\n",
        tests=("test_assurance_log_tails",),
        origin="defect 6 of ADR-0482",
        meaning=(
            "the mixture log survival function is the log of an underflowed "
            "probability, which is minus infinity"
        ),
    ),
    Mutant(
        name="adr0482_truncated_window_difference_of_tails",
        path="uncertis/stats/distributions/derived/truncated.py",
        old="    return big >= _LINEAR_FLOOR and big - small >= _CANCELLATION * big\n",
        new="    return True\n",
        tests=("test_assurance_log_tails",),
        origin="defect 7 of ADR-0482",
        meaning=(
            "the retained mass and the conditional probabilities of a narrow window "
            "far in the tail are differences of nearly equal base tails"
        ),
    ),
    Mutant(
        name="adr0482_pareto_log_of_rounded_ratio",
        path="uncertis/stats/distributions/positive/pareto.py",
        old="        if point <= 2.0 * self.scale:\n",
        new="        if point <= 0.0:\n",
        tests=("test_assurance_log_tails",),
        origin="defect 8 of ADR-0482",
        meaning=(
            "log(x / x_m) is formed from the rounded quotient just above the scale, "
            "which loses the logarithm"
        ),
    ),
    Mutant(
        name="adr0482_quantile_not_snapped_to_the_double_grid",
        path="uncertis/stats/distributions/_continuous.py",
        old=("    if small <= point < large:\n        return point\n"),
        new="    return point\n",
        tests=("test_assurance_quantile_endpoints",),
        origin="defect 9 of ADR-0482",
        meaning=(
            "a quantile solver that stops on the wrong double near an end of the grid "
            "is not corrected to the smallest double with F(x) >= p"
        ),
    ),
    Mutant(
        name="adr0482_f_log_pdf_zero_ratio_is_minus_infinity",
        path="uncertis/stats/distributions/positive/fisher_f.py",
        old=(
            "        if min(first, second) < _NEGLIGIBLE_RATIO:\n"
            "            return self._log_density_from_logs(point) - log_beta\n"
        ),
        new=("        if second == 0.0:\n            return -math.inf\n"),
        tests=("test_assurance_f_density_ends",),
        origin="defect 10 of ADR-0482",
        meaning=(
            "the F log density at very small and very large arguments is formed from "
            "rounded ratios, so it raises, is minus infinity or is wrong"
        ),
    ),
    Mutant(
        name="adr0484_welch_satterthwaite_no_exact_rescaling",
        path="uncertis/uq/gum/propagation.py",
        old="    exponent = _power_of_two_exponent(u)\n",
        new="    exponent = 0\n",
        tests=("test_assurance_gum_scale",),
        origin="defect 1 of ADR-0484",
        meaning=(
            "the contributions are not rescaled by a power of two, so their fourth "
            "powers underflow at 1e-150 and overflow at 1e100"
        ),
    ),
    Mutant(
        name="adr0484_budget_dof_no_exact_rescaling",
        path="uncertis/uq/gum/budget.py",
        old=(
            "        exponent = _power_of_two_exponent([abs(e.contribution) for e in "
            "self.entries])\n"
        ),
        new="        exponent = 0\n",
        tests=("test_assurance_gum_scale",),
        origin="defect 1 of ADR-0484",
        meaning=(
            "the effective degrees of freedom of a budget depend on the unit: the "
            "fourth powers of the contributions underflow or overflow"
        ),
    ),
    Mutant(
        name="adr0484_propagate_gum_covariance_unchecked",
        path="uncertis/uq/gum/propagation.py",
        old="    _check_covariance(cov)\n",
        new="    pass\n",
        tests=("test_assurance_gum_scale",),
        origin="defect 2 of ADR-0484",
        meaning=(
            "a matrix that is not symmetric or not positive semidefinite is accepted "
            "as the input covariance and gives a wrong uncertainty"
        ),
    ),
    Mutant(
        name="adr0484_propagate_gum_negative_variance_clipped",
        path="uncertis/uq/gum/propagation.py",
        old="        if out_cov[k][k] < -_COVARIANCE_TOLERANCE * magnitude:\n",
        new="        if out_cov[k][k] < -math.inf:\n",
        tests=("test_assurance_gum_scale",),
        origin="defect 2 of ADR-0484",
        meaning="a negative output variance is clipped to zero without a message",
    ),
    Mutant(
        name="adr0484_monte_carlo_summary_cubes_unscaled",
        path="uncertis/uq/gum/budget.py",
        old="    exponent = _power_of_two_exponent([abs(d) for d in deviations])\n",
        new="    exponent = 0\n",
        tests=("test_assurance_gum_scale",),
        origin="defect 3 of ADR-0484",
        meaning=(
            "the Monte Carlo summary forms third and fourth powers of unscaled "
            "deviations, which overflow at 1e77 and underflow at 1e-100"
        ),
    ),
    Mutant(
        name="adr0484_sobol_alternative_estimators_not_centred",
        path="uncertis/uq/sensitivity/analysis.py",
        old="    if shift != 0 or estimator in _CENTRED_ESTIMATORS:\n",
        new="    if shift != 0:\n",
        tests=("test_assurance_sobol_estimators",),
        origin="defect 5 of ADR-0484",
        meaning=(
            "saltelli2002 and sobol2007 are formed from raw outputs, so a large "
            "additive offset changes their indices"
        ),
    ),
    Mutant(
        name="adr0484_sobol_second_centring_dropped",
        path="uncertis/uq/sensitivity/analysis.py",
        old="    return centre, statistics.fmean(deviations)\n",
        new="    return (centre,)\n",
        tests=("test_assurance_sobol_estimators",),
        origin="defect 5 of ADR-0484",
        meaning=(
            "the rounding of the mean of data near a large offset is not removed by a "
            "second centring, so the default estimator moves with the offset"
        ),
    ),
    Mutant(
        name="adr0484_sobol_output_scale_not_removed",
        path="uncertis/uq/sensitivity/analysis.py",
        old="    return exponent if abs(exponent) > _ORDINARY_EXPONENT else 0\n",
        new="    return 0\n",
        tests=("test_assurance_sobol_estimators",),
        origin="defect 5 of ADR-0484",
        meaning=(
            "outputs of extreme scale are not rescaled by a power of two, so martinez "
            "divides by zero at 1e-150 and returns zeros at 1e150"
        ),
    ),
    Mutant(
        name="adr0484_sobol_no_standard_errors",
        path="uncertis/uq/sensitivity/analysis.py",
        old=("        tuple(first_errors),\n        tuple(total_errors),\n    )\n"),
        new=("        (),\n        (),\n    )\n"),
        tests=("test_assurance_sobol_estimators",),
        origin="defect 6 of ADR-0484",
        meaning=(
            "the default estimator returns no standard error of its indices, so an "
            "index cannot be told from noise"
        ),
    ),
    Mutant(
        name="adr0484_sobol_alternative_no_standard_errors",
        path="uncertis/uq/sensitivity/analysis.py",
        old=("        first_errors,\n        total_errors,\n    )\n"),
        new=("        (),\n        (),\n    )\n"),
        tests=("test_assurance_sobol_estimators",),
        origin="defect 6 of ADR-0484",
        meaning="the alternative estimators return no standard error of their indices",
    ),
    Mutant(
        name="adr0485_regression_response_scale_not_removed",
        path="uncertis/stats/inference/regression/linear_models.py",
        old="    return math.frexp(peak)[1]\n",
        new="    return 0\n",
        tests=("test_assurance_regression_scale",),
        origin="defect 1 of ADR-0485",
        meaning=(
            "a response of extreme magnitude is not rescaled by a power of two, so "
            "sums of squares underflow or overflow in the fits"
        ),
    ),
    Mutant(
        name="adr0485_regression_offset_not_removed",
        path="uncertis/stats/inference/regression/linear_models.py",
        old=("        return 0.0\n    return center\n"),
        new=("        return 0.0\n    return 0.0\n"),
        tests=("test_assurance_regression_scale",),
        origin="defect 2 of ADR-0485",
        meaning=(
            "a response far from zero relative to its spread is not centred, so the "
            "sums of squares are formed from y and lose their digits"
        ),
    ),
    Mutant(
        name="adr0485_glm_halving_message_names_the_step_only",
        path="uncertis/stats/inference/regression/glm.py",
        old="    if ratios and min(ratios) < _ILL_CONDITIONED_RATIO:\n",
        new="    if False:\n",
        tests=("test_assurance_regression_scale",),
        origin="defect 3 of ADR-0485",
        meaning=(
            "a step-halving failure from a rank-deficient weighted design says only "
            "that halving failed, not that the design is the cause"
        ),
    ),
    Mutant(
        name="adr0485_one_sample_t_rounded_mean_first",
        path="uncertis/stats/inference/testing/parametric.py",
        old="    numerator = math.fsum([*sample, *([-scaled_null] * n)]) / n\n",
        new="    numerator = statistics.fmean(sample) - scaled_null\n",
        tests=("test_assurance_t_tests",),
        origin="defect 4 of ADR-0485",
        meaning=(
            "the numerator mean(x) - mu0 is formed with the mean rounded first, so a "
            "large common offset of the data and the null value is lost"
        ),
    ),
    Mutant(
        name="adr0485_t_tests_data_scale_not_removed",
        path="uncertis/stats/inference/testing/parametric.py",
        old="    return exponent if abs(exponent) > _ORDINARY_EXPONENT else 0\n",
        new="    return 0\n",
        tests=("test_assurance_t_tests",),
        origin="defect 5 of ADR-0485",
        meaning=(
            "data of extreme scale are not rescaled by a power of two, so the "
            "variances underflow or overflow in the t tests"
        ),
    ),
    Mutant(
        name="adr0485_one_sample_zero_variance_by_underflow",
        path="uncertis/stats/inference/testing/parametric.py",
        old="    if sample.count(sample[0]) == len(sample):\n",
        new="    if statistics.variance(sample) == 0.0:\n",
        tests=("test_assurance_t_tests",),
        origin="defect 5 of ADR-0485",
        meaning=(
            "a sample is judged constant when its variance underflows to zero, so "
            "data of size 1e-170 are refused as having no variance"
        ),
    ),
    Mutant(
        name="adr0485_t_test_interval_critical_value_from_half_plus_half",
        path="uncertis/stats/inference/testing/parametric.py",
        old="    critical = -t_critical(0.5 * (1.0 - confidence), df)\n",
        new="    critical = t_critical(0.5 + 0.5 * confidence, df)\n",
        tests=("test_assurance_t_tests",),
        origin="defect 6 of ADR-0485",
        meaning=(
            "the t-test interval takes its critical value from 0.5 + 0.5 c, which "
            "rounds 1 - c away for c near one"
        ),
    ),
    Mutant(
        name="adr0485_t_mean_interval_critical_value_from_half_plus_half",
        path="uncertis/stats/inference/testing/confidence.py",
        old=(
            "    critical = -t_critical(0.5 * (1.0 - checked_confidence), len(sample) "
            "- 1)\n"
        ),
        new=(
            "    critical = t_critical(0.5 + 0.5 * checked_confidence, len(sample) - "
            "1)\n"
        ),
        tests=("test_assurance_t_tests",),
        origin="defect 6 of ADR-0485",
        meaning=(
            "the Student t mean interval takes its critical value from 0.5 + 0.5 c, "
            "which rounds 1 - c away for c near one"
        ),
    ),
    Mutant(
        name="adr0485_normal_and_wilson_critical_value_from_half_plus_half",
        path="uncertis/stats/inference/testing/confidence.py",
        old="    critical = _STANDARD_NORMAL.isf(0.5 * (1.0 - checked_confidence))\n",
        new=(
            '    critical = __import__("statistics").NormalDist().inv_cdf(\n'
            "        0.5 + 0.5 * checked_confidence\n"
            "    )\n"
        ),
        count=2,
        tests=("test_assurance_t_tests",),
        origin="defect 6 of ADR-0485",
        meaning=(
            "the normal mean and Wilson intervals take the critical value from 0.5 + "
            "0.5 c, which rounds 1 - c away for c near one"
        ),
    ),
    Mutant(
        name="adr0485_student_t_sf_overflowing_square",
        path="uncertis/stats/inference/testing/sampling_distributions.py",
        old="    tail = 0.5 * _student_t_beta(t, nu)\n",
        new="    tail = 0.5 * regularized_beta(nu / (nu + t * t), 0.5 * nu, 0.5)\n",
        tests=("test_assurance_sampling_tails",),
        origin="defect 7 of ADR-0485",
        meaning=(
            "the Student t survival function forms t^2, which overflows far in the "
            "tail, and nu / (nu + t^2), which rounds for small t"
        ),
    ),
    Mutant(
        name="adr0485_student_t_two_sided_p_overflowing_square",
        path="uncertis/stats/inference/testing/sampling_distributions.py",
        old="    return _student_t_beta(t, nu)\n",
        new="    return regularized_beta(nu / (nu + t * t), 0.5 * nu, 0.5)\n",
        tests=("test_assurance_sampling_tails",),
        origin="defect 7 of ADR-0485",
        meaning=(
            "the two-sided Student t p value forms t^2, which overflows far in the "
            "tail, and nu / (nu + t^2), which rounds for small t"
        ),
    ),
    Mutant(
        name="adr0485_f_sf_overflowing_scaled_point",
        path="uncertis/stats/inference/testing/sampling_distributions.py",
        old=(
            "    scaled = d1 * f\n"
            "    total = d2 + scaled\n"
            "    if total == math.inf:\n"
            "        # d1 f overflowed: x = (d2/d1)/f keeps a tail of order "
            "f^(-d2/2).\n"
            "        return _beta_at_small_argument(\n"
            "            (d2 / d1) / f,\n"
            "            math.log(d2) - math.log(d1) - math.log(f),\n"
            "            0.5 * d2,\n"
            "            0.5 * d1,\n"
            "        )\n"
            "    return regularized_beta_pair(d2 / total, scaled / total, 0.5 * d2, "
            "0.5 * d1)\n"
        ),
        new="    return regularized_beta(d2 / (d2 + d1 * f), 0.5 * d2, 0.5 * d1)\n",
        tests=("test_assurance_sampling_tails",),
        origin="defect 7 of ADR-0485",
        meaning=(
            "the F survival function forms d1 f, which overflows far in the tail and "
            "gives zero for a tail of 1e-77"
        ),
    ),
    Mutant(
        name="adr0485_beta_binomial_mass_from_lgamma_differences",
        path="uncertis/engineering/risk/decision/value_of_information.py",
        old="    return math.exp(_log_beta_binomial_mass(count, total, a, b))\n",
        new=(
            "    lg = math.lgamma\n"
            "    return math.exp(\n"
            "        lg(total + 1.0)\n"
            "        - lg(count + 1.0)\n"
            "        - lg(total - count + 1.0)\n"
            "        + lg(count + a)\n"
            "        + lg(total - count + b)\n"
            "        - lg(total + a + b)\n"
            "        + lg(a + b)\n"
            "        - lg(a)\n"
            "        - lg(b)\n"
            "    )\n"
        ),
        tests=("test_assurance_inverse_bayes",),
        origin="defect 8 of ADR-0485",
        meaning=(
            "the beta-binomial log mass is a sum of lgamma values and their "
            "differences, which loses digits at large counts or shapes"
        ),
    ),
    Mutant(
        name="adr0486_kalman_degraded_step_not_reported",
        path="uncertis/inverse/filtering/kalman.py",
        old="                if loss > _LOSS_TOLERANCE and (\n",
        new="                if loss > math.inf and (\n",
        tests=("test_assurance_kalman_conditioning",),
        origin="defect 1 of ADR-0486",
        meaning=(
            "a step whose filtered covariance lost digits to a diffuse prior is "
            "neither listed nor warned about"
        ),
    ),
    Mutant(
        name="adr0486_kalman_information_form_not_used",
        path="uncertis/inverse/filtering/kalman.py",
        old=(
            "                if ratio < _REFORMULATION_RATIO:\n"
            "                    alternative = (\n"
        ),
        new=("                if ratio < 0.0:\n                    alternative = (\n"),
        tests=("test_assurance_kalman_conditioning",),
        origin="defect 2 of ADR-0486",
        meaning=(
            "the Joseph form is kept for a noise variance below the rounding of H P "
            "H', which cannot hold it, so the small component is lost"
        ),
    ),
    Mutant(
        name="adr0486_smoother_refuses_singular_prediction",
        path="uncertis/inverse/filtering/kalman.py",
        old=(
            "            gain = _range_gain(result.cross_covariances[k], "
            "predicted.covariance, k + 1)\n"
        ),
        new=(
            "            raise ValueError(\n"
            '                f"predicted covariance at step {k + 1} is not positive '
            'definite"\n'
            "            ) from None\n"
        ),
        tests=("test_assurance_kalman_conditioning",),
        origin="defect 3 of ADR-0486",
        meaning=(
            "the smoother refuses a valid problem whose predicted covariance is "
            "singular instead of solving on its range"
        ),
    ),
    Mutant(
        name="adr0486_smoother_silent_after_degraded_pass",
        path="uncertis/inverse/filtering/kalman.py",
        old=(
            "    if degraded:\n"
            "        warnings.warn(\n"
            '            f"the forward pass lost digits at step(s) {list(degraded)}; '
            'the "\n'
        ),
        new=(
            "    if False:\n"
            "        warnings.warn(\n"
            '            f"the forward pass lost digits at step(s) {list(degraded)}; '
            'the "\n'
        ),
        tests=("test_assurance_kalman_conditioning",),
        origin="defect 3 of ADR-0486",
        meaning=(
            "the smoother does not warn that its moments inherit the digits lost by a "
            "degraded forward pass"
        ),
    ),
    Mutant(
        name="adr0486_smoother_singular_after_degraded_step_solved_anyway",
        path="uncertis/inverse/filtering/kalman.py",
        old="            if earlier:\n",
        new="            if False:\n",
        tests=("test_assurance_kalman_conditioning",),
        origin="defect 3 of ADR-0486",
        meaning=(
            "a prediction that is singular only through digits lost in the forward "
            "pass is solved on its range instead of being refused"
        ),
    ),
    Mutant(
        name="adr0486_particle_degeneracy_not_reported",
        path="uncertis/inverse/filtering/particle.py",
        old="        if ess < _DEGENERATE_ESS:\n",
        new="        if ess < 0.0:\n",
        tests=("test_assurance_kalman_conditioning",),
        origin="defect 4 of ADR-0486",
        meaning=(
            "a particle filter whose weights collapse onto one particle neither lists "
            "the steps nor warns"
        ),
    ),
    Mutant(
        name="adr0486_truncated_svd_beyond_numerical_rank",
        path="uncertis/inverse/linear/regularization.py",
        old="    if values[rank - 1] <= threshold:\n",
        new="    if values[rank - 1] <= 0.0:\n",
        tests=("test_assurance_inverse_bayes",),
        origin="defect 5 of ADR-0486",
        meaning=(
            "truncated_svd guards only against a zero singular value, so ranks past "
            "the numerical rank return solutions of no accuracy"
        ),
    ),
    Mutant(
        name="adr0486_conjugate_update_sum_of_squares_uncorrected",
        path="uncertis/uq/bayesian/type_a.py",
        old="    ss = math.fsum(d * d for d in deviations) - total * total / n\n",
        new="    ss = math.fsum(d * d for d in deviations)\n",
        tests=("test_assurance_inverse_bayes",),
        origin="defect 6 of ADR-0486",
        meaning=(
            "the sum of squares is taken about the rounded mean without the "
            "correction for its error, so readings near 1e12 lose the posterior scale"
        ),
    ),
    Mutant(
        name="adr0486_conjugate_update_gap_from_rounded_mean",
        path="uncertis/uq/bayesian/type_a.py",
        old="    gap = math.fsum((centre, -prior.mean, offset))\n",
        new="    gap = (centre + offset) - prior.mean\n",
        tests=("test_assurance_inverse_bayes",),
        origin="defect 6 of ADR-0486",
        meaning=(
            "the difference between the sample mean and the prior mean is formed from "
            "a rounded mean, so readings near 1e15 lose the posterior scale"
        ),
    ),
    Mutant(
        name="adr0486_lot_beta_binomial_mass_from_lgamma",
        path="uncertis/engineering/risk/lot/sequential.py",
        old="math.exp(_log_beta_binomial(m, n, a, b)) for m in range(upto + 1)",
        new=(
            "math.exp(\n"
            "                math.lgamma(n + 1.0)\n"
            "                - math.lgamma(m + 1.0)\n"
            "                - math.lgamma(n - m + 1.0)\n"
            "                + math.lgamma(m + a)\n"
            "                + math.lgamma(n - m + b)\n"
            "                - math.lgamma(n + a + b)\n"
            "                + math.lgamma(a + b)\n"
            "                - math.lgamma(a)\n"
            "                - math.lgamma(b)\n"
            "            )\n"
            "            for m in range(upto + 1)"
        ),
        tests=("test_assurance_inverse_bayes",),
        origin="defect 7 of ADR-0486",
        meaning=(
            "the lot-inspection beta-binomial mass is a sum of nine log-gamma values, "
            "which cancels at large counts or shapes"
        ),
    ),
    Mutant(
        name="adr0486_beta_binomial_pmf_accepts_non_integer_count",
        path="uncertis/engineering/risk/decision/value_of_information.py",
        old=(
            "    if (\n"
            "        isinstance(value, bool)\n"
            "        or (isinstance(value, float) and not math.isfinite(value))\n"
            "        or int(value) != value\n"
            "    ):\n"
        ),
        new="    if int(value) != value:\n",
        tests=("test_assurance_inverse_bayes",),
        origin="defect 7 of ADR-0486",
        meaning=(
            "beta_binomial_pmf accepts a bool or a non-finite count instead of "
            "refusing it"
        ),
    ),
    Mutant(
        name="adr0487_form_hlrf_saddle_accepted",
        path="uncertis/engineering/reliability/model_based.py",
        old="        if 1.0 + beta * kappa <= 0.0:\n",
        new="        if 1.0 + beta * kappa <= -math.inf:\n",
        tests=("test_assurance_reliability_checks",),
        origin="defect 1 of ADR-0487",
        meaning=(
            "a converged point that is a saddle of the distance to the origin is not "
            "refuted, so HL-RF reports convergence at a stationary point"
        ),
    ),
    Mutant(
        name="adr0487_form_hlrf_second_order_check_off",
        path="uncertis/engineering/reliability/model_based.py",
        old="    if check_minimum and search[4]:\n",
        new="    if False:\n",
        tests=("test_assurance_reliability_checks",),
        origin="defect 1 of ADR-0487",
        meaning=(
            "the converged point of HL-RF is never tested along the tangent "
            "directions, so a saddle point is reported as converged"
        ),
    ),
    Mutant(
        name="adr0487_bivariate_far_tail_from_scheme",
        path="uncertis/engineering/reliability/systems.py",
        old="    return _bivariate_upper_tail(h, k, rho)\n",
        new="    return value\n",
        tests=("test_assurance_reliability_checks",),
        origin="defect 2 of ADR-0487",
        meaning=(
            "a small bivariate normal probability keeps the absolute error of the "
            "quadrature scheme, so its relative error is unbounded in the tail"
        ),
    ),
    Mutant(
        name="adr0487_importance_sampling_no_failure_is_a_certain_zero",
        path="uncertis/engineering/reliability/simulation.py",
        old=(
            "    if failures == 0:\n        estimate = _no_failure_estimate(estimate)\n"
        ),
        new=("    if False:\n        estimate = _no_failure_estimate(estimate)\n"),
        tests=("test_assurance_reliability_checks",),
        origin="defect 3 of ADR-0487",
        meaning=(
            "importance sampling with no failing sample reports probability 0 with "
            "zero standard error and the interval [0, 0]"
        ),
    ),
    Mutant(
        name="adr0487_line_sampling_no_failure_is_a_certain_zero",
        path="uncertis/engineering/reliability/adaptive.py",
        old=(
            "    if not any(p > 0.0 for p in probabilities):\n"
            "        standard_error = math.nan\n"
        ),
        new=("    if False:\n        standard_error = math.nan\n"),
        tests=("test_assurance_reliability_checks",),
        origin="defect 3 of ADR-0487",
        meaning=(
            "line sampling along a direction away from the failure domain reports "
            "probability 0 with zero standard error and no warning"
        ),
    ),
    Mutant(
        name="adr0487_bivariate_tail_peak_not_compared_with_the_edge",
        path="uncertis/engineering/reliability/systems.py",
        old=(
            "    at_edge = _tail_log_integrand(h, k, rho, root)\n"
            "    if at_edge >= top:\n"
            "        peak, top = h, at_edge\n"
        ),
        new="",
        tests=("test_assurance_reliability_checks",),
        origin="defect 4 of ADR-0487",
        meaning=(
            "the ternary-search maximum is trusted when the true maximum lies at the "
            "lower end, so the scaling exponential overflows for a correlation close "
            "to -1"
        ),
    ),
    Mutant(
        name="adr0488_cache_key_float_by_equality",
        path="uncertis/uq/verification/evaluation.py",
        old="        return (kind, float.hex(value))\n",
        new="        return (kind, value)\n",
        tests=("test_assurance_workflow_integrity",),
        origin="defect 1 of ADR-0488",
        meaning=(
            "a float is keyed by its value, so 0.0 and -0.0 give one cache key and a "
            "model that depends on the sign of zero gets the wrong value"
        ),
    ),
    Mutant(
        name="adr0488_cache_key_value_without_type",
        path="uncertis/uq/verification/evaluation.py",
        old=("    hash(value)\n    return (kind, value)\n"),
        new=("    hash(value)\n    return value\n"),
        tests=("test_assurance_workflow_integrity",),
        origin="defect 1 of ADR-0488",
        meaning=(
            "a parameter value is keyed by Python equality alone, so True, 1 and 1.0 "
            "share one cache entry"
        ),
    ),
    Mutant(
        name="adr0488_cache_shared_between_forward_maps",
        path="uncertis/uq/modeling/model.py",
        old="            key = store.key(parameters, self.model)\n",
        new="            key = store.key(parameters)\n",
        tests=("test_assurance_workflow_integrity",),
        origin="defect 2 of ADR-0488",
        meaning=(
            "the cache key carries no identity of the forward callable, so two models "
            "sharing one cache serve each other's values"
        ),
    ),
    Mutant(
        name="adr0488_cache_shared_between_forward_maps_in_batches",
        path="uncertis/uq/modeling/model.py",
        old="                key = store.key(item, self.model)\n",
        new="                key = store.key(item)\n",
        tests=("test_assurance_workflow_integrity",),
        origin="defect 2 of ADR-0488",
        meaning=(
            "the batch evaluation builds its cache keys without the forward callable, "
            "so two models sharing one cache serve each other's values"
        ),
    ),
    Mutant(
        name="adr0488_derive_seed_truncates_wide_integers",
        path="uncertis/core/random_streams.py",
        old="    return _fold_wide(value)\n",
        new="    return splitmix64(value & _MASK64)\n",
        tests=("test_assurance_workflow_integrity",),
        origin="defect 3 of ADR-0488",
        meaning=(
            "seeds and integer keys of 64 bits or more are reduced modulo 2**64, so "
            "derive_seed(5) equals derive_seed(5 + 2**64)"
        ),
    ),
    Mutant(
        name="adr0488_paired_comparison_hides_lost_repetitions",
        path="uncertis/methodlab/simulation_study.py",
        old="        if count < attempted:\n",
        new="        if False:\n",
        tests=("test_assurance_workflow_integrity",),
        origin="defect 4 of ADR-0488",
        meaning=(
            "a paired precision comparison that dropped repetitions of a failing "
            "method gives no warning"
        ),
    ),
    Mutant(
        name="adr0488_simulation_report_without_failure_note",
        path="uncertis/methodlab/simulation_study.py",
        old="        if any(record.failures for record in self.performances):\n",
        new="        if False:\n",
        tests=("test_assurance_workflow_integrity",),
        origin="defect 4 of ADR-0488",
        meaning=(
            "the rendered report does not say that the measures of a method with "
            "failures are conditional on success"
        ),
    ),
    Mutant(
        name="adr0488_evidence_record_unknown_field_ignored",
        path="uncertis/core/evidence_records.py",
        old=(
            "    if unknown:\n"
            '        raise ValueError(f"unknown field(s) {unknown} in {kind} '
            'record")\n'
        ),
        new=(
            "    if False:\n"
            '        raise ValueError(f"unknown field(s) {unknown} in {kind} '
            'record")\n'
        ),
        tests=("test_assurance_workflow_integrity",),
        origin="defect 5 of ADR-0488",
        meaning=(
            "a record loader accepts a field that is not part of the schema and not "
            "covered by the digest"
        ),
    ),
    Mutant(
        name="adr0488_evidence_record_missing_field_is_a_bare_key_error",
        path="uncertis/core/evidence_records.py",
        old=(
            "    if missing:\n"
            '        raise ValueError(f"missing field(s) {missing} in {kind} '
            'record")\n'
        ),
        new=(
            "    if False:\n"
            '        raise ValueError(f"missing field(s) {missing} in {kind} '
            'record")\n'
        ),
        tests=("test_assurance_workflow_integrity",),
        origin="defect 5 of ADR-0488",
        meaning=(
            "a missing field of a stored record surfaces as a bare KeyError instead "
            "of an error that names the field"
        ),
    ),
    Mutant(
        name="adr0488_campaign_record_unknown_field_ignored",
        path="uncertis/workflow/campaign.py",
        old='        _refuse_other_fields(data, _RECORD_FIELDS, "campaign record")\n',
        new="        pass\n",
        tests=("test_assurance_workflow_integrity",),
        origin="defect 5 of ADR-0488",
        meaning=(
            "a saved campaign with an extra or missing top-level field is loaded "
            "although the fields are not covered by any hash"
        ),
    ),
    Mutant(
        name="adr0488_campaign_event_unknown_field_ignored",
        path="uncertis/workflow/campaign.py",
        old='        _refuse_other_fields(entry, _EVENT_FIELDS, "event")\n',
        new="        pass\n",
        tests=("test_assurance_workflow_integrity",),
        origin="defect 5 of ADR-0488",
        meaning=(
            "a saved campaign event with an extra field is loaded although the field "
            "is not covered by any hash"
        ),
    ),
    Mutant(
        name="adr0488_observation_wide_integer_rounded_silently",
        path="uncertis/core/evidence_records.py",
        old="            exact = float(value) == value\n",
        new="            exact = True\n",
        tests=("test_assurance_workflow_integrity",),
        origin="defect 6 of ADR-0488",
        meaning=(
            "an integer that a double cannot hold, such as 2**53 + 1, is rounded "
            "silently when an observation batch is built"
        ),
    ),
    Mutant(
        name="adr0489_degrees_of_equivalence_cancelling_variance",
        path="uncertis/measurement/quality_control/interlaboratory.py",
        old="            s = math.sqrt(vi) * math.sqrt(others / total)\n",
        new=(
            "            weight = inverse[i] / total\n"
            "            s = math.sqrt(max(vi - 2.0 * weight * vi + fit.u_mu**2, "
            "0.0))\n"
        ),
        tests=("test_assurance_measurement_scale",),
        origin="defect 1 of ADR-0489",
        meaning=(
            "the variance of a deviation is v - 2 w v + u(mu)^2, a difference of "
            "nearly equal numbers once one laboratory dominates"
        ),
    ),
    Mutant(
        name="adr0489_degrees_of_equivalence_observed_information_ignored",
        path="uncertis/measurement/quality_control/interlaboratory.py",
        old="        if observed:\n",
        new="        if False:\n",
        tests=("test_assurance_measurement_scale",),
        origin="defect 1 of ADR-0489",
        meaning=(
            "the maximum-likelihood fit with a positive tau reports the model-based "
            "uncertainty of the mean instead of its observed-information value"
        ),
    ),
    Mutant(
        name="adr0489_degrees_of_equivalence_zero_uncertainty_accepted",
        path="uncertis/measurement/quality_control/interlaboratory.py",
        old="        if not s > 0.0 or not math.isfinite(s):\n",
        new="        if False:\n",
        tests=("test_assurance_measurement_scale",),
        origin="defect 1 of ADR-0489",
        meaning=(
            "a standard uncertainty that is zero or not finite is reported instead of "
            "refused"
        ),
    ),
    Mutant(
        name="adr0489_consensus_value_heterogeneity_divides_by_zero",
        path="uncertis/measurement/quality_control/interlaboratory.py",
        old="    i2 = max(0.0, (q0 - dof) / q0) if q0 > 0.0 else 0.0\n",
        new="    i2 = max(0.0, (q0 - dof) / q0)\n",
        tests=("test_assurance_measurement_scale",),
        origin="defect 1 of ADR-0489",
        meaning=(
            "equal results give a heterogeneity statistic of exactly zero and the I^2 "
            "division raises ZeroDivisionError"
        ),
    ),
    Mutant(
        name="adr0489_moment_estimator_trace_cancels",
        path="uncertis/measurement/quality_control/interlaboratory.py",
        old=(
            "        trace = math.fsum(\n"
            "            (a / s) * math.fsum(w[:i] + w[i + 1 :]) for i, a in "
            "enumerate(w)\n"
            "        )\n"
        ),
        new="        trace = s - math.fsum(a * a for a in w) / s\n",
        tests=("test_assurance_measurement_scale",),
        origin="defect 1 of ADR-0489",
        meaning=(
            "the trace S - sum(w^2) / S of the moment estimator cancels when one "
            "laboratory carries almost all of the weight"
        ),
    ),
    Mutant(
        name="adr0489_quaternion_norm_squares_components",
        path="uncertis/measurement/frames/rotations.py",
        old=(
            "    if _ORDINARY_LOW**2 < total < _ORDINARY_HIGH**2:\n"
            "        return math.sqrt(total)\n"
        ),
        new="    return math.sqrt(total)\n",
        tests=("test_assurance_measurement_scale",),
        origin="defect 2 of ADR-0489",
        meaning=(
            "the norm, the axis length and the rotation angle square each component, "
            "which underflows below 1e-160 and overflows above 1e155"
        ),
    ),
    Mutant(
        name="adr0489_quaternion_normalized_squares_components",
        path="uncertis/measurement/frames/rotations.py",
        old=(
            "        if _ORDINARY_LOW**2 < sum(c * c for c in parts) < "
            "_ORDINARY_HIGH**2:\n"
            "            n = self.norm()\n"
        ),
        new=(
            "        if True:\n"
            "            n = math.sqrt(self.w**2 + self.x**2 + self.y**2 + "
            "self.z**2)\n"
            "            if n == 0.0:\n"
            '                raise ValueError("the zero quaternion has no '
            'direction")\n'
        ),
        tests=("test_assurance_measurement_scale",),
        origin="defect 2 of ADR-0489",
        meaning=(
            "normalized squares each component, so (s, 2s, 2s, 4s) is wrong at "
            "1e-160, refused as zero at 1e-200 and overflows at 1e155"
        ),
    ),
    Mutant(
        name="adr0489_quaternion_inverse_squares_components",
        path="uncertis/measurement/frames/rotations.py",
        old=(
            "        if _ORDINARY_LOW**2 < sum(c * c for c in parts) < "
            "_ORDINARY_HIGH**2:\n"
            "            n2 = self.norm() ** 2\n"
        ),
        new=(
            "        if True:\n"
            "            n2 = self.w**2 + self.x**2 + self.y**2 + self.z**2\n"
            "            if n2 == 0.0:\n"
            '                raise ValueError("the zero quaternion has no '
            'inverse")\n'
        ),
        tests=("test_assurance_measurement_scale",),
        origin="defect 2 of ADR-0489",
        meaning=(
            "inverse squares each component, so the norm squared underflows or "
            "overflows for a quaternion of extreme scale"
        ),
    ),
    Mutant(
        name="adr0489_design_rank_decided_in_the_units_of_the_parameters",
        path="uncertis/measurement/design/optimal/linear.py",
        old="        rank = _unit_free_rank(columns)\n",
        new=(
            "        rank = sum(\n"
            "            1\n"
            "            for value in eigenvalues\n"
            "            if value > _RANK_FACTOR * n * max(eigenvalues[-1], 0.0)\n"
            "        )\n"
        ),
        tests=("test_assurance_measurement_scale",),
        origin="defect 3 of ADR-0489",
        meaning=(
            "the rank is decided against the largest eigenvalue of the information "
            "matrix, which depends on the units of the parameters"
        ),
    ),
    Mutant(
        name="adr0489_design_rows_not_rescaled",
        path="uncertis/measurement/design/optimal/linear.py",
        old="            exponent = math.frexp(largest)[1]\n",
        new="            exponent = 0\n",
        tests=("test_assurance_measurement_scale",),
        origin="defect 3 of ADR-0489",
        meaning=(
            "the rows are not multiplied by an exact power of two, so the information "
            "matrix overflows or underflows for rows of extreme size"
        ),
    ),
    Mutant(
        name="adr0489_design_jacobi_stop_not_scale_free",
        path="uncertis/measurement/design/optimal/linear.py",
        old=(
            "                if abs(gamma) <= _JACOBI_TOLERANCE * math.sqrt(alpha) * "
            "math.sqrt(beta):\n"
        ),
        new="                if abs(gamma) <= _JACOBI_TOLERANCE * max(alpha, beta):\n",
        tests=("test_assurance_measurement_scale",),
        origin="defect 3 of ADR-0489",
        meaning=(
            "the Jacobi rotations stop on a test relative to the larger column, which "
            "loses the smallest eigenvalues when columns differ widely"
        ),
    ),
    Mutant(
        name="adr0489_design_out_of_range_criterion_returned",
        path="uncertis/measurement/design/optimal/linear.py",
        old="    if strict and value != 0.0 and result == 0.0:\n",
        new="    if False:\n",
        tests=("test_assurance_measurement_scale",),
        origin="defect 3 of ADR-0489",
        meaning=(
            "a criterion of a full-rank design that underflows to zero is returned "
            "instead of refused"
        ),
    ),
    Mutant(
        name="adr0489_welch_psd_extreme_amplitude_not_rescaled",
        path="uncertis/measurement/signal/signal.py",
        old="    if peak > 0.0 and not 1e-100 <= peak <= 1e100:\n",
        new="    if False:\n",
        tests=("test_assurance_measurement_scale",),
        origin="defect 4 of ADR-0489",
        meaning=(
            "samples of extreme amplitude are not multiplied by a power of two, so "
            "the squared bins are subnormal or overflow"
        ),
    ),
    Mutant(
        name="adr0489_ols_and_deming_residuals_from_raw_values",
        path="uncertis/measurement/calibration/calibration.py",
        old=(
            "    rss = math.fsum((vi - a * ui) ** 2 for ui, vi in zip(u, v, "
            "strict=True))\n"
        ),
        new=(
            "    rss = math.fsum((zi - a * xi - b) ** 2 for xi, zi in zip(xs, zs, "
            "strict=True))\n"
        ),
        count=2,
        tests=("test_assurance_calibration_scale",),
        origin="defect 5 of ADR-0489",
        meaning=(
            "residuals are formed from the raw references and indications, so a "
            "common offset of 1e12 costs the residual sum of squares its digits"
        ),
    ),
    Mutant(
        name="adr0489_exact_mean_correction_dropped",
        path="uncertis/measurement/calibration/calibration.py",
        old="    return c, tuple(v - m for v in d)\n",
        new="    return c, d\n",
        tests=("test_assurance_calibration_scale",),
        origin="defect 5 of ADR-0489",
        meaning=(
            "deviations are taken from the correctly rounded mean without the "
            "correction for the rounding of the mean itself"
        ),
    ),
    Mutant(
        name="adr0489_york_line_not_centred",
        path="uncertis/measurement/calibration/calibration.py",
        old=(
            "    cx, dx = _offset_split(xs)\n"
            "    cz, dz = _offset_split(zs)\n"
            "    ex = _power_of_two_exponent(dx + ux)\n"
        ),
        new=(
            "    cx, dx = 0.0, tuple(xs)\n"
            "    cz, dz = 0.0, tuple(zs)\n"
            "    ex = _power_of_two_exponent(dx + ux)\n"
        ),
        tests=("test_assurance_calibration_scale",),
        origin="defect 5 of ADR-0489",
        meaning=(
            "york_line iterates on the raw references and indications, so an offset "
            "of 1e12 costs the minimum and the slope their digits"
        ),
    ),
    Mutant(
        name="adr0489_york_line_not_rescaled_by_a_power_of_two",
        path="uncertis/measurement/calibration/calibration.py",
        old=(
            "    ex = _power_of_two_exponent(dx + ux)\n"
            "    ez = _power_of_two_exponent(dz + uz)\n"
        ),
        new=("    ex = 0\n    ez = 0\n"),
        tests=("test_assurance_calibration_scale",),
        origin="defect 5 of ADR-0489",
        meaning=(
            "york_line is not rescaled when the references or indications lie outside "
            "1e-50 to 1e50, so the quadratic forms overflow or underflow"
        ),
    ),
    Mutant(
        name="adr0489_york_line_unrepresentable_result_returned",
        path="uncertis/measurement/calibration/calibration.py",
        old=(
            "    if not math.isfinite(out) or (not location and abs(out) < "
            "_SMALLEST_NORMAL):\n"
        ),
        new="    if False:\n",
        tests=("test_assurance_calibration_scale",),
        origin="defect 5 of ADR-0489",
        meaning=(
            "a reported slope or variance that overflows or underflows after scaling "
            "back is returned instead of refused"
        ),
    ),
    Mutant(
        name="adr0489_york_line_absolute_convergence_test",
        path="uncertis/measurement/calibration/calibration.py",
        old=(
            "        done = abs(new - a) <= tolerance * max(abs(new), _SLOPE_FLOOR * "
            "slope_scale)\n"
        ),
        new="        done = abs(new - a) <= tolerance * max(1.0, abs(new))\n",
        tests=("test_assurance_calibration_scale",),
        origin="defect 6 of ADR-0489",
        meaning=(
            "the iteration stops on an absolute test of the slope, so a slope far "
            "below one is accepted after one iteration with converged=True"
        ),
    ),
    Mutant(
        name="adr0489_gls_line_not_centred",
        path="uncertis/measurement/calibration/calibration_nonlinear.py",
        old=(
            "    cx, dxs = _offset_split(xs)\n"
            "    cz, dzs = _offset_split(zs)\n"
            "    a, b, rss, cov = _whitened_line(dxs, dzs, sz, cx)\n"
        ),
        new=(
            "    cx, dxs = 0.0, tuple(xs)\n"
            "    cz, dzs = 0.0, tuple(zs)\n"
            "    a, b, rss, cov = _whitened_line(dxs, dzs, sz, cx)\n"
        ),
        tests=("test_assurance_calibration_scale",),
        origin="defect 7 of ADR-0489",
        meaning=(
            "gls_line solves on the raw references, so an offset of 1e9 or more makes "
            "the columns parallel and the call is refused"
        ),
    ),
    Mutant(
        name="adr0489_gls_line_units_not_scaled",
        path="uncertis/measurement/calibration/calibration_nonlinear.py",
        old="        us = tuple(v / unit_x for v in dxs)\n",
        new=(
            "        unit_x = unit_z = 1.0\n"
            "        us = tuple(v / unit_x for v in dxs)\n"
        ),
        tests=("test_assurance_calibration_scale",),
        origin="defect 8 of ADR-0489",
        meaning=(
            "the Levenberg-Marquardt iteration runs in the units of the data, so its "
            "stopping and step tests depend on them and many problems end without "
            "convergence"
        ),
    ),
    Mutant(
        name="adr0489_fieller_interval_references_not_centred",
        path="uncertis/measurement/calibration/calibration_nonlinear.py",
        old=("    cx, dx = _offset_split(xs)\n    xbar = math.fsum(dx) / n\n"),
        new=("    cx, dx = 0.0, tuple(xs)\n    xbar = math.fsum(dx) / n\n"),
        tests=("test_assurance_calibration_scale",),
        origin="defect 7 of ADR-0489",
        meaning=(
            "the Fieller bounds about the mean are formed from the raw references, so "
            "an offset of 1e12 costs them four digits"
        ),
    ),
    Mutant(
        name="adr0489_calibration_inverse_interval_not_rescaled",
        path="uncertis/measurement/calibration/calibration_nonlinear.py",
        old="    exponent = _power_of_two_exponent((*zs, z0))\n",
        new="    exponent = 0\n",
        tests=("test_assurance_calibration_scale",),
        origin="defect 5 of ADR-0489",
        meaning=(
            "indications of extreme scale are not rescaled, so the interval has zero "
            "width at 1e-150, nan at 1e150 and raises at 1e300"
        ),
    ),
    Mutant(
        name="adr0489_fieller_leading_coefficient_not_scaled_back",
        path="uncertis/measurement/calibration/calibration_nonlinear.py",
        old=("        if exponent != 0:\n            fs = replace(\n"),
        new=("        if False:\n            fs = replace(\n"),
        tests=("test_assurance_calibration_scale",),
        origin="defect 5 of ADR-0489",
        meaning=(
            "the leading coefficient of the Fieller set is reported in the rescaled "
            "units of the indications"
        ),
    ),
    Mutant(
        name="adr0489_polynomial_calibration_rank_message_without_centre",
        path="uncertis/measurement/calibration/polynomial.py",
        old="        if c0 != mean and _full_rank_about(xs, sw, p, mean):\n",
        new="        if False:\n",
        tests=("test_assurance_calibration_scale",),
        origin="defect 7 of ADR-0489",
        meaning=(
            "the rank-deficiency refusal of a fit about zero does not say that a fit "
            "about the mean of x has full rank and how to ask for it"
        ),
    ),
    Mutant(
        name="adr0489_standard_tails_from_cdf_and_complement",
        path="uncertis/engineering/risk/conformity/scalar.py",
        old=(
            "    return 0.5 * math.erfc(-z / math.sqrt(2.0)), 0.5 * math.erfc(z / "
            "math.sqrt(2.0))\n"
        ),
        new=("    p = NormalDist().cdf(z)\n    return p, 1.0 - p\n"),
        tests=("test_assurance_conformity_tails", "test_assurance_global_risks"),
        origin="defect 9 of ADR-0489",
        meaning=(
            "the upper tail of the normal law is formed as one minus the cdf, which "
            "loses every probability below 1e-16"
        ),
    ),
    Mutant(
        name="adr0489_interval_complement_from_one_minus_inside",
        path="uncertis/engineering/risk/conformity/scalar.py",
        old="    return max(inside, 0.0), min(outside, 1.0)\n",
        new="    return max(inside, 0.0), min(1.0 - inside, 1.0)\n",
        tests=("test_assurance_conformity_tails", "test_assurance_global_risks"),
        origin="defect 9 of ADR-0489",
        meaning=(
            "the probability of the complement of an interval is taken as one minus "
            "the probability of the interval, so every risk below 1e-16 is 0"
        ),
    ),
    Mutant(
        name="adr0489_interval_above_the_mean_from_erf",
        path="uncertis/engineering/risk/conformity/scalar.py",
        old=("    if z_low >= 0.0:\n        inside = sf_low - sf_high\n"),
        new=("    if False:\n        inside = sf_low - sf_high\n"),
        tests=("test_assurance_conformity_tails", "test_assurance_global_risks"),
        origin="defect 9 of ADR-0489",
        meaning=(
            "the probability of an interval far above the mean is a difference of erf "
            "values, so conformance_probability(0, 1, 10, 10.5) is 0"
        ),
    ),
    Mutant(
        name="adr0489_decide_conformity_risk_from_one_minus_p",
        path="uncertis/engineering/risk/conformity/scalar.py",
        old="        decision, risk = ConformityDecision.ACCEPT, complement\n",
        new="        decision, risk = ConformityDecision.ACCEPT, 1.0 - p\n",
        tests=("test_assurance_conformity_tails",),
        origin="defect 9 of ADR-0489",
        meaning=(
            "the specific risk of an accepted item is 1 - p, which is 0.0 for "
            "1.5e-23, whatever the limits"
        ),
    ),
    Mutant(
        name="adr0489_capability_conformance_from_cdf_difference",
        path="uncertis/engineering/risk/conformity/two_sided.py",
        old="    return _interval_split(-4.0 * cm * y, 4.0 * cm * (1.0 - y))[0]\n",
        new=(
            "    return max(\n"
            "        NormalDist().cdf(4.0 * cm * (1.0 - y))\n"
            "        - NormalDist().cdf(-4.0 * cm * y),\n"
            "        0.0,\n"
            "    )\n"
        ),
        tests=("test_assurance_conformity_tails",),
        origin="defect 9 of ADR-0489",
        meaning=(
            "the conformance probability at a capability index is a difference of cdf "
            "values, which is 0.0 for 1.8e-33 and loses digits at 1.5"
        ),
    ),
    Mutant(
        name="adr0489_inspection_cells_from_one_minus_conforming",
        path="uncertis/engineering/risk/conformity/two_sided.py",
        old=(
            "    nonconforming = _conformance_split(process_mean, process_sd, lo, "
            "hi)[1]\n"
        ),
        new="    nonconforming = 1.0 - r.probability_conforming\n",
        tests=("test_assurance_conformity_tails",),
        origin="defect 11 of ADR-0489",
        meaning=(
            "the rejected non-conforming cell is (1 - p_conforming) - risk, whose sum "
            "at limits +-8 is 1.3323e-15 for 1.2442e-15"
        ),
    ),
    Mutant(
        name="adr0489_rectangle_risk_not_from_side_complements",
        path="uncertis/engineering/risk/regions/bivariate.py",
        old=(
            "    split = _rectangle_split(region, mean, cov)\n"
            "    if split is not None:\n"
        ),
        new=("    split = None\n    if split is not None:\n"),
        tests=("test_assurance_conformity_tails",),
        origin="defect 10 of ADR-0489",
        meaning=(
            "the consumer's risk of a square under an uncorrelated law is 1 - P of "
            "the quadrature, which stops at 1.3e-15 in the tail"
        ),
    ),
    Mutant(
        name="adr0489_ellipsoid_risk_always_one_minus_probability",
        path="uncertis/engineering/risk/regions/ellipsoid.py",
        old="    if risk <= _RESOLVED_RELATIVE * resolution:\n",
        new="    if False:\n",
        tests=("test_assurance_conformity_tails",),
        origin="defect 10 of ADR-0489",
        meaning=(
            "ellipsoid_specific_risk keeps 1 - P in the far tail, so a unit disc with "
            "posterior standard deviation 0.1 reports 0.0 for 1.9e-22"
        ),
    ),
    Mutant(
        name="adr0489_global_risks_plain_integral_in_the_tail",
        path="uncertis/engineering/risk/conformity/scalar.py",
        old=(
            "    if min(plain.consumer_risk, plain.producer_risk) >= _DIRECT_FLOOR:\n"
            "        return plain\n"
        ),
        new=("    if True:\n        return plain\n"),
        tests=("test_assurance_global_risks",),
        origin="defect 13 of ADR-0489",
        meaning=(
            "global_conformity_risks keeps the plain adaptive integral with an "
            "absolute tolerance of 1e-15, which never samples the peak of a tail "
            "integrand"
        ),
    ),
    Mutant(
        name="adr0489_global_risks_peak_not_located",
        path="uncertis/engineering/risk/conformity/scalar.py",
        old="    peak = _concave_peak(log_f, a, b, 1e-3 * scale)\n",
        new="    peak = 0.5 * (a + b)\n",
        tests=("test_assurance_global_risks",),
        origin="defect 13 of ADR-0489",
        meaning=(
            "the integrand of a tail risk is not searched for its peak, so the "
            "integration misses it and returns 1e-97 for 2.5e-23"
        ),
    ),
    Mutant(
        name="adr0489_global_risks_integral_not_checked",
        path="uncertis/engineering/risk/conformity/scalar.py",
        old="    if not all(r.converged for r in results) or error > 1e-9 * total:\n",
        new="    if False:\n",
        tests=("test_assurance_global_risks",),
        origin="defect 13 of ADR-0489",
        meaning=(
            "a tail integral that did not converge or does not reach a relative 1e-9 "
            "is returned instead of refused"
        ),
    ),
    Mutant(
        name="adr0489_lot_risks_always_from_rectangle_differences",
        path="uncertis/engineering/risk/lot/correlated.py",
        old=(
            "    if (\n"
            "        min(plain.consumer_risk, plain.producer_risk) >= _PLAIN_FLOOR\n"
        ),
        new=(
            "    if True or (\n"
            "        min(plain.consumer_risk, plain.producer_risk) >= _PLAIN_FLOOR\n"
        ),
        tests=("test_assurance_global_risks",),
        origin="defect 12 of ADR-0489",
        meaning=(
            "the lot risks are P(accept) - P(accept and conform) in every case, so a "
            "risk of 1e-23 is reported as 1.3e-13"
        ),
    ),
    Mutant(
        name="adr0489_lot_leaving_consumer_risk_by_subtraction",
        path="uncertis/engineering/risk/lot/correlated.py",
        old="    if consumer < _CANCELLATION * acc.value or consumer <= e_c:\n",
        new="    if False:\n",
        tests=("test_assurance_global_risks",),
        origin="defect 12 of ADR-0489",
        meaning=(
            "the consumer's risk of a block of several items stays a difference of "
            "rectangle probabilities when that difference cancels"
        ),
    ),
    Mutant(
        name="adr0489_lot_leaving_producer_risk_by_subtraction",
        path="uncertis/engineering/risk/lot/correlated.py",
        old="    if producer < _CANCELLATION * conf.value or producer <= e_p:\n",
        new="    if False:\n",
        tests=("test_assurance_global_risks",),
        origin="defect 12 of ADR-0489",
        meaning=(
            "the producer's risk of a block of several items stays a difference of "
            "rectangle probabilities when that difference cancels"
        ),
    ),
    Mutant(
        name="adr0489_lot_single_item_block_plain_integrals",
        path="uncertis/engineering/risk/lot/correlated.py",
        old=(
            "        small = min(plain.consumer_risk, plain.producer_risk) < "
            "_DIRECT_FLOOR\n"
        ),
        new="        small = False\n",
        tests=("test_assurance_global_risks",),
        origin="defect 12 of ADR-0489",
        meaning=(
            "a block of one item takes its risks from the plain integrals with an "
            "absolute tolerance, whatever their size"
        ),
    ),
    Mutant(
        name="adr0489_lot_tail_window_cut_at_seven_and_a_half",
        path="uncertis/engineering/risk/lot/correlated.py",
        old=("    if wide:\n        a = max(a, -_TRUNCATION if b >= 0.0"),
        new=("    if False:\n        a = max(a, -_TRUNCATION if b >= 0.0"),
        tests=("test_assurance_global_risks",),
        origin="defect 12 of ADR-0489",
        meaning=(
            "a region far in a tail is cut at 7.5 standard deviations instead of "
            "keeping its whole mass in the window"
        ),
    ),
    Mutant(
        name="adr0489_polyhedron_box_risk_not_from_side_complements",
        path="uncertis/engineering/risk/regions/polyhedron.py",
        old=(
            "    box = _box_split(tolerance_region.normals, tolerance_region.offsets, "
            "m, s)\n"
            "    if box is not None:\n"
        ),
        new=("    box = None\n    if box is not None:\n"),
        tests=("test_assurance_conformity_tails", "test_assurance_polyhedron_tails"),
        origin="defect 10 of ADR-0489",
        meaning=(
            "the consumer's risk of a box under an uncorrelated law is 1 - P of the "
            "lattice estimate, so it is off by 1.2e-5 relative at L = 6 and 1.1e-16 "
            "for 2.5e-15 at L = 8"
        ),
    ),
    Mutant(
        name="adr0489_ellipsoid_global_plain_rule_always_accepted",
        path="uncertis/engineering/risk/regions/ellipsoid_global.py",
        old=("    if radial_order < _PLAIN_ORDER:\n        return True\n"),
        new="    return True\n",
        tests=("test_assurance_global_risks", "test_risk_conformity_ellipsoid_global"),
        origin="defect 14 of ADR-0489",
        meaning=(
            "the fixed-node polar rule is always kept, so a disc of radius 7 in the "
            "tail reports 3.74e-12 for 7.61e-12 with converged=True"
        ),
    ),
    Mutant(
        name="adr0489_ellipsoid_global_converged_without_relative_check",
        path="uncertis/engineering/risk/regions/ellipsoid_global.py",
        old="    settled = all(\n",
        new="    settled = True or all(\n",
        tests=("test_assurance_global_risks", "test_risk_conformity_ellipsoid_global"),
        origin="defect 14 of ADR-0489",
        meaning=(
            "converged is reported without comparing the radial and series error "
            "estimates with the risk, so an absolute figure of 5e-14 certifies a risk "
            "of 1e-18"
        ),
    ),
    Mutant(
        name="adr0490_collision_probability_length_scale_not_removed",
        path="uncertis/engineering/aerospace/conjunction.py",
        old=(
            "    if -_ORDINARY_VARIANCE_EXPONENT <= exponent <= "
            "_ORDINARY_VARIANCE_EXPONENT:\n"
            "        return miss, cov, radius\n"
        ),
        new=("    if True:\n        return miss, cov, radius\n"),
        tests=("test_assurance_aerospace_checks",),
        origin="defect 1 of ADR-0490",
        meaning=(
            "plane data of extreme length scale are not rescaled by a power of two, "
            "so the determinant overflows and the probability is 0 with converged=True"
        ),
    ),
    Mutant(
        name="adr0490_exact_error_estimate_ignores_chord_rounding",
        path="uncertis/engineering/aerospace/conjunction.py",
        old=(
            "                _chord_rounding_allowance(miss, cov, radius, "
            "probability),\n"
        ),
        new="                0.0,\n",
        tests=("test_assurance_aerospace_checks",),
        origin="defect 4 of ADR-0490",
        meaning=(
            "the error estimate of the exact method measures only the quadrature "
            "truncation and is 377 times too small for a small disc"
        ),
    ),
    Mutant(
        name="adr0490_coast_arc_energy_drift_unchecked",
        path="uncertis/engineering/aerospace/ascent.py",
        old="    if limit is not None:\n",
        new="    if False:\n",
        tests=("test_assurance_aerospace_checks",),
        origin="defect 2 of ADR-0490",
        meaning=(
            "a coarse step of the fixed-step RK4 arc is accepted without a message "
            "although the energy drifts by tens of percent"
        ),
    ),
    Mutant(
        name="adr0490_rocket_equation_quotient_of_masses",
        path="uncertis/engineering/aerospace/ascent.py",
        old=(
            "    logarithm = math.log1p(excess) if excess < 1.0 else math.log(m0 / "
            "mf)\n"
        ),
        new="    logarithm = math.log(m0 / mf)\n",
        tests=("test_assurance_aerospace_checks",),
        origin="defect 5 of ADR-0490",
        meaning=(
            "the logarithm of m0 / mf is taken of a quotient that rounds to a "
            "multiple of 2^-52, so the delta v of nearby masses is off by 2%"
        ),
    ),
    Mutant(
        name="adr0490_vertical_burn_bracket_by_cancellation",
        path="uncertis/engineering/aerospace/ascent.py",
        old="    if x >= 0.25:\n",
        new="    if True:\n",
        tests=("test_assurance_aerospace_checks",),
        origin="defect 5 of ADR-0490",
        meaning=(
            "(1 - x) ln(1 - x) + x subtracts numbers of size x to leave x^2 / 2, so "
            "the altitude at x = 1e-16 is off by 147%"
        ),
    ),
    Mutant(
        name="adr0490_area_mach_log_minus_linear_by_cancellation",
        path="uncertis/engineering/aerospace/liquid_engine.py",
        old="    if z >= 0.25:\n",
        new="    if True:\n",
        tests=("test_assurance_aerospace_checks",),
        origin="defect 5 of ADR-0490",
        meaning=(
            "ln(1 + z) - z is computed directly for a small z, which cancels near the "
            "sonic point"
        ),
    ),
    Mutant(
        name="adr0490_area_mach_offset_not_used_near_the_sonic_point",
        path="uncertis/engineering/aerospace/liquid_engine.py",
        old=("    if x >= 0.5:\n        return _log_area_ratio(g, 1.0 + x)\n"),
        new=("    if True:\n        return _log_area_ratio(g, 1.0 + x)\n"),
        tests=("test_assurance_aerospace_checks",),
        origin="defect 5 of ADR-0490",
        meaning=(
            "ln(A / A*) is formed from M = 1 + x, which rounds to a multiple of "
            "2.2e-16, so the excess M - 1 is off by 94% at an area ratio of 1 + 1e-14"
        ),
    ),
    Mutant(
        name="adr0490_area_mach_absolute_residual_tolerance",
        path="uncertis/engineering/aerospace/liquid_engine.py",
        old="    allowed = tol * min(1.0, target)\n",
        new="    allowed = tol\n",
        tests=("test_assurance_aerospace_checks",),
        origin="defect 5 of ADR-0490",
        meaning=(
            "the tolerance on the residual is absolute, which is loose near the sonic "
            "point where the residual itself is of size 1e-14"
        ),
    ),
    Mutant(
        name="adr0490_solid_motor_separation_not_listed",
        path="uncertis/engineering/aerospace/solid_motor.py",
        old="    if ambient > 0.0 and exit_pressure < SUMMERFIELD_RATIO * ambient:\n",
        new="    if False:\n",
        tests=("test_assurance_aerospace_checks",),
        origin="defect 3 of ADR-0490",
        meaning=(
            "an exit pressure below the separation limit is not listed in flow_warnings"
        ),
    ),
    Mutant(
        name="adr0490_solid_motor_negative_thrust_not_listed",
        path="uncertis/engineering/aerospace/solid_motor.py",
        old="    if thrusts[peak] < 0.0:\n",
        new="    if False:\n",
        tests=("test_assurance_aerospace_checks",),
        origin="defect 3 of ADR-0490",
        meaning=(
            "a negative ideal thrust at the peak chamber pressure is not listed in "
            "flow_warnings"
        ),
    ),
    Mutant(
        name="adr0490_solid_motor_no_nozzle_flow_warning",
        path="uncertis/engineering/aerospace/solid_motor.py",
        old=("    if entries:\n        warnings.warn(\n"),
        new=("    if False:\n        warnings.warn(\n"),
        tests=("test_assurance_aerospace_checks",),
        origin="defect 3 of ADR-0490",
        meaning="a run with an over-expanded nozzle issues no NozzleFlowWarning",
    ),
    Mutant(
        name="adr0490_entry_extended_atmosphere_not_flagged",
        path="uncertis/engineering/aerospace/entry.py",
        old="            extension_used = True\n",
        new="            extension_used = False\n",
        tests=("test_assurance_aerospace_checks",),
        origin="defect 6 of ADR-0490",
        meaning=(
            "an entry run above 86 km looks like a run in the standard atmosphere "
            "because EntryResult carries no flag"
        ),
    ),
    Mutant(
        name="adr0491_nelder_mead_no_confirming_restart",
        path="uncertis/numerics/optimize/unconstrained/nelder_mead.py",
        old=(
            "        claimed = (point, value)\n"
            "        centre = point\n"
            "        restarts += 1\n"
        ),
        new=(
            "        return OptimizationResult(\n"
            "            point, value, math.nan, iterations, counter[0], True, "
            '"simplex tolerance met"\n'
            "        )\n"
        ),
        tests=("test_assurance_nelder_mead",),
        origin="defect 1 of ADR-0491",
        meaning=(
            "the first met simplex tolerance is returned as converged, so Beale's "
            "function from (-2, 3) reports convergence at x = -1.6e6 where no "
            "minimiser exists"
        ),
    ),
    Mutant(
        name="adr0491_nelder_mead_restart_point_not_compared",
        path="uncertis/numerics/optimize/unconstrained/nelder_mead.py",
        old="            if same_value and displacement <= point_tolerance:\n",
        new="            if same_value:\n",
        tests=("test_assurance_nelder_mead",),
        origin="defect 1 of ADR-0491",
        meaning=(
            "a restart that reproduces the objective value confirms the result "
            "although the point has moved, so a valley without a minimiser is accepted"
        ),
    ),
    Mutant(
        name="adr0491_nelder_mead_restart_value_not_compared",
        path="uncertis/numerics/optimize/unconstrained/nelder_mead.py",
        old="            if same_value and displacement <= point_tolerance:\n",
        new="            if displacement <= point_tolerance:\n",
        tests=("test_assurance_nelder_mead",),
        origin="defect 1 of ADR-0491",
        meaning=(
            "a restart that reproduces the point confirms the result although the "
            "objective value has changed"
        ),
    ),
    Mutant(
        name="adr0491_nelder_mead_restart_budget_not_reported",
        path="uncertis/numerics/optimize/unconstrained/nelder_mead.py",
        old='        if claimed is not None and status == "limit":\n',
        new="        if False:\n",
        tests=("test_assurance_nelder_mead",),
        origin="defect 1 of ADR-0491",
        meaning=(
            "the end of the evaluation budget during a restart is reported as an "
            "ordinary limit, not as an unconfirmed tolerance with the best point seen"
        ),
    ),
    Mutant(
        name="adr0492_qp_start_row_near_the_start_taken_as_active",
        path="uncertis/numerics/optimize/convex/inequality_qp.py",
        old="        active = -band <= slack <= 8.0 * _EPS * terms\n",
        new="        active = abs(slack) <= band\n",
        tests=("test_assurance_convex_qp_scale", "test_case_b2_elastic_bar"),
        origin="defect 1 of ADR-0492",
        meaning=(
            "a row whose slack at the start is only within the feasibility band is "
            "taken into the working set and keeps that slack to the end, so a step of "
            "size 1e-10 is wrong by 6e-10"
        ),
    ),
    Mutant(
        name="adr0492_bfgs_noise_not_read_at_the_gradient_exit",
        path="uncertis/numerics/optimize/unconstrained/bfgs.py",
        old="            if not first_update and predicted <= stated:\n",
        new="            if False:\n",
        tests=("test_assurance_objective_noise",),
        origin="defect 2 of ADR-0492",
        meaning=(
            "a step below the step tolerance with a relative gradient above eps^(1/3) "
            "is not accepted when the predicted decrease is below the stated rounding "
            "error of the objective"
        ),
    ),
    Mutant(
        name="adr0492_bfgs_noise_not_read_at_the_line_search_exit",
        path="uncertis/numerics/optimize/unconstrained/bfgs.py",
        old="                if modelled and predicted <= stated:\n",
        new="                if False:\n",
        tests=("test_assurance_objective_noise",),
        origin="defect 2 of ADR-0492",
        meaning=(
            "a line search that finds no decrease is not accepted when the predicted "
            "decrease is below the stated rounding error of the objective"
        ),
    ),
    Mutant(
        name="adr0492_bfgs_noise_accepted_before_any_curvature_update",
        path="uncertis/numerics/optimize/unconstrained/bfgs.py",
        old="            if not first_update and predicted <= stated:\n",
        new="            if predicted <= stated:\n",
        tests=("test_assurance_objective_noise",),
        origin="defect 2 of ADR-0492",
        meaning=(
            "a stated rounding error is accepted before the model has received a "
            "curvature update, so an objective that is unbounded below is certified"
        ),
    ),
    Mutant(
        name="adr0492_bfgs_line_search_noise_accepted_before_any_curvature_update",
        path="uncertis/numerics/optimize/unconstrained/bfgs.py",
        old="                if modelled and predicted <= stated:\n",
        new="                if predicted <= stated:\n",
        tests=("test_assurance_objective_noise",),
        origin="defect 2 of ADR-0492",
        meaning=(
            "a failed line search is accepted on a stated rounding error before the "
            "model has received a curvature update"
        ),
    ),
    Mutant(
        name="adr0492_gaussian_process_fit_states_no_objective_noise",
        path="uncertis/uq/surrogates/gaussian_process.py",
        old=(
            "                            None if regularization is None else "
            "stated_noise\n"
        ),
        new="                            None\n",
        tests=("test_assurance_objective_noise", "test_gp_regularization"),
        origin="defect 2 of ADR-0492",
        meaning=(
            "the regularized Gaussian-process fit does not state the rounding noise "
            "of its objective, so BFGS refuses a fit that sits at the resolution of "
            "the objective"
        ),
    ),
    Mutant(
        name="adr0494_normal_cdf_argument_rounding_uncorrected",
        path="uncertis/core/_scalar.py",
        old=(
            "            value -= _TWO_OVER_SQRT_PI * math.exp(-product * product) * "
            "offset\n"
        ),
        new="            pass\n",
        tests=("test_assurance_core_remainder",),
        origin="defect 1 of ADR-0494",
        meaning=(
            "normal_cdf evaluates erfc at the once-rounded argument without the "
            "first-order correction, so it loses three digits in the lower tail "
            "(1.2e-13 at z = -30)"
        ),
    ),
    Mutant(
        name="adr0494_is_admissible_floor_of_one",
        path="uncertis/core/scales.py",
        old="        return abs(u - v) <= rtol * scale\n",
        new="        return abs(u - v) <= rtol * max(1.0, abs(u), abs(v))\n",
        tests=("test_assurance_core_remainder",),
        origin="defect 2 of ADR-0494",
        meaning=(
            "the comparison has an absolute floor of rtol, so a wrong map of values "
            "near 1e-20 is accepted and the decision depends on the unit"
        ),
    ),
    Mutant(
        name="adr0494_running_moments_central_sums_in_data_units",
        path="uncertis/stats/descriptive/streaming.py",
        old=(
            "        if self._sexp or not -_MOMENT_FAST_LIMIT < offset < "
            "_MOMENT_FAST_LIMIT:\n"
            "            delta = self._scaled_offset(x) - self._mean\n"
            "        elif self._m2 == 0.0 and offset != 0.0 and abs(offset) < "
            "_MOMENT_SMALL_LIMIT:\n"
            "            delta = self._scaled_offset(x) - self._mean\n"
            "        else:\n"
            "            delta = offset - self._mean\n"
        ),
        new="        delta = offset - self._mean\n",
        tests=("test_assurance_core_remainder", "test_streaming_state"),
        origin="defect 4 of ADR-0494",
        meaning=(
            "the central sums are kept in the unit of the data, so the variance of "
            "values near 1e160 is inf and near 1e-160 is wrong by 5.6e-6"
        ),
    ),
    Mutant(
        name="adr0494_running_moments_scale_not_raised_for_a_late_outlier",
        path="uncertis/stats/descriptive/streaming.py",
        old="            elif exponent - self._sexp > _MOMENT_REBASE_LIMIT:\n",
        new="            elif False:\n",
        tests=("test_assurance_core_remainder", "test_streaming_state"),
        origin="defect 4 of ADR-0494",
        meaning=(
            "the unit of the central sums is not moved up when a later offset exceeds "
            "it by more than 2^128, so the fourth powers overflow"
        ),
    ),
    Mutant(
        name="adr0494_running_moments_merge_in_data_units",
        path="uncertis/stats/descriptive/streaming.py",
        old="            exponent = self._merge_exponent(other)\n",
        new="            exponent = 0\n",
        tests=("test_assurance_core_remainder", "test_streaming_state"),
        origin="defect 4 of ADR-0494",
        meaning=(
            "merge does not bring both sides to a common exponent, so merged "
            "accumulators of extreme data lose or overflow their sums"
        ),
    ),
    Mutant(
        name="adr0494_running_moments_mean_of_extremes_overflows",
        path="uncertis/stats/descriptive/streaming.py",
        old=(
            "                value = 2.0 * (0.5 * self._shift + _rescale(self._mean, "
            "self._sexp - 1))\n"
        ),
        new="                value = self._shift + _rescale(self._mean, self._sexp)\n",
        tests=("test_assurance_core_remainder", "test_streaming_state"),
        origin="defect 4 of ADR-0494",
        meaning=(
            "the mean of the two values +-max of binary64 is -inf because shift plus "
            "mean overflows"
        ),
    ),
    Mutant(
        name="adr0494_running_moments_standard_deviation_through_variance",
        path="uncertis/stats/descriptive/streaming.py",
        old=(
            "        scaled = math.sqrt(max(self._m2, 0.0) / (self._count - "
            "checked))\n"
            "        return _rescale(scaled, self._sexp) if self._sexp else scaled\n"
        ),
        new="        return math.sqrt(self.variance(ddof=ddof))\n",
        tests=("test_assurance_core_remainder", "test_streaming_state"),
        origin="defect 4 of ADR-0494",
        meaning=(
            "the standard deviation is the root of the variance in the unit of the "
            "data, so it is inf when the variance overflows although the deviation is "
            "representable"
        ),
    ),
    Mutant(
        name="adr0494_running_moments_overflowing_variance_returned_as_inf",
        path="uncertis/stats/descriptive/streaming.py",
        old="        if math.isinf(result) and math.isfinite(value):\n",
        new="        if False:\n",
        tests=("test_assurance_core_remainder", "test_streaming_state"),
        origin="defect 4 of ADR-0494",
        meaning=(
            "a variance that exceeds the largest double is returned as inf instead of "
            "refused"
        ),
    ),
    Mutant(
        name="adr0494_running_moments_state_without_scale_exponent",
        path="uncertis/stats/descriptive/streaming.py",
        old=(
            '        if self._sexp:\n            state["scale_exponent"] = self._sexp\n'
        ),
        new=('        if False:\n            state["scale_exponent"] = self._sexp\n'),
        tests=("test_assurance_core_remainder", "test_streaming_state"),
        origin="defect 4 of ADR-0494",
        meaning=(
            "a saved state of extreme data does not record the exponent of its scaled "
            "sums, so it restores in the wrong unit"
        ),
    ),
    Mutant(
        name="adr0494_weighted_moments_state_without_scaled_sums",
        path="uncertis/stats/descriptive/streaming.py",
        old=(
            "        if self._wexp:\n"
            '            state["weight_exponent"] = self._wexp\n'
        ),
        new=('        if False:\n            state["weight_exponent"] = self._wexp\n'),
        tests=("test_assurance_core_remainder", "test_streaming_state"),
        origin="defect 5 of ADR-0494",
        meaning=(
            "a saved weighted accumulator writes only the sums in the unit of the "
            "weights, so weights near 1e-170 restore with a zero sum of squares"
        ),
    ),
    Mutant(
        name="adr0494_weighted_moments_partial_scale_fields_accepted",
        path="uncertis/stats/descriptive/streaming.py",
        old=(
            "                if name not in extras:\n"
            "                    raise reader.refuse(\n"
        ),
        new=("                if False:\n                    raise reader.refuse(\n"),
        tests=("test_assurance_core_remainder", "test_streaming_state"),
        origin="defect 5 of ADR-0494",
        meaning=(
            "a saved state with some of the four weight-scale fields but not all is "
            "loaded instead of refused"
        ),
    ),
    Mutant(
        name="adr0494_linear_model_exact_fit_from_rounding_noise",
        path="uncertis/stats/inference/regression/linear_models.py",
        old=(
            "    exact_fit = rss <= (_EXACT_FIT_EPSILONS * _EPSILON) ** 2 * "
            "math.fsum(\n"
        ),
        new=(
            "    exact_fit = False and rss <= (_EXACT_FIT_EPSILONS * _EPSILON) ** 2 * "
            "math.fsum(\n"
        ),
        tests=("test_assurance_core_remainder", "test_assurance_regression_scale"),
        origin="defect 6 of ADR-0494",
        meaning=(
            "an exactly consistent fit is reported from the rounding noise of the "
            "residuals, giving t values of 4e15 and Cook's distances of 2.31 for data "
            "that lie on a line"
        ),
    ),
    Mutant(
        name="adr0494_linear_model_exact_fit_coefficient_below_resolution",
        path="uncertis/stats/inference/regression/linear_models.py",
        old=(
            "    if abs(estimate) * column_peak <= _EXACT_FIT_EPSILONS * _EPSILON * "
            "response_peak:\n"
        ),
        new="    if False:\n",
        tests=("test_assurance_core_remainder", "test_assurance_regression_scale"),
        origin="defect 6 of ADR-0494",
        meaning=(
            "a coefficient that is zero to the resolution of the data gets t = inf "
            "instead of t = 0, p = 1"
        ),
    ),
    Mutant(
        name="adr0495_polyhedron_face_wise_complement_never_used",
        path="uncertis/engineering/risk/regions/polyhedron.py",
        old="_TAIL_TRIGGER_PLANE = 1e-9\n",
        new="_TAIL_TRIGGER_PLANE = 1e300\n",
        tests=(
            "test_assurance_polyhedron_tails.HalfSpaceTails",
            "test_assurance_polyhedron_tails.PolygonTails",
        ),
        origin="defect 1 of ADR-0495",
        meaning=(
            "the risk of a planar polyhedron stays 1 - P of a lattice estimate, so "
            "a risk of 1.9e-13 is returned as 0.0"
        ),
    ),
    Mutant(
        name="adr0495_polyhedron_upper_bound_is_the_largest_tail",
        path="uncertis/engineering/risk/regions/polyhedron.py",
        old="    upper = min(math.fsum(tails), 1.0)\n",
        new="    upper = min(max(tails), 1.0)\n",
        tests=("test_assurance_polyhedron_tails.FourDimensions",),
        origin="defect 1 of ADR-0495",
        meaning=(
            "the upper bound of the risk is the largest tail of a face instead of "
            "the sum, so the value returned for four components is below the risk"
        ),
    ),
    Mutant(
        name="adr0495_polyhedron_four_components_keep_the_difference",
        path="uncertis/engineering/risk/regions/polyhedron.py",
        old="    elif resolution > k_trigger * risk:\n",
        new="    elif False:\n",
        tests=("test_assurance_polyhedron_tails.FourDimensions",),
        origin="defect 1 of ADR-0495",
        meaning=(
            "for four and more components the lattice difference is returned in "
            "the tail, 3.5e-13 for a risk of 1.4e-10"
        ),
    ),
    Mutant(
        name="adr0495_polyhedron_global_risk_not_held_in_its_bounds",
        path="uncertis/engineering/risk/regions/polyhedron.py",
        old="        inside = min(max(value, bounds[0]), bounds[1])\n",
        new="        inside = value\n",
        tests=("test_assurance_polyhedron_tails.GlobalRiskBounds",),
        origin="defect 3 of ADR-0495",
        meaning=(
            "a global risk is the difference of two lattice estimates and can be "
            "negative (-1.9e-9 for a risk of 7.3e-17)"
        ),
    ),
    Mutant(
        name="adr0495_polyhedron_global_error_zero_where_the_lattice_is_blind",
        path="uncertis/engineering/risk/regions/polyhedron.py",
        old="        if bounds[1] < floor:\n            return inside, width\n",
        new="        if False:\n            return inside, width\n",
        tests=("test_assurance_polyhedron_tails.GlobalRiskBounds",),
        origin="defect 3 of ADR-0495",
        meaning=(
            "a risk below one over the number of lattice points keeps the standard "
            "error of the lattice, which is zero although the value is wrong"
        ),
    ),
    Mutant(
        name="adr0495_ellipsoid_global_negative_difference_returned",
        path="uncertis/engineering/risk/regions/ellipsoid_global.py",
        old="            max(0.0, plain_producer),\n",
        new="            plain_producer,\n",
        tests=("test_assurance_ellipsoid_wide_acceptance.NoNegativeRiskTests",),
        origin="defect 4 of ADR-0495",
        meaning=(
            "a difference that the plain rule makes negative is returned as the "
            "producer's risk (-0.046 at a radial order of 6)"
        ),
    ),
    Mutant(
        name="adr0496_lot_producer_piece_true_value_before_the_reading",
        path="uncertis/engineering/risk/lot/correlated.py",
        old=(
            "            first = [2 * i, 2 * i + 1] if consumer else "
            "[2 * i + 1, 2 * i]\n"
        ),
        new="            first = [2 * i, 2 * i + 1]\n",
        tests=("test_assurance_global_risks.LotGlobalRisksFarTail",),
        origin="defect 1 of ADR-0496",
        meaning=(
            "a piece of the producer's risk integrates the true value over the "
            "whole tolerance interval before the reading, so the rule has no node "
            "near the limit and returns 6e-21 for 1.47e-15"
        ),
    ),
    Mutant(
        name="adr0496_lot_producer_pieces_only_below_1e_8",
        path="uncertis/engineering/risk/lot/correlated.py",
        old="    if producer < _CANCELLATION * conf.value or producer <= e_p:\n",
        new=(
            "    if producer < min(_CANCELLATION * conf.value, 1e-8) "
            "or producer <= e_p:\n"
        ),
        tests=("test_assurance_global_risks.LotGlobalRisksFarTail",),
        origin="defect 2 of ADR-0496",
        meaning=(
            "a producer's risk between 1e-8 and a ten-thousandth of its minuend "
            "stays a difference of rectangle probabilities, off by 4.2e-6 "
            "relative at 1.55e-8"
        ),
    ),
    Mutant(
        name="adr0496_lot_consumer_pieces_only_below_1e_8",
        path="uncertis/engineering/risk/lot/correlated.py",
        old="    if consumer < _CANCELLATION * acc.value or consumer <= e_c:\n",
        new=(
            "    if consumer < min(_CANCELLATION * acc.value, 1e-8) "
            "or consumer <= e_c:\n"
        ),
        tests=("test_assurance_global_risks.CorrelatedPairRisks",),
        origin="defect 2 of ADR-0496",
        meaning=(
            "a consumer's risk between 1e-8 and a ten-thousandth of its minuend "
            "stays a difference of rectangle probabilities, off by 1.9e-7 "
            "relative at 3.4e-7"
        ),
    ),
    Mutant(
        name="adr0496_lot_window_of_the_rule_not_in_the_error",
        path="uncertis/engineering/risk/lot/correlated.py",
        old="    return _WINDOW_LOSS * levels\n",
        new="    return 0.0\n",
        tests=("test_assurance_global_risks.LotDifferenceErrorEstimate",),
        origin="defect 3 of ADR-0496",
        meaning=(
            "the error of a difference of rectangle probabilities omits the mass "
            "outside the windows of the rule: 2.1e-15 stated for an error of 9.7e-14"
        ),
    ),
    Mutant(
        name="adr0496_lot_leaving_item_behind_the_items_before_it",
        path="uncertis/engineering/risk/lot/correlated.py",
        old="            order = first + [a for a in range(2 * m) if a not in first]\n",
        new="            order = [*range(2 * i), *first, *range(2 * i + 2, 2 * m)]\n",
        tests=("test_assurance_global_risks.CorrelatedPairRisks",),
        origin="defect 3 of ADR-0496",
        meaning=(
            "the item that leaves its interval is integrated behind the items before "
            "it, whose levels are cut at 7.5 standard deviations: a correlation of "
            "0.5 with limits at 9 loses 1.5e-4 of the consumer's risk"
        ),
    ),
    Mutant(
        name="adr0496_lot_free_coordinate_kept_in_the_piece",
        path="uncertis/engineering/risk/lot/correlated.py",
        old=(
            "            order = [a for a in order if lower[a] > -math.inf or "
            "upper[a] < math.inf]\n"
        ),
        new="",
        tests=(
            "test_assurance_global_risks.CorrelatedPairRisks",
            "test_assurance_global_risks.LotGlobalRisksFarTail",
        ),
        origin="decision 4 of ADR-0496",
        meaning=(
            "a coordinate without a limit stays in the vector of a piece and takes "
            "a level of the nested rule instead of being integrated exactly"
        ),
    ),
    Mutant(
        name="adr0496_lot_sum_always_replaces_the_difference",
        path="uncertis/engineering/risk/lot/correlated.py",
        old="        if e_pieces <= e_c or consumer <= e_c:\n",
        new="        if True:\n",
        tests=("test_assurance_global_risks.BlockRuleSelection",),
        origin="decision 2 of ADR-0496",
        meaning=(
            "the sum over disjoint regions replaces the difference even when its "
            "stated error is the larger of the two"
        ),
    ),
    Mutant(
        name="adr0496_lot_unresolved_difference_kept",
        path="uncertis/engineering/risk/lot/correlated.py",
        old="        if e_pieces <= e_p or producer <= e_p:\n",
        new="        if e_pieces <= e_p:\n",
        tests=("test_assurance_global_risks.BlockRuleSelection",),
        origin="decision 2 of ADR-0496",
        meaning=(
            "a difference that does not exceed its own error is returned because "
            "the sum states a larger error"
        ),
    ),
    Mutant(
        name="adr0496_lot_tail_window_not_in_the_error_of_a_piece",
        path="uncertis/engineering/risk/lot/correlated.py",
        old=(
            "                error += _TAIL_WINDOW_LOSS * (piece.dimension - 1) * "
            "piece.value\n"
        ),
        new="                pass\n",
        tests=("test_assurance_global_risks.LotGlobalRisksFarTail",),
        origin="defect 4 of ADR-0496",
        meaning=(
            "the error of a region in a tail is the comparison of two orders alone, "
            "a tenth or less of the true error of 1e-13 relative"
        ),
    ),
    Mutant(
        name="adr0496_box_window_not_wide",
        path="uncertis/engineering/risk/lot/correlated.py",
        old="        wide=True,\n        arrange=True,\n",
        new="        wide=False,\n        arrange=True,\n",
        tests=("test_assurance_box_tails",),
        origin="defect 6 of ADR-0496",
        meaning=(
            "a rectangle beyond 7.5 standard deviations has an empty window and "
            "the probability zero with the stated error zero"
        ),
    ),
    Mutant(
        name="adr0496_box_coordinates_in_the_given_order",
        path="uncertis/engineering/risk/lot/correlated.py",
        old="    return tail + [i for i in kept if not depth[i] > 0.0]\n",
        new="    return kept\n",
        tests=("test_assurance_box_tails",),
        origin="defect 7 of ADR-0496",
        meaning=(
            "a wide interval given before a correlated tail coordinate is cut at "
            "7.5 standard deviations of its own law and loses 3.7e-5 of the value"
        ),
    ),
    Mutant(
        name="adr0496_box_shallower_tail_first",
        path="uncertis/engineering/risk/lot/correlated.py",
        old="key=depth.__getitem__, reverse=True\n",
        new="key=depth.__getitem__, reverse=False\n",
        tests=("test_assurance_box_tails",),
        origin="defect 7 of ADR-0496",
        meaning=(
            "of two tail coordinates the one nearer to the mean is integrated "
            "first and its window misses the mass that goes with the deeper one"
        ),
    ),
    Mutant(
        name="adr0496_box_free_coordinate_kept",
        path="uncertis/engineering/risk/lot/correlated.py",
        old=(
            "    kept = [i for i in range(len(scale)) if lower[i] > -math.inf or "
            "upper[i] < math.inf]\n"
        ),
        new="    kept = list(range(len(scale)))\n",
        tests=("test_assurance_box_tails",),
        origin="defect 6 of ADR-0496",
        meaning=(
            "a coordinate without a limit is integrated by the rule instead of "
            "being left out, with the window and the error of a level"
        ),
    ),
    Mutant(
        name="adr0496_box_window_mass_not_in_the_error",
        path="uncertis/engineering/risk/lot/correlated.py",
        old="            error += _outside_window(",
        new="            error += 0.0 * _outside_window(",
        tests=("test_assurance_box_tails",),
        origin="defect 8 of ADR-0496",
        meaning=(
            "a square of half width 9 is 6.4e-14 below one and states an error "
            "of 6.7e-16"
        ),
    ),
    Mutant(
        name="adr0496_box_lower_side_of_the_window_not_bounded",
        path="uncertis/engineering/risk/lot/correlated.py",
        old="            outside += _interval_mass(a, lo)\n",
        new="            outside += 0.0\n",
        tests=("test_assurance_box_tails",),
        origin="defect 8 of ADR-0496",
        meaning="the bound counts the mass above the window and not the mass below",
    ),
    Mutant(
        name="adr0496_box_inner_levels_not_bounded",
        path="uncertis/engineering/risk/lot/correlated.py",
        old="        return outside + half * total / _SQRT_2PI\n",
        new="        return outside\n",
        tests=("test_assurance_box_tails",),
        origin="defect 8 of ADR-0496",
        meaning=(
            "the bound of the omitted mass covers the first level only, half of "
            "the error of a wide cube in three coordinates"
        ),
    ),
    Mutant(
        name="adr0496_lot_unresolved_consumer_difference_kept",
        path="uncertis/engineering/risk/lot/correlated.py",
        old="    if consumer < _CANCELLATION * acc.value or consumer <= e_c:\n",
        new="    if consumer < _CANCELLATION * acc.value:\n",
        tests=("test_assurance_global_risks.UnresolvedBlockDifference",),
        origin="defect 5 of ADR-0496",
        meaning=(
            "a consumer's risk of three items that is not above its stated error "
            "stays a difference, 25 per cent low with guard bands"
        ),
    ),
    Mutant(
        name="adr0496_lot_unresolved_producer_difference_kept",
        path="uncertis/engineering/risk/lot/correlated.py",
        old="    if producer < _CANCELLATION * conf.value or producer <= e_p:\n",
        new="    if producer < _CANCELLATION * conf.value:\n",
        tests=("test_assurance_global_risks.UnresolvedBlockDifference",),
        origin="defect 5 of ADR-0496",
        meaning=(
            "a producer's risk of three items that is not above its stated error "
            "stays a difference, 3.56e-4 for 5.99e-3"
        ),
    ),
    Mutant(
        name="adr0496_lot_plain_differences_returned_below_their_error",
        path="uncertis/engineering/risk/lot/correlated.py",
        old=(
            "        and min(plain.consumer_risk, plain.producer_risk) > "
            "plain.error_estimate\n"
        ),
        new="",
        tests=("test_assurance_global_risks.UnresolvedBlockDifference",),
        origin="defect 5 of ADR-0496",
        meaning=(
            "the differences of the whole lot are returned although one of them "
            "is not above the stated error of the result"
        ),
    ),
    Mutant(
        name="adr0497_dot_partial_sum_overflow_raised",
        path="uncertis/numerics/linalg/dense.py",
        old=(
            "    except (OverflowError, ValueError):\n"
            "        return _scaled_dot(left, right)\n"
        ),
        new=("    except ValueError:\n        return _scaled_dot(left, right)\n"),
        tests=("test_assurance_guard_overflow.DotOverflowTests",),
        origin="defect 1 of ADR-0497",
        meaning=(
            "an inner product whose partial sum leaves the double "
            "range raises OverflowError although the sum is "
            "representable"
        ),
    ),
    Mutant(
        name="adr0497_dot_opposite_overflows_raised",
        path="uncertis/numerics/linalg/dense.py",
        old=(
            "    except (OverflowError, ValueError):\n"
            "        return _scaled_dot(left, right)\n"
        ),
        new=("    except OverflowError:\n        return _scaled_dot(left, right)\n"),
        tests=("test_assurance_guard_overflow.DotOverflowTests",),
        origin="defect 1 of ADR-0497",
        meaning=(
            "two products beyond the range with opposite signs raise "
            "ValueError from the summation"
        ),
    ),
    Mutant(
        name="adr0497_dot_single_overflow_returned_as_infinite",
        path="uncertis/numerics/linalg/dense.py",
        old=(
            "    if math.isinf(total):\n"
            "        return _scaled_dot(left, right)\n"
            "    return total\n"
        ),
        new="    return total\n",
        tests=("test_assurance_guard_range_edge.SingleProductOverflow",),
        origin="defect 1 of ADR-0497",
        meaning=(
            "one product beyond the range makes a representable inner product infinite"
        ),
    ),
    Mutant(
        name="adr0497_scaled_dot_terms_not_shifted",
        path="uncertis/numerics/linalg/dense.py",
        old="math.ldexp(m, e - shift)",
        new="math.ldexp(m, e)",
        tests=(
            "test_assurance_guard_overflow.DotOverflowTests",
            "test_assurance_guard_range_edge.SingleProductOverflow",
        ),
        origin="defect 1 of ADR-0497",
        meaning=("the scaled inner product sums unscaled terms and overflows again"),
    ),
    Mutant(
        name="adr0497_triangular_row_not_reevaluated",
        path="uncertis/numerics/linalg/dense.py",
        old=(
            "    if math.isfinite(total):\n"
            "        return total\n"
            "    return _product_sum_at_the_range_edge(coefficients, "
            "values)\n"
        ),
        new="    return total\n",
        tests=(
            "test_assurance_guard_range_edge.TriangularSolveAtTheRangeEdge",
            "test_assurance_guard_linalg.SubnormalSystems",
        ),
        origin="defect 2 of ADR-0497",
        meaning=(
            "a row of a triangular solve that meets an overflowed "
            "component or an overflowing sum returns nan"
        ),
    ),
    Mutant(
        name="adr0497_triangular_zero_coefficient_times_infinity",
        path="uncertis/numerics/linalg/dense.py",
        old=(
            "        if c == 0.0:\n"
            "            continue\n"
            "        if math.isfinite(c) and math.isfinite(v):\n"
        ),
        new="        if math.isfinite(c) and math.isfinite(v):\n",
        tests=("test_assurance_guard_linalg.SubnormalSystems",),
        origin="defect 2 of ADR-0497",
        meaning=(
            "a zero coefficient times an overflowed component is nan, "
            "so one component beyond the range poisons the others"
        ),
    ),
    Mutant(
        name="adr0497_triangular_opposite_infinities_given_a_sign",
        path="uncertis/numerics/linalg/dense.py",
        old=("    if up and down:\n        return math.nan\n"),
        new="",
        tests=("test_assurance_guard_range_edge.TriangularSolveAtTheRangeEdge",),
        origin="defect 2 of ADR-0497",
        meaning=(
            "the difference of two overflowed components is returned as an infinity"
        ),
    ),
    Mutant(
        name="adr0497_bfgs_difference_error_squared",
        path="uncertis/numerics/optimize/unconstrained/bfgs.py",
        old="math.hypot(*(magnitude / h for h in difference_steps(z)))",
        new="math.sqrt(math.fsum((magnitude / h) ** 2 for h in difference_steps(z)))",
        tests=("test_assurance_guard_overflow.DifferenceGradientOverflowTests",),
        origin="defect 3 of ADR-0497",
        meaning=(
            "the rounding error of a difference gradient is squared "
            "out of range and the minimisation raises OverflowError"
        ),
    ),
    Mutant(
        name="adr0497_bfgs_infinite_slope_searched",
        path="uncertis/numerics/optimize/unconstrained/bfgs.py",
        old="        if math.isinf(slope):\n",
        new="        if False:\n",
        tests=("test_assurance_guard_overflow.DifferenceGradientOverflowTests",),
        origin="defect 3 of ADR-0497",
        meaning=(
            "a slope beyond the range goes to the line search and the "
            "failure is reported as a stall with an infinite predicted "
            "decrease"
        ),
    ),
    Mutant(
        name="adr0497_bfgs_infinite_difference_error_accepted",
        path="uncertis/numerics/optimize/unconstrained/bfgs.py",
        old=(
            "    if resolution is None or math.isfinite(resolution(x, "
            "value)):\n"
            "        return None\n"
        ),
        new=("    if True:\n        return None\n"),
        tests=("test_assurance_guard_overflow.DifferenceGradientOverflowTests",),
        origin="defect 3 of ADR-0497",
        meaning=(
            "an infinite rounding error of the difference gradient "
            "accepts any gradient as converged"
        ),
    ),
    Mutant(
        name="adr0497_manifold_lbfgs_subnormal_curvature_pair_stored",
        path="uncertis/numerics/optimize/manifold/lbfgs.py",
        old=("    if sy > threshold * ns * ny and math.isfinite(1.0 / sy):\n"),
        new="    if sy > threshold * ns * ny:\n",
        tests=("test_assurance_guard_overflow.LBFGSNonfiniteDirectionTests",),
        origin="defect 4 of ADR-0497",
        meaning=(
            "a pair whose curvature has no finite reciprocal is stored "
            "and the two-loop direction is nan"
        ),
    ),
    Mutant(
        name="adr0497_manifold_lbfgs_nonfinite_direction_projected",
        path="uncertis/numerics/optimize/manifold/lbfgs.py",
        old="            if all(math.isfinite(c) for c in d):\n",
        new="            if True:\n",
        tests=("test_assurance_guard_overflow.LBFGSNonfiniteDirectionTests",),
        origin="defect 4 of ADR-0497",
        meaning=(
            "a direction that is not finite is handed to the "
            "projection, which raises ValueError"
        ),
    ),
    Mutant(
        name="adr0497_restoration_nonfinite_entry_point_iterated",
        path="uncertis/numerics/optimize/constrained/filter_line_search.py",
        old="    if not usable and not success:\n",
        new="    if False and not success:\n",
        tests=("test_assurance_guard_constrained.RestorationNonFiniteReason",),
        origin="defect 5 of ADR-0497",
        meaning=(
            "a restoration that starts from values that are not finite "
            "ends without the reason that says so"
        ),
    ),
    Mutant(
        name="adr0497_restoration_nonfinite_trial_not_recorded",
        path="uncertis/numerics/optimize/constrained/filter_line_search.py",
        old=("            nonfinite = not _all_finite(new_resid, new_rows)\n"),
        new="            nonfinite = False\n",
        tests=("test_assurance_guard_constrained.RestorationNonFiniteReason",),
        origin="defect 5 of ADR-0497",
        meaning=(
            "a restoration that runs out of damping on trials that are "
            "not finite blames the damping"
        ),
    ),
    Mutant(
        name="adr0497_interior_point_nonfinite_product_refined",
        path="uncertis/numerics/optimize/constrained/interior_point.py",
        old=(
            "        if not all(math.isfinite(t) for t in terms):\n"
            "            return None\n"
        ),
        new=("        if False:\n            return None\n"),
        tests=("test_assurance_guard_constrained.InteriorPointOverflowingStep",),
        origin="defect 6 of ADR-0497",
        meaning=(
            "the refinement of an overflowed Newton step hands a nan "
            "residual to the solver, which raises ValueError"
        ),
    ),
    Mutant(
        name="adr0497_sparse_interior_point_nonfinite_solution_refined",
        path="uncertis/numerics/optimize/constrained/interior_point_sparse.py",
        old="        if all(math.isfinite(v) for v in z):\n",
        new="        if True:\n",
        tests=("test_assurance_guard_constrained.SparseInteriorPointOverflowingStep",),
        origin="defect 6 of ADR-0497",
        meaning=(
            "the sparse direct route multiplies the matrix by a "
            "solution that is not finite and raises ValueError"
        ),
    ),
    Mutant(
        name="adr0497_matrix_free_overflowing_right_hand_side_solved",
        path="uncertis/numerics/optimize/constrained/interior_point_sparse.py",
        old="        if not preconditioned_fits(rhs):\n",
        new="        if False:\n",
        tests=("test_assurance_guard_qp_overflow.MatrixFreeOverflow",),
        origin="defect 7 of ADR-0497",
        meaning=(
            "the matrix-free route preconditions a right-hand side "
            "beyond the range and the operator layer raises ValueError"
        ),
    ),
    Mutant(
        name="adr0497_equality_qp_nonfinite_solution_checked",
        path="uncertis/numerics/optimize/convex/equality_qp.py",
        old=("    if not all(math.isfinite(v) for v in (*x, *lam_kept)):\n"),
        new="    if False:\n",
        tests=("test_assurance_guard_qp_overflow.EqualityQPOverflow",),
        origin="defect 6 of ADR-0497",
        meaning=(
            "an equality-constrained QP whose solution overflows "
            "raises ValueError from the check of its residual"
        ),
    ),
    Mutant(
        name="adr0497_indefinite_solve_overflow_not_named",
        path="uncertis/numerics/linalg/kkt.py",
        old=(
            "    if not all(math.isfinite(v) for v in x):\n"
            "        raise SolutionOverflowError(\n"
        ),
        new=("    if False:\n        raise SolutionOverflowError(\n"),
        tests=(
            "test_assurance_guard_qp_overflow.LinearAlgebraOverflow",
            "test_assurance_guard_qp_overflow.EqualityQPOverflow",
        ),
        origin="defect 6 of ADR-0497",
        meaning=(
            "a symmetric indefinite solve whose solution overflows "
            "raises a ValueError about its right-hand side"
        ),
    ),
    Mutant(
        name="adr0497_convex_qp_overflowing_face_taken_further",
        path="uncertis/numerics/optimize/convex/inequality_qp.py",
        old=(
            '        if result.status == "nonfinite":\n'
            '            return _Face("breakdown", '
            'reason="solution_not_finite")\n'
        ),
        new="",
        tests=("test_assurance_guard_qp_overflow.ConvexQPOverflow",),
        origin="defect 6 of ADR-0497",
        meaning=(
            "a face whose solution overflows falls through to the "
            "eigenvalue route and the start is returned as the "
            "minimiser"
        ),
    ),
    Mutant(
        name="adr0497_sqp_overflowing_subproblem_retried",
        path="uncertis/numerics/optimize/constrained/sqp.py",
        old="                if _qp_not_finite(qp):\n",
        new="                if False:\n",
        tests=("test_assurance_guard_qp_overflow.SQPOverflow",),
        origin="defect 6 of ADR-0497",
        meaning=(
            "an SQP step whose subproblem overflows is retried with "
            "shifts and reported as a breakdown"
        ),
    ),
    Mutant(
        name="adr0497_provider_truth_value_entry_accepted",
        path="uncertis/numerics/autodiff/capabilities.py",
        old=(
            "        if isinstance(item, bool) or not isinstance(item, "
            "numbers.Real | Decimal):\n"
        ),
        new="        if not isinstance(item, numbers.Real | Decimal):\n",
        tests=("test_assurance_guard_linalg.NonNumericProductEntries",),
        origin="defect 8 of ADR-0497",
        meaning=(
            "a truth value inside the sequence a derivative callback "
            "returns is taken as the number one"
        ),
    ),
    Mutant(
        name="adr0497_provider_callback_entries_coerced",
        path="uncertis/numerics/autodiff/capabilities.py",
        old='            return _real_entries(raw, "the callback")\n',
        new="            return tuple(float(item) for item in raw)\n",
        tests=("test_assurance_guard_linalg.NonNumericProductEntries",),
        origin="defect 8 of ADR-0497",
        meaning=(
            "text inside the sequence a derivative callback returns is "
            "parsed as a number"
        ),
    ),
    Mutant(
        name="adr0497_difference_provider_entries_coerced",
        path="uncertis/numerics/autodiff/capabilities.py",
        old=('        out = list(_real_entries(result, "the value callback"))\n'),
        new="        out = [float(item) for item in result]\n",
        tests=("test_assurance_guard_linalg.NonNumericProductEntries",),
        origin="defect 8 of ADR-0497",
        meaning=(
            "text or a truth value returned by the value callback of a "
            "difference provider is parsed as a number"
        ),
    ),
    Mutant(
        name="adr0497_minres_qlp_zero_vector_norm_is_nan",
        path="uncertis/numerics/linalg/minres_qlp.py",
        old=("        if value == 0.0 and not any(vector):\n            return 0.0\n"),
        new="",
        tests=("test_assurance_guard_linalg.MinresQlpPreconditionedExactSolve",),
        origin="defect 9 of ADR-0497",
        meaning=(
            "the preconditioned norm of a zero residual is nan and an "
            "exactly solved system is reported as a breakdown"
        ),
    ),
    Mutant(
        name="adr0498_newton_accepts_without_the_step_test",
        path="uncertis/uq/gum/propagation.py",
        old=(
            "        converged = norm(current) <= tol * scale and size "
            "<= step_tol * scale\n"
        ),
        new="        converged = norm(current) <= tol * scale\n",
        tests=("test_assurance_guard_implicit_propagation.DivergedIterateTests",),
        origin="defect 1 of ADR-0498",
        meaning=(
            "a runaway Newton sequence passes the residual test scaled "
            "by its own iterate and is reported converged"
        ),
    ),
    Mutant(
        name="adr0498_newton_step_threshold_is_the_residual_tolerance",
        path="uncertis/uq/gum/propagation.py",
        old="    step_tol = math.sqrt(max(tol, 0.0))\n",
        new="    step_tol = tol\n",
        tests=("test_assurance_guard_implicit_propagation.ConvergingNeighbourTests",),
        origin="defect 1 of ADR-0498",
        meaning=(
            "the last step is held to the residual tolerance, so a "
            "linearly convergent double root stops later than "
            "documented"
        ),
    ),
    Mutant(
        name="adr0498_newton_overflow_escapes",
        path="uncertis/uq/gum/propagation.py",
        old=(
            "        except OverflowError:\n"
            '            diagnostic = "the Newton iterate left the '
            'double range"\n'
        ),
        new=(
            "        except ZeroDivisionError:\n"
            '            diagnostic = "the Newton iterate left the '
            'double range"\n'
        ),
        tests=("test_assurance_guard_implicit_propagation.OverflowingStepTests",),
        origin="defect 2 of ADR-0498",
        meaning=(
            "an overflow inside a Newton step raises instead of ending "
            "with an unresolved result"
        ),
    ),
    Mutant(
        name="adr0498_newton_nonfinite_iterate_accepted",
        path="uncertis/uq/gum/propagation.py",
        old=(
            "            if not all(math.isfinite(v) for v in "
            "candidate) or not all(\n"
            "                math.isfinite(float(v)) for v in trial\n"
            "            ):\n"
        ),
        new="            if False:\n",
        tests=("test_assurance_guard_implicit_propagation.OverflowingStepTests",),
        origin="defect 2 of ADR-0498",
        meaning="a non-finite iterate or residual replaces the last finite iterate",
    ),
    Mutant(
        name="adr0498_scale_scan_two_points",
        path="uncertis/uq/bayesian/nonnormal.py",
        old="_SCAN_MIN_POINTS = 5\n",
        new="_SCAN_MIN_POINTS = 2\n",
        tests=("test_assurance_guard_nonnormal_posterior.NarrowScalePriorTests",),
        origin="defect 3 of ADR-0498",
        meaning=(
            "a scale prior narrower than the scan step is scanned at "
            "its two ends only, where the density is zero"
        ),
    ),
    Mutant(
        name="adr0498_tiny_location_scale_not_refused",
        path="uncertis/uq/bayesian/nonnormal.py",
        old="    smallest = sys.float_info.min * cells_per_unit\n",
        new="    smallest = 0.0\n",
        tests=("test_assurance_guard_nonnormal_posterior.ExtremeScaleTests",),
        origin="defect 4 of ADR-0498",
        meaning=(
            "a scale whose cells fall below the smallest normal double "
            "is tabulated instead of refused"
        ),
    ),
    Mutant(
        name="adr0498_cell_mass_in_units_of_the_readings",
        path="uncertis/uq/bayesian/nonnormal.py",
        old="            f = joint.marginal(x) * (half / s_mu) * wg\n",
        new="            f = joint.marginal(x) * half * wg\n",
        tests=("test_assurance_guard_nonnormal_posterior.ExtremeScaleTests",),
        origin="defect 4 of ADR-0498",
        meaning=(
            "the cell masses carry the scale of the readings and leave "
            "the double range with it"
        ),
    ),
    Mutant(
        name="adr0498_moment_offsets_in_units_of_the_readings",
        path="uncertis/uq/bayesian/nonnormal.py",
        old="            offset = (x - centre) / s_mu\n",
        new="            offset = x - centre\n",
        tests=("test_assurance_guard_nonnormal_posterior.ExtremeScaleTests",),
        origin="defect 4 of ADR-0498",
        meaning=(
            "the moments are accumulated from offsets that are not "
            "divided by the scale of the location"
        ),
    ),
    Mutant(
        name="adr0498_grid_passes_the_largest_double",
        path="uncertis/uq/bayesian/nonnormal.py",
        old="    limit = min(_W_MAX, math.asinh(room / s_mu))\n",
        new="    limit = _W_MAX\n",
        tests=("test_assurance_guard_nonnormal_posterior.HugeReadingTests",),
        origin="defect 5 of ADR-0498",
        meaning="the tabulation grid of a huge reading runs past the largest double",
    ),
    Mutant(
        name="adr0498_no_room_for_a_grid_not_refused",
        path="uncertis/uq/bayesian/nonnormal.py",
        old="    if limit < 1.0:\n",
        new="    if False:\n",
        tests=("test_assurance_guard_nonnormal_posterior.ExtremeScaleTests",),
        origin="defect 5 of ADR-0498",
        meaning=(
            "readings at the top of the double range are tabulated on "
            "a grid with no room"
        ),
    ),
    Mutant(
        name="adr0498_scale_node_overflow_raises",
        path="uncertis/uq/bayesian/nonnormal.py",
        old="            return total + self.scale.log_density(self.sigma_of(u)) + u\n",
        new="            return total + self.scale.log_density(math.exp(u)) + u\n",
        tests=("test_assurance_guard_nonnormal_posterior.HugeReadingTests",),
        origin="defect 5 of ADR-0498",
        meaning=(
            "a scan node of the scale above the double range raises "
            "instead of carrying no mass"
        ),
    ),
    Mutant(
        name="adr0498_rank_cap_hidden_by_other_stop_reasons",
        path="uncertis/inverse/function_space/matrix_free.py",
        old=(
            "        elif cap is not None and above > cap:\n"
            '            reason = "rank_cap"\n'
        ),
        new='        elif False:\n            reason = "rank_cap"\n',
        tests=("test_assurance_guard_inverse.CappedRankBoundTest",),
        origin="defect 6 of ADR-0498",
        meaning=(
            "a rank cap that drops informed directions is reported as "
            "a finished spectrum"
        ),
    ),
    Mutant(
        name="adr0498_restarted_search_decides_the_rank_early",
        path="uncertis/inverse/function_space/matrix_free.py",
        old='        if restarted and not breakdown:\n            reason = ""\n',
        new='        if False:\n            reason = ""\n',
        tests=("test_assurance_guard_inverse.LanczosRepeatedEigenvalueTest",),
        origin="defect 7 of ADR-0498",
        meaning=(
            "an unfinished restarted search decides the rank from "
            "blocks that are not ordered by eigenvalue"
        ),
    ),
    Mutant(
        name="adr0498_lanczos_breakdown_read_as_complete",
        path="uncertis/inverse/function_space/matrix_free.py",
        old="        if len(found) >= r or (block.breakdown and block_above == 0):\n",
        new="        if len(found) >= r or block.breakdown:\n",
        tests=("test_assurance_guard_inverse.LanczosRepeatedEigenvalueTest",),
        origin="defect 7 of ADR-0498",
        meaning=(
            "a Lanczos breakdown on a repeated eigenvalue is read as "
            "every direction found"
        ),
    ),
    Mutant(
        name="adr0498_evidence_bound_without_the_omitted_terms",
        path="uncertis/inverse/sampling/laplace.py",
        old="    if lis.converged and len(computed) >= problem.dimension:\n",
        new="    if False:\n",
        tests=("test_assurance_guard_inverse.CappedRankBoundTest",),
        origin="defect 6 of ADR-0498",
        meaning=(
            "the truncation bound of the evidence does not hold the "
            "omitted computed eigenvalues"
        ),
    ),
    Mutant(
        name="adr0498_evidence_bound_of_a_capped_bracketed_search",
        path="uncertis/inverse/sampling/laplace.py",
        old="    elif lis.bracketed and lis.capped:\n",
        new="    elif False:\n",
        tests=("test_assurance_guard_inverse.CappedRankBoundTest",),
        origin="defect 6 of ADR-0498",
        meaning=(
            "the bound of a capped search counts the dropped "
            "directions at the threshold only"
        ),
    ),
    Mutant(
        name="adr0498_stage_silent_about_the_rank_cap",
        path="uncertis/workflow/inverse_study.py",
        old='        if approx.lis_stop_reason == "rank_cap":\n',
        new="        if False:\n",
        tests=("test_assurance_guard_inverse.CappedRankBoundTest",),
        origin="defect 6 of ADR-0498",
        meaning=(
            "the Laplace stage does not warn that the rank cap dropped "
            "informed directions"
        ),
    ),
    Mutant(
        name="adr0498_ascent_direction_reported_converged",
        path="uncertis/inverse/forward/laws.py",
        old="        if decrement < -rounding:\n",
        new="        if False:\n",
        tests=("test_assurance_guard_inverse.AscentDirectionTest",),
        origin="defect 8 of ADR-0498",
        meaning=(
            "a step that increases the objective satisfies the "
            "decrement test and is reported as convergence"
        ),
    ),
    Mutant(
        name="adr0498_decrement_test_shifted_below_zero",
        path="uncertis/inverse/forward/laws.py",
        old="        if decrement <= rounding:\n",
        new="        if decrement <= -rounding:\n",
        tests=("test_assurance_guard_inverse.AscentDirectionTest",),
        origin="defect 8 of ADR-0498",
        meaning="a decrement within rounding of zero is no longer convergence",
    ),
    Mutant(
        name="adr0498_nonfinite_jvp_raises",
        path="uncertis/inverse/nonlinear/constrained.py",
        old=(
            "        if not _all_finite(out):\n"
            '            raise _NonfiniteDerivative("jvp'
        ),
        new='        if False:\n            raise _NonfiniteDerivative("jvp',
        tests=("test_assurance_guard_inverse.NonfiniteDerivativeStatusTest",),
        origin="defect 9 of ADR-0498",
        meaning=(
            "a non-finite forward derivative raises from the inner "
            "solve instead of ending with the documented status"
        ),
    ),
    Mutant(
        name="adr0498_nonfinite_inner_vjp_raises",
        path="uncertis/inverse/nonlinear/constrained.py",
        old=(
            "        if not _all_finite(out):\n"
            '            raise _NonfiniteDerivative("vjp'
        ),
        new='        if False:\n            raise _NonfiniteDerivative("vjp',
        tests=("test_assurance_guard_inverse.NonfiniteDerivativeStatusTest",),
        origin="defect 9 of ADR-0498",
        meaning=(
            "a non-finite adjoint derivative inside the inner solve "
            "raises instead of ending with the documented status"
        ),
    ),
    Mutant(
        name="adr0498_simulator_value_error_not_counted",
        path="uncertis/inverse/sampling/sbi.py",
        old=(
            "    except (ValueError, ArithmeticError) as error:\n"
            "        if ledger is not None:\n"
        ),
        new="    except ArithmeticError as error:\n        if ledger is not None:\n",
        tests=("test_assurance_guard_inverse.SimulatorValueErrorTest",),
        origin="defect 10 of ADR-0498",
        meaning="a ValueError of the simulator escapes the failure policy uncounted",
    ),
    Mutant(
        name="adr0498_empty_summary_counted_as_simulation_failure",
        path="uncertis/inverse/sampling/sbi.py",
        old=(
            "    if not values:\n"
            '        raise ValueError("summary must be non-empty")\n'
        ),
        new=(
            "    if not values:\n"
            '        raise SimulationFailure("summary must be '
            'non-empty")\n'
        ),
        tests=("test_assurance_guard_inverse.SimulatorValueErrorTest",),
        origin="defect 10 of ADR-0498",
        meaning=(
            "an empty summary, a contract violation, is turned into a "
            "simulation failure"
        ),
    ),
    Mutant(
        name="adr0498_failed_configuration_keeps_weight",
        path="uncertis/stats/inference/ppl/_program.py",
        old="            if handle.failed or padding is None:\n",
        new="            if padding is None:\n",
        tests=("test_assurance_guard_ppl_padding.PaddingSurvivesLaterFailureTest",),
        origin="defect 11 of ADR-0498",
        meaning=(
            "a configuration whose run failed is given a weight from its partial terms"
        ),
    ),
    Mutant(
        name="adr0498_failed_run_flag_not_set",
        path="uncertis/stats/inference/ppl/_program.py",
        old=(
            "                handle.failed = True\n            handles.append(handle)\n"
        ),
        new="                pass\n            handles.append(handle)\n",
        tests=("test_assurance_guard_ppl_padding.PaddingSurvivesLaterFailureTest",),
        origin="defect 11 of ADR-0498",
        meaning="a numerically failed configuration is not marked as failed",
    ),
    Mutant(
        name="adr0498_padding_reads_an_undeclared_site",
        path="uncertis/stats/inference/ppl/_program.py",
        old=(
            "            if name not in source.site_terms:\n"
            "                return None\n"
        ),
        new="            if False:\n                return None\n",
        tests=("test_assurance_guard_ppl_padding.DeclarationFailureStillDropsTest",),
        origin="defect 11 of ADR-0498",
        meaning="padding reads the term of a site whose own declaration failed",
    ),
    Mutant(
        name="adr0498_maxent_start_collapse_called_constant",
        path="uncertis/stats/distributions/derived/maximum_entropy.py",
        old=(
            "                if any(\n"
            "                    all(row[m] == grid.centred[0][m] for "
            "row in grid.centred)\n"
            "                    for m in range(len(multipliers))\n"
            "                ):\n"
        ),
        new="                if True:\n",
        tests=(
            "test_assurance_guard_maximum_entropy_refusals.StartMultiplierRefusalTest",
        ),
        origin="defect 12 of ADR-0498",
        meaning=(
            "a start that concentrates the density on one node is "
            "reported as a constant constraint"
        ),
    ),
    Mutant(
        name="adr0498_maxent_nonfinite_integrand_passes",
        path="uncertis/stats/distributions/derived/maximum_entropy.py",
        old=(
            "        if not math.isfinite(value):\n"
            "            raise _OutOfRange\n"
            "        return value\n"
        ),
        new="        return value\n",
        tests=(
            "test_assurance_guard_maximum_entropy_refusals.ExpectRefusalTest",
            "test_assurance_guard_maximum_entropy_refusals.OutOfRangeMagnitudeTest",
        ),
        origin="defect 12 of ADR-0498",
        meaning=(
            "a non-finite integrand reaches the quadrature and leaks "
            "its internal message"
        ),
    ),
    Mutant(
        name="adr0498_maxent_nonfinite_panel_magnitude_passes",
        path="uncertis/stats/distributions/derived/maximum_entropy.py",
        old=(
            "    if not all(math.isfinite(magnitude) for magnitude in "
            "magnitudes):\n"
            "        raise _OutOfRange\n"
        ),
        new="",
        tests=("test_assurance_guard_maximum_entropy_refusals.ExpectRefusalTest",),
        origin="defect 12 of ADR-0498",
        meaning=(
            "an overflowing panel magnitude reaches the tolerance of the quadrature"
        ),
    ),
    Mutant(
        name="adr0498_maxent_overflow_of_the_solution_not_converted",
        path="uncertis/stats/distributions/derived/maximum_entropy.py",
        old=(
            "        except _OutOfRange:\n"
            "            raise ValueError(\n"
            '                "the normalization'
        ),
        new=(
            "        except KeyError:\n"
            "            raise ValueError(\n"
            '                "the normalization'
        ),
        tests=(
            "test_assurance_guard_maximum_entropy_refusals.OutOfRangeMagnitudeTest",
        ),
        origin="defect 12 of ADR-0498",
        meaning=(
            "an overflow of the final normalization leaves the fit as "
            "a private exception"
        ),
    ),
    Mutant(
        name="adr0498_maxent_integrand_overflow_not_caught",
        path="uncertis/stats/distributions/derived/maximum_entropy.py",
        old="        except OverflowError:\n            raise _OutOfRange from None\n",
        new="        except KeyError:\n            raise _OutOfRange from None\n",
        tests=("test_assurance_guard_maximum_entropy_refusals.ExpectRefusalTest",),
        origin="defect 12 of ADR-0498",
        meaning="an integrand that raises OverflowError escapes as a bare overflow",
    ),
    Mutant(
        name="adr0498_maxent_expect_leaks_private_exception",
        path="uncertis/stats/distributions/derived/maximum_entropy.py",
        old=(
            "        except _OutOfRange:\n"
            "            raise ValueError(\n"
            '                "the function passed'
        ),
        new=(
            "        except KeyError:\n"
            "            raise ValueError(\n"
            '                "the function passed'
        ),
        tests=("test_assurance_guard_maximum_entropy_refusals.ExpectRefusalTest",),
        origin="defect 12 of ADR-0498",
        meaning=(
            "the expectation of a non-finite function raises a private "
            "exception instead of the documented one"
        ),
    ),
    Mutant(
        name="adr0498_subsonic_mach_bracket_floor",
        path="uncertis/engineering/aerospace/nozzle_cooling.py",
        old="    low = math.exp(power * math.log(2.0 / (g + 1.0)) - target)\n",
        new="    low = 1e-9\n",
        tests=("test_assurance_guard_nozzle_mach.SubsonicMachLargeRatios",),
        origin="defect 13 of ADR-0498",
        meaning=(
            "the subsonic Mach search starts from a fixed floor and "
            "returns the floor for large area ratios"
        ),
    ),
    Mutant(
        name="adr0498_subsonic_mach_underflow_not_refused",
        path="uncertis/engineering/aerospace/nozzle_cooling.py",
        old="    if low == 0.0:\n",
        new="    if False:\n",
        tests=("test_assurance_guard_nozzle_mach.SubsonicMachUnderflow",),
        origin="defect 13 of ADR-0498",
        meaning="an area ratio whose subsonic Mach number underflows is not refused",
    ),
    Mutant(
        name="adr0498_gev_profile_without_maximum_not_refused",
        path="uncertis/engineering/risk/hazard/extremes.py",
        old="        if not excess(estimate) <= 0.0:\n",
        new="        if False:\n",
        tests=(
            "test_assurance_guard_engineering_risk.ProfileReturnLevelOfUnconvergedFit",
        ),
        origin="defect 14 of ADR-0498",
        meaning=(
            "the profile interval of a fit without a likelihood "
            "maximum ends in a bare bracket error"
        ),
    ),
    Mutant(
        name="adr0498_posterior_spread_squares_its_arguments",
        path="uncertis/engineering/risk/conformity/_shared.py",
        old="    return small / math.sqrt(1.0 + ratio * ratio)\n",
        new=(
            "    return math.sqrt(sd_now * sd_now * noise_sd * "
            "noise_sd / (sd_now * sd_now + noise_sd * noise_sd))\n"
        ),
        tests=(
            "test_assurance_guard_engineering_risk.PosteriorSpreadAfterAReading",
            "test_assurance_guard_engineering_risk.TwoSidedRetestNoiseScale",
            "test_assurance_guard_engineering_risk.VectorBestRetestNoiseScale",
        ),
        origin="defect 15 of ADR-0498",
        meaning=(
            "the spread after a reading is formed from squares that "
            "underflow or overflow"
        ),
    ),
    Mutant(
        name="adr0498_posterior_spread_smaller_and_larger_swapped",
        path="uncertis/engineering/risk/conformity/_shared.py",
        old="    small, large = min(sd_now, noise_sd), max(sd_now, noise_sd)\n",
        new="    small, large = max(sd_now, noise_sd), min(sd_now, noise_sd)\n",
        tests=("test_assurance_guard_engineering_risk.PosteriorSpreadAfterAReading",),
        origin="defect 15 of ADR-0498",
        meaning="the spread after a reading divides the larger spread by the smaller",
    ),
    Mutant(
        name="adr0498_held_basals_follow_the_decays",
        path="uncertis/uq/surrogates/latent_force.py",
        old="        if basals_held:\n            b = b0\n",
        new="        if False:\n            b = b0\n",
        tests=("test_assurance_guard_latent_force_fixed.HeldBasalsStayExactly",),
        origin="defect 16 of ADR-0498",
        meaning="basal rates named as fixed move with the free decay rates",
    ),
    Mutant(
        name="adr0498_held_basals_gradient_keeps_conversion",
        path="uncertis/uq/surrogates/latent_force.py",
        old="        if not basals_held:\n            for c in range(count):\n",
        new="        if True:\n            for c in range(count):\n",
        tests=("test_assurance_guard_latent_force_fixed.HeldBasalsStayExactly",),
        origin="defect 16 of ADR-0498",
        meaning=(
            "the decay gradient with held basals carries the term of "
            "the equilibrium parametrisation"
        ),
    ),
    Mutant(
        name="adr0498_richardson_zero_denominator_unguarded",
        path="uncertis/uq/verification/solution.py",
        old="    if denominator == 0.0:\n",
        new="    if False:\n",
        tests=("test_assurance_guard_richardson.RichardsonExtrapolationUnusablePairs",),
        origin="defect 17 of ADR-0498",
        meaning=(
            "a refinement factor that underflows to zero ends in a division by zero"
        ),
    ),
    Mutant(
        name="adr0498_richardson_factor_by_power_minus_one",
        path="uncertis/uq/verification/solution.py",
        old="math.expm1(checked_order * math.log(ratio))",
        new="(math.pow(ratio, checked_order) - 1.0)",
        tests=(
            "test_assurance_guard_richardson.RichardsonExtrapolationUnusablePairs",
            "test_assurance_guard_richardson.RichardsonExtrapolationUsualPairs",
        ),
        origin="defect 17 of ADR-0498",
        meaning="the refinement factor is formed with cancellation near a ratio of one",
    ),
    Mutant(
        name="adr0498_design_point_samples_dimension_unchecked",
        path="uncertis/visualization/reliability_plots.py",
        old="        if any(len(p) != 2 for p in rows):\n",
        new="        if False:\n",
        tests=("test_assurance_guard_plots.DesignPointSamplesDimension",),
        origin="defect 18 of ADR-0498",
        meaning=(
            "samples of the wrong dimension reach the coordinate read "
            "of the design-point figure"
        ),
    ),
    Mutant(
        name="adr0498_ak_mcs_ring_caption_without_rings",
        path="uncertis/visualization/reliability_plots.py",
        old="    elif flagged:\n        smallest",
        new="    else:\n        smallest",
        tests=("test_assurance_guard_plots.AkMcsLowestZero",),
        origin="defect 19 of ADR-0498",
        meaning=(
            "the ring caption takes the minimum of an empty set when no point is ringed"
        ),
    ),
    Mutant(
        name="adr0498_tail_figure_announces_absent_dots",
        path="uncertis/visualization/stage_plots.py",
        old='    dots = ""\n',
        new='    dots = " · dots: empirical"\n',
        tests=("test_assurance_guard_plots.TailAnalysisDotCaption",),
        origin="defect 20 of ADR-0498",
        meaning="the subtitle of the tail figure names dots that are not drawn",
    ),
    Mutant(
        name="adr0499_quantile_bisection_absolute_width",
        path="uncertis/uq/surrogates/gp_bayes.py",
        old="            if high - low <= 1e-13 * width:\n",
        new="            if high - low <= 1e-13 * max(1.0, abs(mid)):\n",
        tests=("test_assurance_guard_gp_bayes.PredictiveQuantileScaleTests",),
        origin="defect 1 of ADR-0499",
        meaning=(
            "the quantile search stops at an absolute width, so "
            "predictions of small magnitude get a meaningless quantile"
        ),
    ),
    Mutant(
        name="adr0499_quantile_bisection_no_progress_guard",
        path="uncertis/uq/surrogates/gp_bayes.py",
        old="            if not low < mid < high:\n                break\n",
        new="",
        tests=(
            "test_assurance_guard_gp_bayes.PredictiveQuantileScaleTests.test_bisection_stops_at_float_resolution",
        ),
        origin="defect 1 of ADR-0499",
        meaning=(
            "the quantile search keeps bisecting after the bracket "
            "cannot shrink any further and wastes all its iterations"
        ),
    ),
    Mutant(
        name="adr0499_student_t_always_direct_lgamma",
        path="uncertis/uq/surrogates/gp_bayes.py",
        old="    if half_nu < _STIRLING_SWITCH:\n",
        new="    if True:\n",
        tests=("test_assurance_guard_gp_bayes.StudentTLikelihoodTests",),
        origin="defect 2 of ADR-0499",
        meaning=(
            "the Student-t normalizer loses its digits to cancellation "
            "for large degrees of freedom"
        ),
    ),
    Mutant(
        name="adr0499_student_t_drop_log1p_term",
        path="uncertis/uq/surrogates/gp_bayes.py",
        old="        - half_count * math.log1p(-2.0 / nu)\n",
        new="",
        tests=("test_assurance_guard_gp_bayes.StudentTLikelihoodTests",),
        origin="defect 2 of ADR-0499",
        meaning=(
            "the Student-t normalizer is wrong by a term that grows "
            "with the number of observations at large degrees of "
            "freedom"
        ),
    ),
    Mutant(
        name="adr0499_student_t_drop_stirling_tail_of_sum",
        path="uncertis/uq/surrogates/gp_bayes.py",
        old="        + _stirling_tail(half_nu + half_count)\n",
        new="",
        tests=("test_assurance_guard_gp_bayes.StudentTLikelihoodTests",),
        origin="defect 2 of ADR-0499",
        meaning=(
            "the Student-t normalizer misses a correction term at "
            "large degrees of freedom"
        ),
    ),
    Mutant(
        name="adr0499_moments_infinite_dof_not_gaussian",
        path="uncertis/uq/surrogates/gp_bayes.py",
        old=(
            "    if degrees_of_freedom is not None and "
            "math.isinf(degrees_of_freedom):\n"
            "        degrees_of_freedom = None\n"
        ),
        new="",
        tests=("test_assurance_guard_gp_bayes.EmulatorMomentsInputTests",),
        origin="defect 3 of ADR-0499",
        meaning=(
            "infinite degrees of freedom are not treated as the "
            "Gaussian limit and the moment check fails or returns "
            "nonsense"
        ),
    ),
    Mutant(
        name="adr0499_moments_symmetry_check_inverted",
        path="uncertis/uq/surrogates/gp_bayes.py",
        old="            if gap > bound:\n",
        new="            if gap < bound:\n",
        tests=("test_assurance_guard_gp_bayes.EmulatorMomentsInputTests",),
        origin="defect 3 of ADR-0499",
        meaning="a symmetric covariance is refused and an asymmetric one is accepted",
    ),
    Mutant(
        name="adr0499_moments_symmetry_bound_single_root",
        path="uncertis/uq/surrogates/gp_bayes.py",
        old=(
            "            bound = 1e-8 * math.sqrt(covariance[i][i]) * "
            "math.sqrt(covariance[j][j])\n"
        ),
        new=(
            "            bound = 1e-8 * math.sqrt(covariance[i][i] * "
            "covariance[j][j])\n"
        ),
        tests=(
            "test_assurance_guard_gp_bayes.EmulatorMomentsInputTests.test_symmetry_tolerance_follows_the_covariance_scale",
        ),
        origin="defect 3 of ADR-0499",
        meaning=(
            "the symmetry tolerance overflows or underflows for "
            "covariances of extreme scale and a valid covariance is "
            "refused or an asymmetric one accepted"
        ),
    ),
    Mutant(
        name="adr0499_classifier_start_not_clipped",
        path="uncertis/uq/surrogates/gp_bayes.py",
        old="min(max(math.log(v), -_LOG_BOX), _LOG_BOX)",
        new="math.log(v)",
        tests=("test_assurance_guard_gp_bayes.ClassifierStartTests",),
        origin="defect 4 of ADR-0499",
        meaning=(
            "the classifier optimizer starts outside its search box "
            "when a hyperparameter is extreme"
        ),
    ),
    Mutant(
        name="adr0499_standardize_constant_check_removed",
        path="uncertis/uq/surrogates/gp_bayes.py",
        old=(
            "    if min(data) == max(data):\n"
            '        raise ValueError("values must not be constant")\n'
        ),
        new="",
        tests=("test_assurance_guard_gp_bayes.OutputMagnitudeTests",),
        origin="defect 5 of ADR-0499",
        meaning=(
            "constant values are no longer refused up front and fail "
            "later with a less clear outcome"
        ),
    ),
    Mutant(
        name="adr0499_standardize_no_power_of_two_scaling",
        path="uncertis/uq/surrogates/gp_bayes.py",
        old="    unit = [math.ldexp(v, -exponent) for v in data]\n",
        new="    unit = list(data)\n",
        tests=("test_assurance_guard_gp_bayes.OutputMagnitudeTests",),
        origin="defect 5 of ADR-0499",
        meaning=(
            "values of very large or very small magnitude overflow or "
            "underflow in the spread computation"
        ),
    ),
    Mutant(
        name="adr0499_standardize_large_spread_not_refused",
        path="uncertis/uq/surrogates/gp_bayes.py",
        old="    if spread > high:\n",
        new="    if False:\n",
        tests=("test_assurance_guard_gp_bayes.OutputMagnitudeTests",),
        origin="defect 5 of ADR-0499",
        meaning=(
            "values with an enormous spread are accepted and give a "
            "non-finite standardization"
        ),
    ),
    Mutant(
        name="adr0499_standardize_small_spread_not_refused",
        path="uncertis/uq/surrogates/gp_bayes.py",
        old="    if spread < low:\n",
        new="    if False:\n",
        tests=("test_assurance_guard_gp_bayes.OutputMagnitudeTests",),
        origin="defect 5 of ADR-0499",
        meaning=(
            "values with a vanishing spread are accepted and give a "
            "meaningless standardization"
        ),
    ),
    Mutant(
        name="adr0499_box_cox_lambda_finite_check_removed",
        path="uncertis/uq/surrogates/gp_bayes.py",
        old=(
            "    if not math.isfinite(warp_lambda):\n"
            '        raise ValueError("warp_lambda must be finite")\n'
            "    if abs(warp_lambda) < 1e-12:\n"
            "        return math.log(value)\n"
        ),
        new="    if abs(warp_lambda) < 1e-12:\n        return math.log(value)\n",
        tests=("test_assurance_guard_gp_bayes.BoxCoxTests",),
        origin="defect 6 of ADR-0499",
        meaning=(
            "a non-finite Box-Cox exponent is accepted and returns NaN "
            "instead of an error"
        ),
    ),
    Mutant(
        name="adr0499_box_cox_overflow_not_caught",
        path="uncertis/uq/surrogates/gp_bayes.py",
        old=(
            "    except OverflowError:\n"
            "        raise ValueError(\n"
            '            "the Box-Cox transform'
        ),
        new=(
            "    except ZeroDivisionError:\n"
            "        raise ValueError(\n"
            '            "the Box-Cox transform'
        ),
        tests=("test_assurance_guard_gp_bayes.BoxCoxTests",),
        origin="defect 6 of ADR-0499",
        meaning=(
            "a Box-Cox transform that does not fit in a float raises a "
            "bare overflow error instead of a clear message"
        ),
    ),
    Mutant(
        name="adr0499_inverse_box_cox_result_check_removed",
        path="uncertis/uq/surrogates/gp_bayes.py",
        old="        result = math.inf\n    if not 0.0 < result < math.inf:\n",
        new="        result = math.inf\n    if False:\n",
        tests=("test_assurance_guard_gp_bayes.BoxCoxTests",),
        origin="defect 6 of ADR-0499",
        meaning=(
            "the inverse Box-Cox transform returns zero or infinity "
            "instead of refusing an unrepresentable result"
        ),
    ),
    Mutant(
        name="adr0499_inverse_box_cox_warped_finite_check_removed",
        path="uncertis/uq/surrogates/gp_bayes.py",
        old=(
            "    if not math.isfinite(warped):\n"
            '        raise ValueError("warped must be finite")\n'
        ),
        new="",
        tests=("test_assurance_guard_gp_bayes.BoxCoxTests",),
        origin="defect 6 of ADR-0499",
        meaning=(
            "a non-finite warped value is accepted by the inverse "
            "Box-Cox transform and produces NaN or infinity"
        ),
    ),
    Mutant(
        name="adr0499_sobol_jitter_infinite_accepted",
        path="uncertis/uq/surrogates/gp_bayes.py",
        old="    if not 0.0 < relative_jitter < math.inf:\n",
        new="    if not relative_jitter > 0.0:\n",
        tests=("test_assurance_guard_gp_bayes.SobolJitterTests",),
        origin="defect 7 of ADR-0499",
        meaning="an infinite or NaN relative jitter is accepted by the Sobol posterior",
    ),
    Mutant(
        name="adr0499_class_probability_no_large_variance_branch",
        path="uncertis/uq/surrogates/gp_bayes.py",
        old="        if variance > _SIMPSON_MAX_VARIANCE:\n",
        new="        if False:\n",
        tests=("test_assurance_guard_gp_bayes.PredictProbaTests",),
        origin="defect 8 of ADR-0499",
        meaning=(
            "the class probability at large latent variance is "
            "computed with a quadrature that is too coarse and is wrong"
        ),
    ),
    Mutant(
        name="adr0499_pod_energy_shares_unscaled",
        path="uncertis/uq/surrogates/reduced_order.py",
        old="    return tuple((s / top) ** 2 for s in singular_values)\n",
        new="    return tuple(s**2 for s in singular_values)\n",
        tests=("test_assurance_guard_reduced_order.PodScaleTests",),
        origin="defect 9 of ADR-0499",
        meaning=(
            "POD energy shares are computed from unscaled squares, so "
            "extreme data scales overflow or underflow and the "
            "retained rank is wrong"
        ),
    ),
    Mutant(
        name="adr0499_sindy_column_norm_unscaled",
        path="uncertis/numerics/linalg/nonsymmetric.py",
        old=(
            "    return top * math.sqrt(math.fsum((v / top) ** 2 for "
            "row in rows for v in row))\n"
        ),
        new="    return math.sqrt(math.fsum(v * v for row in rows for v in row))\n",
        tests=("test_assurance_guard_reduced_order.SindyScaleTests",),
        origin="defect 10 of ADR-0499",
        meaning=(
            "the norm used for SINDy columns squares raw entries, so "
            "extreme scales overflow or underflow to zero or infinity"
        ),
    ),
    Mutant(
        name="adr0499_sindy_no_column_shift",
        path="uncertis/uq/surrogates/reduced_order.py",
        old="            shifts = [target_exp - e for e in column_exp]\n",
        new="            shifts = [0 for e in column_exp]\n",
        tests=("test_assurance_guard_reduced_order.SindyScaleTests",),
        origin="defect 10 of ADR-0499",
        meaning=(
            "SINDy columns are no longer rescaled to a common "
            "magnitude, so a threshold in coefficient units misbehaves "
            "at extreme data scale"
        ),
    ),
    Mutant(
        name="adr0499_sindy_unnormalised_refusal_off",
        path="uncertis/uq/surrogates/reduced_order.py",
        old="            available[i] and nonzero[i] and not row[i] > 0.0\n",
        new="            False\n",
        tests=("test_assurance_guard_reduced_order.SindyScaleTests",),
        origin="defect 10 of ADR-0499",
        meaning=(
            "an unnormalised SINDy problem whose Gram diagonal "
            "underflowed to zero is accepted and returns silently "
            "wrong coefficients"
        ),
    ),
    Mutant(
        name="adr0499_sindy_column_exponent_zero",
        path="uncertis/uq/surrogates/reduced_order.py",
        old="    column_exp = [_binary_exponent(col) for col in columns]\n",
        new="    column_exp = [0 for col in columns]\n",
        tests=("test_assurance_guard_reduced_order.SindyScaleTests",),
        origin="defect 10 of ADR-0499",
        meaning=(
            "column magnitudes are never measured, so SINDy fits at "
            "extreme data scale lose all precision"
        ),
    ),
    Mutant(
        name="adr0499_simulate_overflow_check_off",
        path="uncertis/uq/surrogates/reduced_order.py",
        old="    if not all(math.isfinite(v) for v in products):\n",
        new="    if False:\n",
        tests=("test_assurance_guard_reduced_order.SimulateOverflowTests",),
        origin="defect 13 of ADR-0499",
        meaning=(
            "a simulation whose operator overflows keeps running on "
            "infinite values instead of stopping and naming the "
            "overflow"
        ),
    ),
    Mutant(
        name="adr0499_regularization_row_count_check_off",
        path="uncertis/uq/surrogates/reduced_order.py",
        old="    if len(ders) != m:\n",
        new="    if False:\n",
        tests=("test_assurance_guard_reduced_order.RegularizationSelectionInputTests",),
        origin="defect 14 of ADR-0499",
        meaning=(
            "a derivative list with the wrong number of rows is not "
            "named as a shape error and surfaces as an unrelated "
            "failure"
        ),
    ),
    Mutant(
        name="adr0499_regularization_row_width_check_off",
        path="uncertis/uq/surrogates/reduced_order.py",
        old="    if len(ders[0]) != len(states[0]):\n",
        new="    if False:\n",
        tests=("test_assurance_guard_reduced_order.RegularizationSelectionInputTests",),
        origin="defect 14 of ADR-0499",
        meaning=(
            "derivatives of the wrong width are not named as a shape "
            "error and surface as an unrelated failure"
        ),
    ),
    Mutant(
        name="adr0499_regularization_parameter_count_check_off",
        path="uncertis/uq/surrogates/reduced_order.py",
        old="    if parameters > split:\n",
        new="    if False:\n",
        tests=("test_assurance_guard_reduced_order.RegularizationSelectionInputTests",),
        origin="defect 14 of ADR-0499",
        meaning=(
            "a model with more parameters than training rows is not "
            "told apart from failed candidates, so the message does "
            "not name the size"
        ),
    ),
    Mutant(
        name="adr0499_eigen_eigenvalues_not_rescaled",
        path="uncertis/numerics/linalg/nonsymmetric.py",
        old=(
            "        complex(_shift(z.real, exponent), _shift(z.imag, "
            "exponent)) for z in eigenvalues\n"
        ),
        new="        z for z in eigenvalues\n",
        tests=("test_assurance_guard_reduced_order.EigenGeneralScaleTests",),
        origin="defect 15 of ADR-0499",
        meaning=(
            "eigenvalues of a rescaled matrix are returned without "
            "undoing the scaling, so they are off by a power of two at "
            "extreme matrix scale"
        ),
    ),
    Mutant(
        name="adr0499_eigen_unrepresentable_check_off",
        path="uncertis/numerics/linalg/nonsymmetric.py",
        old="    if not all(cmath.isfinite(z) for z in restored):\n",
        new="    if False:\n",
        tests=("test_assurance_guard_reduced_order.EigenGeneralScaleTests",),
        origin="defect 15 of ADR-0499",
        meaning=(
            "an eigenvalue too large to represent is returned as "
            "infinity instead of being refused"
        ),
    ),
    Mutant(
        name="adr0499_eigen_input_not_rescaled",
        path="uncertis/numerics/linalg/nonsymmetric.py",
        old="    second = _binary_exponent([v for row in work for v in row])\n",
        new="    second = 0\n",
        tests=("test_assurance_guard_reduced_order.EigenGeneralScaleTests",),
        origin="defect 15 of ADR-0499",
        meaning=(
            "the matrix is not scaled before the eigen solve, so "
            "entries of extreme size overflow or underflow"
        ),
    ),
    Mutant(
        name="adr0499_gaussian_bump_width_unscaled",
        path="uncertis/uq/surrogates/reduced_order.py",
        old=(
            "    ratios = [(x - c) / width for x, c in zip(state, "
            "center, strict=True)]\n"
        ),
        new=(
            "    ratios = [(x - c) * 1.0 for x, c in zip(state, center, strict=True)]\n"
        ),
        tests=("test_assurance_guard_reduced_order.GaussianBumpScaleTests",),
        origin="defect 16 of ADR-0499",
        meaning=(
            "the Gaussian bump ignores its width, so a tiny width gives wrong features"
        ),
    ),
    Mutant(
        name="adr0499_pinn_condition_weight_ignored",
        path="uncertis/uq/surrogates/physics_informed.py",
        old="        c.weight > 0.0 for c in conds\n",
        new="        True for c in conds\n",
        tests=("test_assurance_guard_physics_informed.InactiveLossTests",),
        origin="defect 11 of ADR-0499",
        meaning=(
            "a PINN loss whose condition terms all have zero weight is "
            "accepted as having an active term and trains on nothing"
        ),
    ),
    Mutant(
        name="adr0499_pinn_data_needs_no_times",
        path="uncertis/uq/surrogates/physics_informed.py",
        old="    active_data = loss_weights.data > 0.0 and len(times) > 0\n",
        new="    active_data = loss_weights.data > 0.0\n",
        tests=("test_assurance_guard_physics_informed.InactiveLossTests",),
        origin="defect 11 of ADR-0499",
        meaning=(
            "a data weight with no data points counts as an active "
            "term, so an empty loss is not refused"
        ),
    ),
    Mutant(
        name="adr0499_pinn_domain_length_check_off",
        path="uncertis/uq/surrogates/physics_informed.py",
        old="    if len(domain) != 2:\n",
        new="    if False:\n",
        tests=("test_assurance_guard_physics_informed.DomainShapeTests",),
        origin="defect 12 of ADR-0499",
        meaning=(
            "a domain with the wrong number of bounds is accepted and "
            "fails later with an unrelated error"
        ),
    ),
    Mutant(
        name="adr0499_pinn_zero_residual_weight_active",
        path="uncertis/uq/surrogates/physics_informed.py",
        old=(
            "    if not (loss_weights.residual > 0.0 or "
            "active_condition or active_data):\n"
        ),
        new=(
            "    if not (loss_weights.residual >= 0.0 or "
            "active_condition or active_data):\n"
        ),
        tests=("test_assurance_guard_physics_informed.InactiveLossTests",),
        origin="defect 11 of ADR-0499",
        meaning=(
            "a zero residual weight counts as an active term, so a "
            "loss with every weight at zero is not refused"
        ),
    ),
    Mutant(
        name="adr0499_deeponet_empty_queries_check_off",
        path="uncertis/uq/surrogates/physics_informed.py",
        old="    if not grid:\n",
        new="    if False:\n",
        tests=("test_assurance_guard_physics_informed.DeepONetInputTests",),
        origin="defect 17 of ADR-0499",
        meaning=(
            "an empty query grid is not refused with its own message "
            "and fails with an unrelated error"
        ),
    ),
    Mutant(
        name="adr0499_deeponet_empty_sensors_check_off",
        path="uncertis/uq/surrogates/physics_informed.py",
        old="    if not sensor_grid:\n",
        new="    if False:\n",
        tests=("test_assurance_guard_physics_informed.DeepONetInputTests",),
        origin="defect 17 of ADR-0499",
        meaning=(
            "an empty sensor grid is not refused with its own message "
            "and fails with an unrelated error"
        ),
    ),
    Mutant(
        name="adr0499_deeponet_relative_error_unscaled",
        path="uncertis/uq/surrogates/physics_informed.py",
        old="    return _scaled_norm(errors) / denominator\n",
        new="    return math.sqrt(math.fsum(e * e for e in errors)) / denominator\n",
        tests=("test_assurance_guard_physics_informed.DeepONetInputTests",),
        origin="defect 18 of ADR-0499",
        meaning=(
            "the DeepONet relative error squares raw errors, so "
            "extreme target scales overflow or underflow"
        ),
    ),
    Mutant(
        name="adr0499_hybrid_physics_finite_check_off",
        path="uncertis/uq/surrogates/physics_informed.py",
        old=(
            "        if not math.isfinite(value):\n"
            '            raise ValueError(f"physics must return'
        ),
        new=('        if False:\n            raise ValueError(f"physics must return'),
        tests=("test_assurance_guard_physics_informed.HybridInputTests",),
        origin="defect 19 of ADR-0499",
        meaning=(
            "a physics model that returns NaN or infinity is not named "
            "and the residual fit proceeds on bad values"
        ),
    ),
    Mutant(
        name="adr0499_hybrid_test_sets_type_check_off",
        path="uncertis/uq/surrogates/physics_informed.py",
        old="    if not isinstance(test_sets, Mapping):\n",
        new="    if False:\n",
        tests=("test_assurance_guard_physics_informed.HybridInputTests",),
        origin="defect 20 of ADR-0499",
        meaning=(
            "test sets that are not a mapping are not refused with a "
            "clear message and fail with an unrelated error"
        ),
    ),
    Mutant(
        name="adr0499_correlation_overflow_not_refused",
        path="uncertis/stats/descriptive/streaming.py",
        old="        if not all(math.isfinite(c) for c in (c_ii, c_jj, c_ij)):\n",
        new="        if False:\n",
        tests=(
            "test_assurance_guard_streaming.CorrelationScaleTests.test_overflowed_comoments_are_refused_naming_the_overflow",
        ),
        origin="defect 21 of ADR-0499",
        meaning=(
            "a correlation formed from overflowed co-moments returns a "
            "wrong value or sign instead of an error naming the "
            "overflow"
        ),
    ),
    Mutant(
        name="adr0499_correlation_underflow_called_zero_variance",
        path="uncertis/stats/descriptive/streaming.py",
        old=(
            "                    c_kk <= 0.0\n                    and low is not None\n"
        ),
        new="                    False\n                    and low is not None\n",
        tests=(
            "test_assurance_guard_streaming.CorrelationScaleTests.test_underflowed_variance_is_not_called_zero_variance",
        ),
        origin="defect 21 of ADR-0499",
        meaning=(
            "a variance that underflowed to zero is called zero "
            "variance although the data vary"
        ),
    ),
    Mutant(
        name="adr0499_correlation_subnormal_product_used",
        path="uncertis/stats/descriptive/streaming.py",
        old="        if sys.float_info.min <= product < math.inf:\n",
        new="        if 0.0 < product < math.inf:\n",
        tests=(
            "test_assurance_guard_streaming.CorrelationScaleTests.test_mixed_data_sweep_over_both_scales_and_signs",
        ),
        origin="defect 21 of ADR-0499",
        meaning=(
            "a subnormal product of variances that lost bits gives a "
            "correlation that is off or has the wrong sign"
        ),
    ),
    Mutant(
        name="adr0499_component_index_negative_wraps",
        path="uncertis/stats/descriptive/streaming.py",
        old="        if not 0 <= index < self._dimension:\n",
        new="        if not index < self._dimension:\n",
        tests=(
            "test_assurance_guard_streaming.CorrelationScaleTests.test_negative_and_large_indices_are_refused",
        ),
        origin="defect 21 of ADR-0499",
        meaning=(
            "a negative component index silently addresses a component "
            "counted from the end"
        ),
    ),
    Mutant(
        name="adr0499_covariance_overflow_returned",
        path="uncertis/stats/descriptive/streaming.py",
        old=(
            "        if not math.isfinite(value):\n"
            "            raise ValueError(\n"
            '                f"the co-moment [{i}][{j}] overflowed'
        ),
        new=(
            "        if False:\n"
            "            raise ValueError(\n"
            '                f"the co-moment [{i}][{j}] overflowed'
        ),
        tests=(
            "test_assurance_guard_streaming.CorrelationScaleTests.test_covariance_of_an_overflowed_comoment_is_refused",
        ),
        origin="defect 21 of ADR-0499",
        meaning=(
            "the covariance of an overflowed co-moment is returned as "
            "a non-finite number"
        ),
    ),
    Mutant(
        name="adr0499_covariance_push_offset_overflow_accepted",
        path="uncertis/stats/descriptive/streaming.py",
        old=(
            "        if not all(\n"
            "            math.isfinite(d) and math.isfinite(m + d / n)\n"
            "            for d, m in zip(delta, self._mean, "
            "strict=True)\n"
            "        ):\n"
        ),
        new="        if False:\n",
        tests=(
            "test_assurance_guard_streaming.MeanOverflowTests.test_opposite_extremes_are_refused_naming_the_overflow",
        ),
        origin="defect 21 of ADR-0499",
        meaning=(
            "a vector whose offset from the running mean overflows is "
            "accepted and corrupts the mean"
        ),
    ),
    Mutant(
        name="adr0499_covariance_merge_offset_overflow_accepted",
        path="uncertis/stats/descriptive/streaming.py",
        old="        if not all(map(math.isfinite, delta + merged_mean)):\n",
        new="        if False:\n",
        tests=(
            "test_assurance_guard_streaming.MeanOverflowTests.test_merge_of_opposite_extremes_is_refused",
        ),
        origin="defect 21 of ADR-0499",
        meaning=(
            "merging two accumulators whose mean vectors are an "
            "overflowing distance apart is accepted and corrupts the "
            "mean"
        ),
    ),
    Mutant(
        name="adr0499_subnormal_mean_not_clamped",
        path="uncertis/stats/descriptive/streaming.py",
        old="            value = min(max(value, self._min), self._max)\n",
        new="            value = value\n",
        tests=(
            "test_assurance_guard_streaming.SubnormalMeanTests.test_restored_mean_rounded_beyond_the_maximum_is_clamped",
        ),
        origin="defect 22 of ADR-0499",
        meaning="the mean of subnormal data can fall outside the range of the data",
    ),
    Mutant(
        name="adr0499_weighted_mean_overflow_not_halved",
        path="uncertis/stats/descriptive/streaming.py",
        old="        if not (math.isfinite(delta) and math.isfinite(r)):\n",
        new="        if False:\n",
        tests=("test_assurance_guard_streaming.WeightedMeanOverflowTests",),
        origin="defect 23 of ADR-0499",
        meaning=(
            "the weighted mean overflows for data whose spread fits in the double range"
        ),
    ),
    Mutant(
        name="adr0499_weighted_mean_not_recentred",
        path="uncertis/stats/descriptive/streaming.py",
        old=(
            "        if not math.isfinite(new_mean):\n"
            "            new_shift, new_mean = _recentred"
        ),
        new="        if False:\n            new_shift, new_mean = _recentred",
        tests=(
            "test_assurance_guard_streaming.WeightedMeanOverflowTests.test_mean_whose_offset_from_the_first_value_overflows",
        ),
        origin="defect 23 of ADR-0499",
        meaning=(
            "the weighted mean becomes infinite when its offset from "
            "the first value overflows"
        ),
    ),
    Mutant(
        name="adr0499_weighted_variance_inf_returned",
        path="uncertis/stats/descriptive/streaming.py",
        old=(
            "        if not math.isfinite(value):\n"
            "            raise ValueError(\n"
            '                f"the {kind} variance exceeds'
        ),
        new=(
            "        if False:\n"
            "            raise ValueError(\n"
            '                f"the {kind} variance exceeds'
        ),
        tests=(
            "test_assurance_guard_streaming.WeightedMeanOverflowTests.test_unrepresentable_variance_is_refused_not_infinite",
        ),
        origin="defect 23 of ADR-0499",
        meaning=(
            "a weighted variance beyond the double range is returned "
            "as infinity instead of an error"
        ),
    ),
    Mutant(
        name="adr0499_state_bound_without_underflow_slack",
        path="uncertis/stats/descriptive/streaming.py",
        old=(
            "                    bound = math.sqrt(comoment[j][j] + "
            "slack) * math.sqrt(\n"
        ),
        new="                    bound = math.sqrt(comoment[j][j]) * math.sqrt(\n",
        tests=(
            "test_assurance_guard_streaming.StateRoundTripTests.test_underflowed_variance_with_a_surviving_comoment",
        ),
        origin="defect 24 of ADR-0499",
        meaning=(
            "a covariance state with an underflowed diagonal and a "
            "surviving co-moment is refused when read back"
        ),
    ),
    Mutant(
        name="adr0499_wilson_level_near_one_fails",
        path="uncertis/stats/descriptive/streaming.py",
        old="        if upper_probability < 1.0:\n",
        new="        if True:\n",
        tests=(
            "test_assurance_guard_streaming.WilsonIntervalLevelTests.test_levels_within_rounding_of_one",
        ),
        origin="defect 27 of ADR-0499",
        meaning=(
            "the Wilson interval fails for a confidence so close to "
            "one that the upper probability rounds to one"
        ),
    ),
    Mutant(
        name="adr0499_log_window_equal_tails_refused",
        path="uncertis/stats/distributions/derived/truncated.py",
        old="            return -math.inf if integral is None else integral\n",
        new="            return -math.inf\n",
        tests=(
            "test_assurance_guard_truncated.TinyAndDeepWindowTests.test_normal_windows",
        ),
        origin="defect 25 of ADR-0499",
        meaning=(
            "a narrow window whose two log tails round to the same "
            "double is refused as empty although it carries mass"
        ),
    ),
    Mutant(
        name="adr0499_zero_mass_window_accepted",
        path="uncertis/stats/distributions/derived/truncated.py",
        old="                if not mass > 0.0:\n",
        new="                if False:\n",
        tests=(
            "test_assurance_guard_truncated.TinyAndDeepWindowTests.test_zero_mass_windows_are_still_refused",
        ),
        origin="defect 25 of ADR-0499",
        meaning="a window with truly zero mass is accepted instead of refused",
    ),
    Mutant(
        name="adr0499_quantile_solver_skipped",
        path="uncertis/stats/distributions/derived/truncated.py",
        old="        if not self._z_direct:\n            if p <= 0.5:\n",
        new="        if False:\n            if p <= 0.5:\n",
        tests=(
            "test_assurance_guard_truncated.TinyWindowQuantileTests.test_quantile_median_of_a_flat_window",
        ),
        origin="defect 26 of ADR-0499",
        meaning="the quantile of a flat tiny window loses the small mass to rounding",
    ),
    Mutant(
        name="adr0499_isf_solver_skipped",
        path="uncertis/stats/distributions/derived/truncated.py",
        old="        if not self._z_direct:\n            if q == 0.0:\n",
        new="        if False:\n            if q == 0.0:\n",
        tests=(
            "test_assurance_guard_truncated.TinyAndDeepWindowTests.test_normal_windows",
        ),
        origin="defect 26 of ADR-0499",
        meaning=(
            "the inverse survival function of a deep-tail window loses "
            "the small mass to rounding"
        ),
    ),
    Mutant(
        name="adr0499_support_narrowing_removed",
        path="uncertis/stats/distributions/derived/truncated.py",
        old="        if math.isfinite(support_low) and support_low > lower:\n",
        new="        if False:\n",
        tests=(
            "test_assurance_guard_truncated.TinyWindowQuantileTests.test_uniform_window_distribution_function",
        ),
        origin="defect 26 of ADR-0499",
        meaning=(
            "a window reaching below the support of the base law is "
            "mapped over the empty part and the quantile is wrong"
        ),
    ),
    Mutant(
        name="adr0499_half_line_scale_absolute_unit",
        path="uncertis/stats/distributions/derived/truncated.py",
        old=(
            "        scale = max(abs(anchor), 2.0 * spread if "
            "math.isfinite(spread) else 0.0)\n"
        ),
        new="        scale = max(1.0, abs(anchor))\n",
        tests=("test_assurance_guard_truncated.HalfLineDeepTailScaleTests",),
        origin="defect 26 of ADR-0499",
        meaning=(
            "a half-line window of a base law with a small or large "
            "scale is inverted with a length that does not fit the "
            "law, so quantiles are wrong"
        ),
    ),
    Mutant(
        name="adr0499_half_line_residual_not_reversed",
        path="uncertis/stats/distributions/derived/truncated.py",
        old="            return -increasing_in_x if reverse else increasing_in_x\n",
        new="            return increasing_in_x\n",
        tests=("test_assurance_guard_truncated.HalfLineDeepTailScaleTests",),
        origin="defect 26 of ADR-0499",
        meaning=(
            "a window open below is inverted with a residual of the "
            "wrong sign, so quantiles and survival quantiles are wrong"
        ),
    ),
    Mutant(
        name="adr0499_half_line_scale_from_the_bound_alone",
        path="uncertis/stats/distributions/derived/truncated.py",
        old=(
            "        scale = max(abs(anchor), 2.0 * spread if "
            "math.isfinite(spread) else 0.0)\n"
        ),
        new="        scale = abs(anchor)\n",
        tests=(
            "test_assurance_guard_truncated.HalfLineDeepTailScaleTests.test_upper_half_line_that_starts_at_zero",
            "test_assurance_guard_truncated.HalfLineDeepTailScaleTests.test_lower_half_line_that_ends_at_zero",
        ),
        origin="defect 26 of ADR-0499",
        meaning=(
            "a half line that starts at zero is inverted with the "
            "length 1 whatever the scale of the base law, so its "
            "quantiles are wrong for a narrow law"
        ),
    ),
    Mutant(
        name="adr0499_log_uniform_bin_span_without_log1p",
        path="uncertis/stats/inference/bayesian/elicitation.py",
        old="        return math.log1p((upper - lower) / lower)",
        new="        return math.log(upper / lower)",
        tests=("test_assurance_guard_elicitation.LogUniformBinMoments",),
        origin="defect 28 of ADR-0499",
        meaning=(
            "the moments of a narrow log-uniform bin lose their digits "
            "because the logarithm of the ratio cancels"
        ),
    ),
    Mutant(
        name="adr0499_log_uniform_bin_variance_series_off",
        path="uncertis/stats/inference/bayesian/elicitation.py",
        old="        if span < _LOG_UNIFORM_SERIES_SPAN:",
        new="        if False:",
        tests=("test_assurance_guard_elicitation.LogUniformBinMoments",),
        origin="defect 28 of ADR-0499",
        meaning=(
            "the variance of a narrow log-uniform bin is computed by a "
            "cancelling formula and comes out wrong or negative"
        ),
    ),
    Mutant(
        name="adr0499_fitted_uniform_may_miss_statement",
        path="uncertis/stats/inference/bayesian/elicitation.py",
        old="        if not a <= v <= upper\n",
        new="        if False\n",
        tests=("test_assurance_guard_elicitation.FittedUniformContainsTheStatements",),
        origin="defect 29 of ADR-0499",
        meaning=(
            "a uniform law that does not contain one of the elicited "
            "statements is returned as a fit instead of being refused"
        ),
    ),
    Mutant(
        name="adr0499_simpson_reversal_by_product_sign",
        path="uncertis/stats/causal/discrete.py",
        old=(
            "        reversal=(naive_difference < 0.0 < "
            "adjusted_difference)\n"
            "        or (adjusted_difference < 0.0 < naive_difference),"
        ),
        new="        reversal=naive_difference * adjusted_difference < 0.0,",
        tests=("test_assurance_guard_causal_discrete.SimpsonReversalFlag",),
        origin="defect 30 of ADR-0499",
        meaning=(
            "the Simpson reversal flag is decided by the sign of a "
            "product, which underflows to zero at tiny rates and hides "
            "a real reversal"
        ),
    ),
    Mutant(
        name="adr0499_conditional_rows_not_renormalised",
        path="uncertis/stats/causal/discrete.py",
        old="                if total != 1.0:",
        new="                if False:",
        tests=("test_assurance_guard_causal_discrete.RowsAcceptedWithinTheTolerance",),
        origin="defect 31 of ADR-0499",
        meaning=(
            "conditional rows that sum to one only within the "
            "tolerance are used as they are, so the joint law is not "
            "normalised"
        ),
    ),
    Mutant(
        name="adr0499_from_counts_no_rescale",
        path="uncertis/stats/causal/discrete.py",
        old="math.ldexp(value, -exponent)",
        new="value",
        tests=("test_assurance_guard_causal_discrete.CountsWithAnOverflowingTotal",),
        origin="defect 36 of ADR-0499",
        meaning=(
            "counts whose total overflows the float range give "
            "infinite or nan probabilities instead of the correct "
            "ratios"
        ),
    ),
    Mutant(
        name="adr0499_unknown_variable_not_refused",
        path="uncertis/stats/causal/discrete.py",
        old="        if variable not in joint.domains:",
        new="        if False:",
        tests=("test_assurance_guard_causal_discrete.UnknownVariableOfTheComparison",),
        origin="defect 37 of ADR-0499",
        meaning=(
            "an unknown variable name in the naive or adjusted "
            "comparison fails with an unrelated error instead of "
            "naming the variable"
        ),
    ),
    Mutant(
        name="adr0499_quantile_fit_without_unit",
        path="uncertis/stats/inference/bayesian/elicitation.py",
        old=(
            "    exponent = (math.frexp(min(values))[1] + "
            "math.frexp(max(values))[1]) // 2 - 1"
        ),
        new="    exponent = 0",
        tests=("test_assurance_guard_elicitation.FitsAtEveryMagnitude",),
        origin="defect 32 of ADR-0499",
        meaning=(
            "quantile fits of positive families at extreme magnitudes "
            "lose accuracy or overflow because the data are not "
            "brought to a common unit"
        ),
    ),
    Mutant(
        name="adr0499_feedback_overflow_not_named",
        path="uncertis/stats/inference/bayesian/elicitation.py",
        old=(
            "    except OverflowError as error:\n"
            "        raise ValueError(\n"
            '            "a quantile'
        ),
        new=(
            "    except ZeroDivisionError as error:\n"
            "        raise ValueError(\n"
            '            "a quantile'
        ),
        tests=("test_assurance_guard_elicitation.FitsAtEveryMagnitude",),
        origin="defect 32 of ADR-0499",
        meaning=(
            "a fitted law whose quantiles exceed the float range "
            "raises a bare overflow error instead of the message "
            "naming the magnitude"
        ),
    ),
    Mutant(
        name="adr0499_pool_weights_not_scaled",
        path="uncertis/stats/inference/bayesian/elicitation.py",
        old="    exponent = math.frexp(max(weights))[1]\n    scaled",
        new="    exponent = 0\n    scaled",
        tests=("test_assurance_guard_elicitation.PoolsAtEveryMagnitude",),
        origin="defect 33 of ADR-0499",
        meaning=(
            "pool weights of extreme magnitude underflow or overflow "
            "instead of being scaled by their largest value"
        ),
    ),
    Mutant(
        name="adr0499_pool_zero_weight_unchecked",
        path="uncertis/stats/inference/bayesian/elicitation.py",
        old=(
            "    if any(x <= 0.0 for x in w):\n"
            "        raise ValueError(\n"
            '            "weights span'
        ),
        new='    if False:\n        raise ValueError(\n            "weights span',
        tests=("test_assurance_guard_elicitation.PoolsAtEveryMagnitude",),
        origin="defect 33 of ADR-0499",
        meaning=(
            "a weight so small against the largest that it underflows "
            "to zero is silently dropped from the opinion pool instead "
            "of being refused"
        ),
    ),
    Mutant(
        name="adr0499_normal_pool_without_unit",
        path="uncertis/stats/inference/bayesian/elicitation.py",
        old=(
            "        unit = math.ldexp(1.0, math.frexp(min(law.sigma "
            "for law in components))[1] - 1)"
        ),
        new="        unit = 1.0",
        tests=("test_assurance_guard_elicitation.PoolsAtEveryMagnitude",),
        origin="defect 33 of ADR-0499",
        meaning=(
            "the pool of normal laws with very small or very large "
            "scales loses accuracy because the common unit is not "
            "applied"
        ),
    ),
    Mutant(
        name="adr0499_pool_panels_integer_unchecked",
        path="uncertis/stats/inference/bayesian/elicitation.py",
        old="    if not panels.is_integer():",
        new="    if False:",
        tests=("test_assurance_guard_elicitation.PoolsAtEveryMagnitude",),
        origin="defect 35 of ADR-0499",
        meaning=(
            "the all-normal pool shortcut accepts a non-integer number "
            "of panels instead of refusing it"
        ),
    ),
    Mutant(
        name="adr0499_pool_tail_unchecked",
        path="uncertis/stats/inference/bayesian/elicitation.py",
        old=(
            '    eps = require_finite_real(tail, name="tail")\n'
            "    if not 0.0 < eps < 0.5:\n"
            '        raise ValueError("tail must lie in (0, 0.5)")\n'
            "    panels"
        ),
        new='    eps = require_finite_real(tail, name="tail")\n    panels',
        tests=("test_assurance_guard_elicitation.PoolsAtEveryMagnitude",),
        origin="defect 35 of ADR-0499",
        meaning=(
            "the all-normal pool shortcut accepts a tail probability "
            "outside (0, 0.5) instead of refusing it"
        ),
    ),
    Mutant(
        name="adr0499_intrinsic_range_overflow_not_named",
        path="uncertis/stats/inference/bayesian/elicitation.py",
        old=(
            "            except OverflowError as error:\n"
            "                raise ValueError(\n"
            '                    f"the intrinsic'
        ),
        new=(
            "            except ZeroDivisionError as error:\n"
            "                raise ValueError(\n"
            '                    f"the intrinsic'
        ),
        tests=("test_assurance_guard_elicitation.CookeAtEveryMagnitude",),
        origin="defect 34 of ADR-0499",
        meaning=(
            "an intrinsic range beyond the float range raises a bare "
            "overflow error instead of the message naming the item and "
            "the magnitude"
        ),
    ),
    Mutant(
        name="adr0499_cooke_weights_not_scaled",
        path="uncertis/stats/inference/bayesian/elicitation.py",
        old="    c_exponent = math.frexp(max(c))[1]",
        new="    c_exponent = 0",
        tests=("test_assurance_guard_elicitation.CookeAtEveryMagnitude",),
        origin="defect 34 of ADR-0499",
        meaning=(
            "Cooke weights from tiny calibration and information "
            "scores underflow to zero products, so the weights come "
            "out zero or wrong"
        ),
    ),
    Mutant(
        name="adr0499_decision_maker_weights_not_normalised",
        path="uncertis/stats/inference/bayesian/elicitation.py",
        old="    w = _normalised(w)\n    lower, upper",
        new="    lower, upper",
        tests=("test_assurance_guard_elicitation.CookeAtEveryMagnitude",),
        origin="defect 34 of ADR-0499",
        meaning=(
            "the Cooke decision maker builds its mixture from weights "
            "that are not scaled by their largest value, so weights of "
            "extreme magnitude overflow or underflow"
        ),
    ),
    Mutant(
        name="adr0499_law_property_overflow_counts_as_missing",
        path="uncertis/stats/inference/bayesian/elicitation.py",
        old="    except ArithmeticError:\n        return True",
        new="    except ZeroDivisionError:\n        return True",
        tests=("test_assurance_guard_elicitation.PoolsAtEveryMagnitude",),
        origin="defect 33 of ADR-0499",
        meaning=(
            "a law whose variance overflows makes the check for that "
            "attribute fail with a bare overflow error, so a valid "
            "pool of huge-scale laws is refused"
        ),
    ),
    Mutant(
        name="adr0499_jet_log_evaluated_before_domain_check",
        path="uncertis/stats/generative/_jet.py",
        old="            value = admath.log(u)\n            inverse = 1.0 / u\n",
        new="            inverse = 1.0 / u\n            value = admath.log(u)\n",
        tests=("test_assurance_guard_jet_hamiltonian.JetLogarithmDomain",),
        origin="defect 38 of ADR-0499",
        meaning=(
            "the logarithm of a jet outside its domain fails with an "
            "unrelated error or returns nan instead of a clear refusal"
        ),
    ),
    Mutant(
        name="adr0499_hamiltonian_failure_message_dropped",
        path="uncertis/stats/inference/mcmc/hamiltonian.py",
        old='            self.failure = f"{type(error).__name__}: {error}"',
        new="            self.failure = None",
        tests=("test_assurance_guard_jet_hamiltonian.GradientCallbackFailures",),
        origin="defect 39 of ADR-0499",
        meaning=(
            "when a gradient callback raises, the sampler's message no "
            "longer says which error the callback raised"
        ),
    ),
    Mutant(
        name="adr0499_hamiltonian_unit_metric_with_inverse_metric",
        path="uncertis/stats/inference/mcmc/hamiltonian.py",
        old='    if initial_inverse_metric is not None and kind == "unit":',
        new="    if False:",
        tests=(
            "test_assurance_guard_jet_hamiltonian.UnitMetricWithInitialInverseMetric",
        ),
        origin="defect 40 of ADR-0499",
        meaning=(
            "an initial inverse metric combined with the unit metric "
            "is silently ignored instead of being refused"
        ),
    ),
    Mutant(
        name="adr0500_density_at_bound_drawn_as_finite",
        path="uncertis/visualization/foundation_plots.py",
        old=(
            "    drawn = tuple((x, d) for x, d in zip(xs, densities, "
            "strict=True) if d < math.inf)\n"
        ),
        new=(
            "    drawn = tuple((x, d) for x, d in zip(xs, densities, "
            "strict=True) if d <= math.inf)\n"
        ),
        tests=(
            "test_assurance_guard_foundation_plots.ContinuousFunctionsInfiniteDensityTests",
        ),
        origin="defect 1 of ADR-0500",
        meaning=(
            "an infinite density at a bound of the support is passed "
            "to the line and the fill, so the figure fails or is drawn "
            "with a broken curve"
        ),
    ),
    Mutant(
        name="adr0500_not_a_number_density_accepted",
        path="uncertis/visualization/foundation_plots.py",
        old="        if math.isnan(density) or density == -math.inf:\n",
        new="        if False:\n",
        tests=(
            "test_assurance_guard_foundation_plots.ContinuousFunctionsInfiniteDensityTests",
        ),
        origin="defect 1 of ADR-0500",
        meaning=(
            "a density that is not a number is drawn instead of being "
            "refused with a message naming the point"
        ),
    ),
    Mutant(
        name="adr0500_both_widths_zero_not_stated",
        path="uncertis/visualization/foundation_plots.py",
        old="    if first == 0.0 and last == 0.0:\n",
        new="    if False:\n",
        tests=(
            "test_assurance_guard_foundation_plots.MonteCarloConvergenceTitleTests",
        ),
        origin="defect 2 of ADR-0500",
        meaning=(
            "two zero-width intervals raise a division error or get a "
            "growth title instead of a statement that both widths are "
            "zero"
        ),
    ),
    Mutant(
        name="adr0500_width_vanishing_not_stated",
        path="uncertis/visualization/foundation_plots.py",
        old="    if last == 0.0:\n",
        new="    if False:\n",
        tests=(
            "test_assurance_guard_foundation_plots.MonteCarloConvergenceTitleTests",
        ),
        origin="defect 2 of ADR-0500",
        meaning=(
            "an interval that shrinks to zero width gets a division by "
            "zero or a meaningless factor in its title"
        ),
    ),
    Mutant(
        name="adr0500_width_from_zero_not_stated",
        path="uncertis/visualization/foundation_plots.py",
        old="    if first == 0.0:\n",
        new="    if False:\n",
        tests=(
            "test_assurance_guard_foundation_plots.MonteCarloConvergenceTitleTests",
        ),
        origin="defect 2 of ADR-0500",
        meaning=(
            "an interval that starts at zero width gets a division by "
            "zero or a meaningless factor in its title"
        ),
    ),
    Mutant(
        name="adr0500_narrows_widens_swapped",
        path="uncertis/visualization/foundation_plots.py",
        old="{'narrows' if first > last else 'widens'}",
        new="{'narrows' if first < last else 'widens'}",
        tests=(
            "test_assurance_guard_foundation_plots.MonteCarloConvergenceTitleTests",
        ),
        origin="defect 2 of ADR-0500",
        meaning=(
            "the title says the interval narrows when it widens and the other way round"
        ),
    ),
    Mutant(
        name="adr0500_equal_widths_get_a_factor",
        path="uncertis/visualization/foundation_plots.py",
        old='    elif _three_digits(factor) == "1":\n',
        new="    elif False:\n",
        tests=(
            "test_assurance_guard_foundation_plots.MonteCarloConvergenceTitleTests",
        ),
        origin="defect 2 of ADR-0500",
        meaning="an unchanged width is titled as a change by a factor of one",
    ),
    Mutant(
        name="adr0500_cdf_upper_bound_not_checked",
        path="uncertis/visualization/foundation_plots.py",
        old=(
            "    if not -_CDF_ROUNDING_MARGIN <= value <= 1.0 + _CDF_ROUNDING_MARGIN:\n"
        ),
        new="    if not -_CDF_ROUNDING_MARGIN <= value:\n",
        tests=("test_assurance_guard_foundation_plots.FittedCdfModelValueTests",),
        origin="defect 3 of ADR-0500",
        meaning=(
            "a fitted distribution function that exceeds one is drawn "
            "as if it were a probability"
        ),
    ),
    Mutant(
        name="adr0500_cdf_rounding_margin_too_wide",
        path="uncertis/visualization/foundation_plots.py",
        old="_CDF_ROUNDING_MARGIN = 1e-9\n",
        new="_CDF_ROUNDING_MARGIN = 1e-3\n",
        tests=("test_assurance_guard_foundation_plots.FittedCdfModelValueTests",),
        origin="defect 3 of ADR-0500",
        meaning=(
            "a model value that is off by a thousandth outside the "
            "unit interval passes as rounding error"
        ),
    ),
    Mutant(
        name="adr0500_cdf_curve_values_not_checked",
        path="uncertis/visualization/foundation_plots.py",
        old=(
            "    model_curve = tuple(_checked_model_cdf(distribution, x) for x in xs)\n"
        ),
        new="    model_curve = tuple(distribution.cdf(x) for x in xs)\n",
        tests=("test_assurance_guard_foundation_plots.FittedCdfModelValueTests",),
        origin="defect 3 of ADR-0500",
        meaning=(
            "a model value that is not a probability inside the "
            "plotted range is drawn without a message"
        ),
    ),
    Mutant(
        name="adr0500_cdf_sample_values_not_checked",
        path="uncertis/visualization/foundation_plots.py",
        old="        model_value = _checked_model_cdf(distribution, value)\n",
        new="        model_value = distribution.cdf(value)\n",
        tests=("test_assurance_guard_foundation_plots.FittedCdfModelValueTests",),
        origin="defect 3 of ADR-0500",
        meaning=(
            "a model value that is not a probability at a sample point "
            "enters the distance and its annotation unchecked"
        ),
    ),
    Mutant(
        name="adr0500_oscillating_triple_accepted",
        path="uncertis/visualization/foundation_plots.py",
        old="    if (coarse - medium > 0.0) != (medium - fine > 0.0):\n",
        new="    if (coarse - medium > 0.0) == (medium - fine > 0.0):\n",
        tests=("test_assurance_guard_foundation_plots.RefinementConvergenceTests",),
        origin="defect 4 of ADR-0500",
        meaning=(
            "a monotone sequence is refused as oscillating and an "
            "oscillating one is drawn with a convergence claim"
        ),
    ),
    Mutant(
        name="adr0500_zero_error_accepted",
        path="uncertis/visualization/foundation_plots.py",
        old="    if 0.0 in errors:\n",
        new="    if False:\n",
        tests=("test_assurance_guard_foundation_plots.RefinementConvergenceTests",),
        origin="defect 4 of ADR-0500",
        meaning=(
            "an error that is zero is put on a logarithmic axis, "
            "giving a warning or a missing point"
        ),
    ),
    Mutant(
        name="adr0500_zero_gain_accepted",
        path="uncertis/visualization/foundation_plots.py",
        old="        if not (math.isfinite(gain) and gain > 0.0):\n",
        new="        if not (math.isfinite(gain) and gain >= 0.0):\n",
        tests=("test_assurance_guard_foundation_plots.EfficiencyGainTests",),
        origin="defect 5 of ADR-0500",
        meaning=(
            "a gain of exactly zero is accepted and has no position on "
            "the logarithmic axis"
        ),
    ),
    Mutant(
        name="adr0500_infinite_gain_accepted",
        path="uncertis/visualization/foundation_plots.py",
        old="        if not (math.isfinite(gain) and gain > 0.0):\n",
        new="        if not (gain > 0.0):\n",
        tests=("test_assurance_guard_foundation_plots.EfficiencyGainTests",),
        origin="defect 5 of ADR-0500",
        meaning=(
            "an infinite efficiency gain is accepted and the "
            "logarithmic axis cannot show it"
        ),
    ),
    Mutant(
        name="adr0500_boolean_bound_accepted",
        path="uncertis/visualization/foundation_plots.py",
        old="    if isinstance(value, bool) or not isinstance(value, int):\n",
        new="    if not isinstance(value, int):\n",
        tests=("test_assurance_guard_foundation_plots.IntegerPmfWindowTests",),
        origin="defect 6 of ADR-0500",
        meaning=(
            "True or False is accepted as an integer bound of the mass function window"
        ),
    ),
    Mutant(
        name="adr0500_empty_window_claims_peak",
        path="uncertis/visualization/foundation_plots.py",
        old="    if max(masses) > 0.0:\n",
        new="    if True:\n",
        tests=("test_assurance_guard_foundation_plots.IntegerPmfWindowTests",),
        origin="defect 6 of ADR-0500",
        meaning="a window without representable mass is titled as if it had a peak",
    ),
    Mutant(
        name="adr0500_negative_lower_bound_refused",
        path="uncertis/visualization/foundation_plots.py",
        old='    checked_lower = _require_integer(lower, name="lower")\n',
        new='    checked_lower = require_non_negative_integer(lower, name="lower")\n',
        tests=("test_assurance_guard_foundation_plots.IntegerPmfWindowTests",),
        origin="defect 6 of ADR-0500",
        meaning=(
            "a window that starts below zero is refused although the "
            "law is defined there"
        ),
    ),
    Mutant(
        name="adr0500_zero_half_width_accepted",
        path="uncertis/visualization/foundation_plots.py",
        old="    if half_width <= 0.0:\n",
        new="    if half_width < 0.0:\n",
        tests=("test_assurance_guard_foundation_plots.NormalPdfArgumentTests",),
        origin="defect 7 of ADR-0500",
        meaning=(
            "a half width of zero standard deviations is accepted and "
            "the grid degenerates to one point"
        ),
    ),
    Mutant(
        name="adr0500_single_point_grid_accepted",
        path="uncertis/visualization/foundation_plots.py",
        old=(
            "    if checked_points < 2:\n"
            '        raise ValueError("points must be at least two")\n'
            "    axes = new_axes(ax)\n"
            "    palette = active_palette()\n"
            "    mu, sigma = distribution.mu, distribution.sigma\n"
        ),
        new=(
            "    if checked_points < 1:\n"
            '        raise ValueError("points must be at least two")\n'
            "    axes = new_axes(ax)\n"
            "    palette = active_palette()\n"
            "    mu, sigma = distribution.mu, distribution.sigma\n"
        ),
        tests=("test_assurance_guard_foundation_plots.NormalPdfArgumentTests",),
        origin="defect 7 of ADR-0500",
        meaning="a grid of one point is accepted and the step is a division by zero",
    ),
    Mutant(
        name="adr0500_half_width_not_validated",
        path="uncertis/visualization/foundation_plots.py",
        old=(
            "    half_width = require_finite_real(standard_deviations, "
            'name="standard_deviations")\n'
        ),
        new="    half_width = standard_deviations\n",
        tests=("test_assurance_guard_foundation_plots.NormalPdfArgumentTests",),
        origin="defect 7 of ADR-0500",
        meaning=(
            "a half width that is not a finite number passes through "
            "and fails later with an unrelated error or draws nonsense"
        ),
    ),
    Mutant(
        name="adr0500_point_count_not_validated",
        path="uncertis/visualization/foundation_plots.py",
        old=(
            "    checked_points = _require_integer(points, "
            'name="points")\n'
            "    if checked_points < 2:\n"
            '        raise ValueError("points must be at least two")\n'
            "    axes = new_axes(ax)\n"
        ),
        new=(
            "    checked_points = points\n"
            "    if checked_points < 2:\n"
            '        raise ValueError("points must be at least two")\n'
            "    axes = new_axes(ax)\n"
        ),
        tests=("test_assurance_guard_foundation_plots.NormalPdfArgumentTests",),
        origin="defect 7 of ADR-0500",
        meaning=(
            "a point count that is not an integer passes through and "
            "fails later with an unrelated error"
        ),
    ),
    Mutant(
        name="adr0500_posterior_window_drop_too_small",
        path="uncertis/measurement/calibration/calibration_models.py",
        old="_WINDOW_DROP = 50.0\n",
        new="_WINDOW_DROP = 5.0\n",
        tests=(
            "test_assurance_guard_calibration_models.PosteriorAgainstQuadrature.test_reported_cases",
            "test_assurance_guard_calibration_models.PosteriorNormalLimit",
        ),
        origin="defect 8 of ADR-0500",
        meaning=(
            "the slope posterior window is cut where the density is "
            "still large, so the mean, spread and interval are visibly "
            "wrong"
        ),
    ),
    Mutant(
        name="adr0500_roots_flat_critical_point_needs_exact_zero",
        path="uncertis/measurement/calibration/calibration_models.py",
        old="        flat = [p for p in crit if abs(value(p, cs)) <= tol]\n",
        new="        flat = [p for p in crit if abs(value(p, cs)) <= 0.0]\n",
        tests=("test_assurance_guard_calibration_models.MultipleRoots",),
        origin="defect 9 of ADR-0500",
        meaning=(
            "a critical point that touches zero only up to rounding is "
            "not recognised, so a multiple root shows up as several "
            "roots"
        ),
    ),
    Mutant(
        name="adr0500_roots_no_clustering_of_flat_neighbours",
        path="uncertis/measurement/calibration/calibration_models.py",
        old="            if between and all(q in flat for q in between):\n",
        new="            if False:\n",
        tests=("test_assurance_guard_calibration_models.MultipleRoots",),
        origin="defect 9 of ADR-0500",
        meaning=(
            "roots separated only by flat critical points are never "
            "merged, so a double or triple root shows up as two or "
            "three roots"
        ),
    ),
    Mutant(
        name="adr0500_gof_zero_mean_allowed",
        path="uncertis/measurement/calibration/calibration_models.py",
        old="    if mean <= 0.0:\n",
        new="    if mean < 0.0:\n",
        tests=("test_assurance_guard_calibration_models.RefusalsNameTheirReason",),
        origin="defect 10 of ADR-0500",
        meaning=(
            "a goodness-of-fit test on counts that are all zero is not "
            "refused by name and fails later without a stated reason"
        ),
    ),
    Mutant(
        name="adr0500_gof_zero_total_frequency_allowed",
        path="uncertis/measurement/calibration/calibration_models.py",
        old='    if m < 1:\n        raise ValueError("frequencies must not all be zero',
        new='    if m < 0:\n        raise ValueError("frequencies must not all be zero',
        tests=("test_assurance_guard_calibration_models.RefusalsNameTheirReason",),
        origin="defect 10 of ADR-0500",
        meaning=(
            "a goodness-of-fit test with every frequency zero is not "
            "refused by name and ends in a division by zero"
        ),
    ),
    Mutant(
        name="adr0500_origin_fit_all_x_zero_allowed",
        path="uncertis/measurement/calibration/calibration_models.py",
        old="    if all(a == 0.0 for a in xs):\n",
        new="    if False:\n",
        tests=(
            "test_assurance_guard_calibration_models.RefusalsNameTheirReason.test_slope_with_every_x_zero",
        ),
        origin="defect 10 of ADR-0500",
        meaning=(
            "a line through the origin fitted to reference values that "
            "are all zero fails without saying that the slope is not "
            "identified"
        ),
    ),
    Mutant(
        name="adr0500_count_fraction_truncated",
        path="uncertis/measurement/calibration/calibration_models.py",
        old="    if v != math.floor(v):\n",
        new="    if False:\n",
        tests=("test_assurance_guard_calibration_models.NonIntegerCountsAreRefused",),
        origin="defect 11 of ADR-0500",
        meaning=(
            "a fractional count is silently truncated to an integer "
            "instead of being refused"
        ),
    ),
    Mutant(
        name="adr0500_variance_prior_shape_zero_allowed",
        path="uncertis/measurement/calibration/calibration_models.py",
        old="        if shape <= 0.0:\n",
        new="        if shape < 0.0:\n",
        tests=("test_assurance_guard_calibration_models.VariancePriorIsValidated",),
        origin="defect 12 of ADR-0500",
        meaning=(
            "a variance prior shape of zero is accepted and gives a "
            "meaningless posterior"
        ),
    ),
    Mutant(
        name="adr0500_variance_prior_scale_factor_zero_allowed",
        path="uncertis/measurement/calibration/calibration_models.py",
        old="    if factor <= 0.0:\n",
        new="    if factor < 0.0:\n",
        tests=("test_assurance_guard_calibration_models.VariancePriorIsValidated",),
        origin="defect 12 of ADR-0500",
        meaning=(
            "a variance prior scale factor of zero is accepted and the "
            "posterior fails with a log of zero"
        ),
    ),
    Mutant(
        name="adr0500_eiv_zero_ratio_counted_positive",
        path="uncertis/measurement/calibration/calibration_models.py",
        old="    if not any(a / b > 0.0 for a, b in zip(xs, rs, strict=True)):\n",
        new="    if not any(a / b >= 0.0 for a, b in zip(xs, rs, strict=True)):\n",
        tests=(
            "test_assurance_guard_calibration_models.ProportionalEIVSlopeSign.test_a_zero_ratio_is_not_a_positive_one_and_the_ranges_are_the_data",
        ),
        origin="defect 13 of ADR-0500",
        meaning=(
            "data whose only non-negative ratio is zero are not "
            "refused by name, so the user gets no hint that only "
            "positive slopes are supported"
        ),
    ),
    Mutant(
        name="adr0500_logistic_covariate_not_scaled",
        path="uncertis/measurement/calibration/calibration_models.py",
        old="    t = [(xi - c) / span for xi in xs]\n",
        new="    t = [(xi - c) for xi in xs]\n",
        tests=(
            "test_assurance_guard_calibration_models.ScaleEquivariance.test_logistic_fit_of_rescaled_covariate",
        ),
        origin="defect 14 of ADR-0500",
        meaning=(
            "the logistic fit works on the raw covariate, so a "
            "covariate of very large or very small magnitude fails or "
            "loses accuracy"
        ),
    ),
    Mutant(
        name="adr0500_origin_fit_absolute_inverse_variance_weights",
        path="uncertis/measurement/calibration/calibration_models.py",
        old="        w = [(floor / a) ** 2 for a in u]\n",
        new="        w = [1.0 / (a * a) for a in u]\n",
        tests=(
            "test_assurance_guard_calibration_models.ScaleEquivariance.test_origin_line_fit_rescaled_repeat_sd",
        ),
        origin="defect 14 of ADR-0500",
        meaning=(
            "inverse-variance weights are formed from absolute "
            "variances, so tiny or huge repeat standard deviations "
            "overflow or underflow"
        ),
    ),
    Mutant(
        name="adr0500_eiv_no_common_uncertainty_scale",
        path="uncertis/measurement/calibration/calibration_models.py",
        old="    q = max(*uxn, *urn)\n",
        new="    q = 1.0\n",
        tests=(
            "test_assurance_guard_calibration_models.ScaleEquivariance.test_proportional_eiv_common_uncertainty_scale",
        ),
        origin="defect 14 of ADR-0500",
        meaning=(
            "the errors-in-variables fit does not bring the "
            "uncertainties to a common scale, so very large or small "
            "uncertainties lose accuracy"
        ),
    ),
    Mutant(
        name="adr0500_monte_carlo_unconverged_refits_not_counted",
        path="uncertis/measurement/calibration/calibration_models.py",
        old="        unconverged += 0 if refit.converged else 1\n",
        new="        unconverged += 0\n",
        tests=(
            "test_assurance_guard_calibration_models.MonteCarloReportsWhatItDid.test_guenther_possolo_counts_unconverged_refits",
        ),
        origin="defect 15 of ADR-0500",
        meaning=(
            "the Monte Carlo result always gives zero unconverged "
            "refits, hiding that some refits did not converge"
        ),
    ),
    Mutant(
        name="adr0500_eiv_monte_carlo_refit_failure_not_named",
        path="uncertis/measurement/calibration/calibration_models.py",
        old=(
            "        except ValueError as exc:\n"
            "            raise ValueError(\n"
            '                f"the slope of simulated data set'
        ),
        new=(
            "        except ZeroDivisionError as exc:\n"
            "            raise ValueError(\n"
            '                f"the slope of simulated data set'
        ),
        tests=(
            "test_assurance_guard_calibration_models.MonteCarloReportsWhatItDid.test_proportional_eiv_monte_carlo_names_the_cause",
        ),
        origin="defect 15 of ADR-0500",
        meaning=(
            "when a simulated data set cannot be refitted the plain "
            "internal error escapes without saying which data set "
            "failed or why"
        ),
    ),
    Mutant(
        name="adr0500_posterior_edge_first_step_absolute",
        path="uncertis/measurement/calibration/calibration_models.py",
        old=(
            "    lo = _posterior_edge(log_density, min(kept + [mode]), "
            "-1.0, floor, scale_list[0])\n"
        ),
        new=(
            "    lo = _posterior_edge(log_density, min(kept + [mode]), "
            "-1.0, floor, 1.0)\n"
        ),
        tests=(
            "test_assurance_guard_calibration_models.ScaleEquivariance.test_slope_posterior_of_rescaled_data",
        ),
        origin="defect 14 of ADR-0500",
        meaning=(
            "the search for the lower end of the posterior window "
            "starts with an absolute step of one, so the interval of "
            "very small or very large slopes is placed inaccurately"
        ),
    ),
    Mutant(
        name="adr0500_condition_limit_of_log_det_removed",
        path="uncertis/measurement/design/optimal/classical.py",
        old=(
            "    if condition > _MAX_CONDITION_LOG_DET:\n"
            "        raise "
            "ValueError(_ILL_CONDITIONED.format(condition))\n"
        ),
        new=(
            "    if condition > 1e300:\n"
            "        raise "
            "ValueError(_ILL_CONDITIONED.format(condition))\n"
        ),
        tests=(
            "test_assurance_guard_design_optimal.InverseBasedCriteriaAwayFromTheOrigin",
        ),
        origin="defect 16 of ADR-0500",
        meaning=(
            "a determinant of an ill-conditioned design is returned as "
            "a number instead of being refused"
        ),
    ),
    Mutant(
        name="adr0500_condition_limit_of_variances_removed",
        path="uncertis/measurement/design/optimal/classical.py",
        old="        if self.condition > _MAX_CONDITION_VALUES:\n",
        new="        if self.condition > 1e300:\n",
        tests=(
            "test_assurance_guard_design_optimal.InverseBasedCriteriaAwayFromTheOrigin",
        ),
        origin="defect 16 of ADR-0500",
        meaning=(
            "variances and certificates of a design that cannot be "
            "certified are returned as if they were exact"
        ),
    ),
    Mutant(
        name="adr0500_too_few_support_points_not_singular",
        path="uncertis/measurement/design/optimal/classical.py",
        old="    if len(kept) < p:\n        return None\n",
        new="    if len(kept) < 0:\n        return None\n",
        tests=(
            "test_assurance_guard_design_optimal.InverseBasedCriteriaAwayFromTheOrigin",
        ),
        origin="defect 16 of ADR-0500",
        meaning=(
            "a design with fewer support points than basis functions "
            "is not treated as singular"
        ),
    ),
    Mutant(
        name="adr0500_log_det_without_factor_two",
        path="uncertis/measurement/design/optimal/classical.py",
        old=(
            "        return -math.inf if frame is None else 2.0 * "
            "frame.half_log_det\n"
            "    if frame is not None:"
        ),
        new=(
            "        return -math.inf if frame is None else "
            "frame.half_log_det\n"
            "    if frame is not None:"
        ),
        tests=("test_assurance_guard_design_optimal.DCriterionAwayFromTheOrigin",),
        origin="defect 16 of ADR-0500",
        meaning=(
            "the log determinant of the information matrix is half of its true value"
        ),
    ),
    Mutant(
        name="adr0500_column_scales_left_out_of_log_det",
        path="uncertis/measurement/design/optimal/classical.py",
        old="    half = math.fsum(math.log(s) for s in scale) + math.fsum(",
        new="    half = 0.0 + math.fsum(",
        tests=("test_assurance_guard_design_optimal.DCriterionAwayFromTheOrigin",),
        origin="defect 16 of ADR-0500",
        meaning=(
            "the log determinant ignores the column scales, so it "
            "changes when the design is shifted or rescaled"
        ),
    ),
    Mutant(
        name="adr0500_optimal_design_log_det_without_basis_change",
        path="uncertis/measurement/design/optimal/classical.py",
        old="        transformed_log_det + 2.0 * frame.half_log_det,",
        new="        transformed_log_det,",
        tests=("test_assurance_guard_design_optimal.DOptimalDesignAwayFromTheOrigin",),
        origin="defect 16 of ADR-0500",
        meaning=(
            "the log determinant returned by the D-optimal search is "
            "off by the constant of the change of basis"
        ),
    ),
    Mutant(
        name="adr0500_coordinates_ignore_column_scales",
        path="uncertis/measurement/design/optimal/classical.py",
        old=(
            "        target = [value / s for value, s in zip(row, "
            "self.scale, strict=True)]"
        ),
        new=(
            "        target = [value for value, s in zip(row, self.scale, strict=True)]"
        ),
        tests=("test_assurance_guard_design_optimal.BasisAndCriterionRange",),
        origin="defect 16 of ADR-0500",
        meaning=(
            "candidate points are mapped to orthonormal coordinates "
            "without the column scales, so tiny or huge candidates are "
            "searched wrongly"
        ),
    ),
    Mutant(
        name="adr0500_search_keeps_raw_basis_rows",
        path="uncertis/measurement/design/optimal/classical.py",
        old="    rows = tuple(frame.coordinates(row) for row in original_rows)",
        new="    rows = original_rows",
        tests=("test_assurance_guard_design_optimal.BasisAndCriterionRange",),
        origin="defect 16 of ADR-0500",
        meaning=(
            "the D-optimal search works on raw monomial rows and is "
            "misled away from the origin"
        ),
    ),
    Mutant(
        name="adr0500_underdetermined_e_criterion_not_zero",
        path="uncertis/measurement/design/optimal/classical.py",
        old="    if len(kept) < len(rows[0]):\n        return 0.0\n",
        new="    if len(kept) < 0:\n        return 0.0\n",
        tests=(
            "test_assurance_guard_design_optimal.InverseBasedCriteriaAwayFromTheOrigin",
        ),
        origin="defect 16 of ADR-0500",
        meaning="the E criterion of an underdetermined design is not zero",
    ),
    Mutant(
        name="adr0500_singular_candidate_set_accepted",
        path="uncertis/measurement/design/optimal/classical.py",
        old=(
            "    frame = _frame(original_rows, [1.0] * len(points))\n"
            "    if frame is None:\n"
        ),
        new="    frame = _frame(original_rows, [1.0] * len(points))\n    if False:\n",
        tests=("test_assurance_guard_design_optimal.BasisAndCriterionRange",),
        origin="defect 16 of ADR-0500",
        meaning=(
            "a candidate set that spans too few directions is not refused with a reason"
        ),
    ),
    Mutant(
        name="adr0500_effects_accept_entries_other_than_unit",
        path="uncertis/measurement/design/factorial/two_level.py",
        old="            if entry not in (-1.0, 1.0):\n",
        new="            if False:\n",
        tests=("test_assurance_guard_design_two_level.EffectsOfPlusMinusOneDesigns",),
        origin="defect 17 of ADR-0500",
        meaning=(
            "effects of a design with entries other than -1 and +1 are "
            "estimated with the wrong divisor"
        ),
    ),
    Mutant(
        name="adr0500_effects_accept_duplicate_terms",
        path="uncertis/measurement/design/factorial/two_level.py",
        old="        if repeated:\n",
        new="        if False:\n",
        tests=("test_assurance_guard_design_two_level.DuplicateTerms",),
        origin="defect 18 of ADR-0500",
        meaning="a term listed twice is silently counted twice in the effects",
    ),
    Mutant(
        name="adr0500_lenth_accepts_zero_pse",
        path="uncertis/measurement/design/factorial/two_level.py",
        old="    if pse == 0.0:\n",
        new="    if pse < 0.0:\n",
        tests=("test_assurance_guard_design_two_level.LenthZeroPseudoStandardError",),
        origin="defect 19 of ADR-0500",
        meaning=(
            "the Lenth test returns a zero pseudo standard error and "
            "meaningless statistics"
        ),
    ),
    Mutant(
        name="adr0500_lenth_empty_trimmed_set_not_zero",
        path="uncertis/measurement/design/factorial/two_level.py",
        old="    pse = 1.5 * _median(trimmed) if trimmed else 0.0\n",
        new="    pse = 1.5 * _median(trimmed) if trimmed else 1.0\n",
        tests=("test_assurance_guard_design_two_level.LenthZeroPseudoStandardError",),
        origin="defect 19 of ADR-0500",
        meaning=(
            "when every contrast is trimmed away the pseudo standard "
            "error is invented instead of refused"
        ),
    ),
    Mutant(
        name="adr0500_foldover_accepts_text_columns",
        path="uncertis/measurement/design/factorial/two_level.py",
        old="        if isinstance(columns, str):\n",
        new="        if False:\n",
        tests=("test_assurance_guard_design_two_level.FoldoverColumns",),
        origin="defect 20 of ADR-0500",
        meaning="foldover treats a string as a list of columns instead of refusing it",
    ),
    Mutant(
        name="adr0500_foldover_accepts_out_of_range_columns",
        path="uncertis/measurement/design/factorial/two_level.py",
        old="            if not 0 <= index < width:\n",
        new="            if False:\n",
        tests=("test_assurance_guard_design_two_level.FoldoverColumns",),
        origin="defect 20 of ADR-0500",
        meaning="foldover accepts column indices outside the design",
    ),
    Mutant(
        name="adr0500_foldover_accepts_non_integer_columns",
        path="uncertis/measurement/design/factorial/two_level.py",
        old="            if isinstance(index, bool) or not isinstance(index, int):\n",
        new="            if False:\n",
        tests=("test_assurance_guard_design_two_level.FoldoverColumns",),
        origin="defect 20 of ADR-0500",
        meaning="foldover accepts columns that are not integers",
    ),
    Mutant(
        name="adr0500_full_factorial_resolution_fails",
        path="uncertis/measurement/design/factorial/two_level.py",
        old=(
            "        if not self.defining_words:\n"
            "            return None\n"
            '        return min(len(w.lstrip("+-")) for w in '
            "self.defining_words)\n"
            "\n"
            "    @property\n"
        ),
        new=(
            '        return min(len(w.lstrip("+-")) for w in '
            "self.defining_words)\n"
            "\n"
            "    @property\n"
        ),
        tests=("test_assurance_guard_design_two_level.FullFactorialRelation",),
        origin="defect 21 of ADR-0500",
        meaning=(
            "the resolution of a full factorial fails with an error "
            "instead of being none"
        ),
    ),
    Mutant(
        name="adr0500_full_factorial_defining_relation_empty",
        path="uncertis/measurement/design/factorial/two_level.py",
        old='        if not self.defining_words:\n            return "I"\n',
        new="",
        tests=("test_assurance_guard_design_two_level.FullFactorialRelation",),
        origin="defect 21 of ADR-0500",
        meaning=(
            "the defining relation of a full factorial is printed as "
            "'I =' with nothing after it"
        ),
    ),
    Mutant(
        name="adr0500_estimability_accepts_negative_rtol",
        path="uncertis/measurement/design/factorial/two_level.py",
        old="    if tolerance < 0.0:\n",
        new="    if False:\n",
        tests=("test_assurance_guard_design_two_level.EstimabilityAtExtremeScales",),
        origin="defect 22 of ADR-0500",
        meaning="a negative relative tolerance is accepted by the estimability check",
    ),
    Mutant(
        name="adr0500_estimability_columns_not_rescaled",
        path="uncertis/measurement/design/factorial/two_level.py",
        old="    vectors = [_unit_scaled(v) for v in vectors]\n",
        new="",
        tests=("test_assurance_guard_design_two_level.EstimabilityAtExtremeScales",),
        origin="defect 22 of ADR-0500",
        meaning="the estimability check misjudges columns at extreme scales",
    ),
    Mutant(
        name="adr0500_decode_overflows_for_wide_ranges",
        path="uncertis/measurement/design/factorial/two_level.py",
        old=(
            "        centre = 0.5 * self.low + 0.5 * self.high\n"
            "        half = 0.5 * self.high - 0.5 * self.low\n"
            "        return centre + require_finite_real(coded"
        ),
        new=(
            "        centre = 0.5 * (self.low + self.high)\n"
            "        half = 0.5 * (self.high - self.low)\n"
            "        return centre + require_finite_real(coded"
        ),
        tests=("test_assurance_guard_design_two_level.FactorRangeOverflow",),
        origin="defect 23 of ADR-0500",
        meaning="decoding a factor with a very wide range overflows to infinity",
    ),
    Mutant(
        name="adr0500_encode_shift_overflow_unhandled",
        path="uncertis/measurement/design/factorial/two_level.py",
        old="        if math.isinf(shifted):\n",
        new="        if False:\n",
        tests=("test_assurance_guard_design_two_level.FactorRangeOverflow",),
        origin="defect 23 of ADR-0500",
        meaning=(
            "encoding a value whose shift overflows gives infinity "
            "instead of a correct level"
        ),
    ),
    Mutant(
        name="adr0500_randomization_tie_tolerance_absolute_floor",
        path="uncertis/measurement/design/factorial/two_level.py",
        old="    tol = 1e-9 * scale * math.fsum(abs(v) for v in y)\n",
        new="    tol = 1e-9 * max(scale * math.fsum(abs(v) for v in y), 1e-300)\n",
        tests=("test_assurance_guard_design_two_level.RandomizationAtExtremeScales",),
        origin="defect 23 of ADR-0500",
        meaning=(
            "the randomization test at tiny scales treats distinct "
            "values as ties and gives a wrong p-value"
        ),
    ),
    Mutant(
        name="adr0500_condensed_drops_weight_equal_to_threshold",
        path="uncertis/measurement/design/optimal/classical.py",
        old="if w >= threshold and w > 0.0",
        new="if w > threshold and w > 0.0",
        tests=("test_assurance_guard_design_optimal.ExactDesignGuards",),
        origin="defect 25 of ADR-0500",
        meaning="condensing a design drops a point whose weight equals the threshold",
    ),
    Mutant(
        name="adr0500_exact_design_accepts_repeated_points",
        path="uncertis/measurement/design/optimal/classical.py",
        old="        if len(set(points)) != len(points):\n",
        new="        if False:\n",
        tests=("test_assurance_guard_design_optimal.ExactDesignGuards",),
        origin="defect 24 of ADR-0500",
        meaning="an exact design with repeated support points is accepted",
    ),
    Mutant(
        name="adr0500_rounding_does_not_pool_repeated_points",
        path="uncertis/measurement/design/optimal/classical.py",
        old="        pooled[point] = pooled.get(point, 0.0) + weight\n",
        new="        pooled[(point, len(pooled))] = weight\n",
        tests=("test_assurance_guard_design_optimal.ExactDesignGuards",),
        origin="defect 24 of ADR-0500",
        meaning=(
            "rounding an approximate design with repeated points "
            "treats them as distinct and gives a wrong allocation"
        ),
    ),
    Mutant(
        name="adr0500_exchange_does_not_check_basis_length",
        path="uncertis/measurement/design/optimal/classical.py",
        old="            cache[point] = _basis_vector(basis, point, size)\n",
        new="            cache[point] = _basis_vector(basis, point)\n",
        tests=("test_assurance_guard_design_optimal.ExactDesignGuards",),
        origin="defect 24 of ADR-0500",
        meaning=(
            "a basis whose vectors differ in length does not raise the "
            "documented error in the exchange search"
        ),
    ),
    Mutant(
        name="adr0500_basis_overflow_not_named",
        path="uncertis/measurement/design/optimal/classical.py",
        old="        except OverflowError:\n",
        new="        except ZeroDivisionError:\n",
        tests=("test_assurance_guard_design_optimal.BasisAndCriterionRange",),
        origin="defect 26 of ADR-0500",
        meaning=(
            "an overflow in the monomial basis is blamed on a singular "
            "matrix without a reason"
        ),
    ),
    Mutant(
        name="adr0500_criterion_type_not_checked",
        path="uncertis/measurement/design/optimal/classical.py",
        old="    if not isinstance(criterion, str):\n",
        new="    if False:\n",
        tests=("test_assurance_guard_design_optimal.BasisAndCriterionRange",),
        origin="defect 26 of ADR-0500",
        meaning=(
            "a criterion that is not a string gives an unrelated error "
            "instead of a type error"
        ),
    ),
    Mutant(
        name="adr0500_underflowed_basis_function_not_named",
        path="uncertis/measurement/design/optimal/classical.py",
        old="            + _vanishing_function_note(original_rows)\n",
        new='            + ""\n',
        tests=("test_assurance_guard_design_optimal.BasisAndCriterionRange",),
        origin="defect 26 of ADR-0500",
        meaning=(
            "an underflowed basis function is blamed on a singular "
            "matrix without naming it"
        ),
    ),
    Mutant(
        name="adr0500_condition_refusal_removed",
        path="uncertis/measurement/calibration/calibration_gain_quadratic.py",
        old="    if not condition <= _MAX_DESIGN_CONDITION:\n",
        new="    if False:\n",
        tests=(
            "test_assurance_guard_calibration_quadratic.QuadraticFitAwayFromOriginTests.test_ill_conditioned_design_is_refused",
        ),
        origin="defect 27 of ADR-0500",
        meaning=(
            "a fit on an ill-conditioned design is returned with "
            "meaningless coefficients instead of being refused"
        ),
    ),
    Mutant(
        name="adr0500_design_centre_dropped",
        path="uncertis/measurement/calibration/calibration_gain_quadratic.py",
        old=(
            "    return tuple(0.5 * lo + 0.5 * hi for lo, hi in "
            "zip(lows, highs, strict=True)), half\n"
        ),
        new="    return tuple(0.0 * lo for lo in lows), half\n",
        tests=(
            "test_assurance_guard_calibration_quadratic.QuadraticFitAwayFromOriginTests.test_coefficients_and_covariance_over_offsets",
        ),
        origin="defect 27 of ADR-0500",
        meaning=(
            "references far from the origin are fitted in an uncentred "
            "frame and lose accuracy"
        ),
    ),
    Mutant(
        name="adr0500_constant_reference_accepted",
        path="uncertis/measurement/calibration/calibration_gain_quadratic.py",
        old="    if any(h == 0.0 for h in half):\n",
        new="    if False:\n",
        tests=(
            "test_assurance_guard_calibration_quadratic.QuadraticFitAwayFromOriginTests.test_constant_reference_is_refused",
        ),
        origin="defect 27 of ADR-0500",
        meaning=(
            "a quantity whose reference takes a single value is fitted "
            "instead of being refused"
        ),
    ),
    Mutant(
        name="adr0500_reproduction_test_removed",
        path="uncertis/measurement/calibration/calibration_gain_quadratic.py",
        old="            if not abs(r[i]) <= allowance:\n",
        new="            if False:\n",
        tests=(
            "test_assurance_guard_calibration_quadratic.QuadraticInverseNoRootTests.test_reading_below_the_minimum_does_not_converge",
        ),
        origin="defect 28 of ADR-0500",
        meaning=(
            "a stationary point is declared converged for a reading "
            "that no reference vector gives"
        ),
    ),
    Mutant(
        name="adr0500_reproduction_checked_only_off_the_diagonal",
        path="uncertis/measurement/calibration/calibration_gain_quadratic.py",
        old="    if not reason and p == q:\n",
        new="    if not reason and p != q:\n",
        tests=(
            "test_assurance_guard_calibration_quadratic.QuadraticInverseNoRootTests.test_reading_below_the_minimum_does_not_converge",
        ),
        origin="defect 28 of ADR-0500",
        meaning=(
            "the check that the reading is reproduced is applied to "
            "the wrong quantities, so an unreachable reading is "
            "declared converged"
        ),
    ),
    Mutant(
        name="adr0500_term_indices_truncated_to_integers",
        path="uncertis/measurement/calibration/calibration_gain_quadratic.py",
        old="            k, level = operator.index(k), operator.index(level)\n",
        new="            k, level = int(k), int(level)\n",
        tests=(
            "test_assurance_guard_calibration_quadratic.QuadraticTermIndexTests.test_non_integer_indices_are_refused",
        ),
        origin="defect 29 of ADR-0500",
        meaning=(
            "a fractional term index is silently truncated and the wrong term is used"
        ),
    ),
    Mutant(
        name="adr0500_rotation_axis_not_scaled",
        path="uncertis/measurement/signal/instruments.py",
        old="    scaled = tuple(a / peak for a in comps)\n",
        new="    scaled = comps\n",
        tests=("test_assurance_guard_instruments.RotationMatrixMagnitudeTests",),
        origin="defect 30 of ADR-0500",
        meaning=(
            "rotation about an axis of extreme magnitude overflows or "
            "underflows and returns a wrong matrix"
        ),
    ),
    Mutant(
        name="adr0500_rotation_angle_not_checked",
        path="uncertis/measurement/signal/instruments.py",
        old='    theta = require_finite_real(angle, name="angle")\n',
        new="    theta = angle\n",
        tests=(
            "test_assurance_guard_instruments.RotationMatrixMagnitudeTests.test_non_finite_input_is_refused",
        ),
        origin="defect 30 of ADR-0500",
        meaning=(
            "a non-finite rotation angle is accepted and yields a "
            "matrix of not-a-number values"
        ),
    ),
    Mutant(
        name="adr0500_distinct_codes_by_bankers_rounding",
        path="uncertis/measurement/signal/instruments.py",
        old="    distinct = _distinct_codes(xs, h)\n",
        new="    distinct = len({round(v / h) for v in xs})\n",
        tests=(
            "test_assurance_guard_instruments.DistinctCodesTests.test_half_integer_readings_are_three_codes",
        ),
        origin="defect 31 of ADR-0500",
        meaning=(
            "readings at half-integer positions are counted as fewer "
            "distinct codes than the quantizer produces"
        ),
    ),
    Mutant(
        name="adr0500_any_gap_opens_a_new_code",
        path="uncertis/measurement/signal/instruments.py",
        old="        if count == 0 or v - anchor > half:\n",
        new="        if count == 0 or v - anchor > 0.0:\n",
        tests=(
            "test_assurance_guard_instruments.DistinctCodesTests.test_repeated_readings_are_one_code",
        ),
        origin="defect 31 of ADR-0500",
        meaning=(
            "repeated or nearly equal readings are counted as several distinct codes"
        ),
    ),
    Mutant(
        name="adr0500_spread_overflow_not_refused",
        path="uncertis/measurement/signal/instruments.py",
        old="    if not math.isfinite(s):\n",
        new="    if False:\n",
        tests=(
            "test_assurance_guard_instruments.DistinctCodesTests.test_spread_that_cannot_be_represented_is_refused",
        ),
        origin="defect 31 of ADR-0500",
        meaning=(
            "a spread that overflows is returned as infinite instead of being refused"
        ),
    ),
    Mutant(
        name="adr0500_quantize_without_edge_correction",
        path="uncertis/measurement/signal/instruments.py",
        old="        if abs(z) < _EXACT_CODE:\n",
        new="        if False:\n",
        tests=(
            "test_assurance_guard_instruments.QuantizerEdgeTests.test_codes_agree_with_edges_at_every_edge",
        ),
        origin="defect 32 of ADR-0500",
        meaning=(
            "a reading exactly at a bin edge or just below it falls into the wrong code"
        ),
    ),
    Mutant(
        name="adr0500_quantize_infinite_position_not_saturated",
        path="uncertis/measurement/signal/instruments.py",
        old="            if z > 0.0 and self.code_max is not None:\n",
        new="            if False:\n",
        tests=(
            "test_assurance_guard_instruments.QuantizerEdgeTests.test_huge_value_saturates_a_clipped_quantizer",
        ),
        origin="defect 32 of ADR-0500",
        meaning=(
            "a huge or infinite position on a clipped quantizer is not "
            "saturated at the last code"
        ),
    ),
    Mutant(
        name="adr0500_zero_width_bin_not_refused",
        path="uncertis/measurement/signal/instruments.py",
        old="        if not lo < hi:\n",
        new="        if False:\n",
        tests=(
            "test_assurance_guard_instruments.QuantizerProbabilityGuardTests.test_step_below_the_resolution_of_mu_is_refused",
        ),
        origin="defect 32 of ADR-0500",
        meaning=(
            "a step finer than the resolution of the mean gives "
            "zero-width bins and silent zero probabilities"
        ),
    ),
    Mutant(
        name="adr0500_support_limit_removed",
        path="uncertis/measurement/signal/instruments.py",
        old="        if hi - lo + 1 > _MAX_CODES:\n",
        new="        if False:\n",
        tests=(
            "test_assurance_guard_instruments.QuantizerProbabilityGuardTests.test_support_limit_applies_to_the_count_of_codes",
        ),
        origin="defect 32 of ADR-0500",
        meaning=(
            "a quantizer with an astronomically large support is "
            "enumerated instead of being refused"
        ),
    ),
    Mutant(
        name="adr0500_latent_fit_reversed_bounds_accepted",
        path="uncertis/measurement/signal/instruments.py",
        old="        if lo > hi:\n",
        new="        if False:\n",
        tests=(
            "test_assurance_guard_instruments.LatentFitBoundsTests.test_reversed_or_non_finite_bounds_are_refused",
        ),
        origin="defect 32 of ADR-0500",
        meaning=(
            "reversed bounds of the latent fit are accepted instead of being refused"
        ),
    ),
    Mutant(
        name="adr0500_inverse_grid_not_checked",
        path="uncertis/measurement/signal/instruments.py",
        old=(
            "        if isinstance(grid, bool) or not isinstance(grid, "
            "numbers.Integral) or grid < 1:\n"
        ),
        new=(
            "        if isinstance(grid, bool) or not isinstance(grid, "
            "numbers.Integral) or False:\n"
        ),
        tests=(
            "test_assurance_guard_instruments.PolynomialInverseGuardTests.test_invalid_grid_is_refused",
        ),
        origin="defect 33 of ADR-0500",
        meaning=(
            "a grid with fewer than one point is accepted by the polynomial inverse"
        ),
    ),
    Mutant(
        name="adr0500_inverse_empty_range_accepted",
        path="uncertis/measurement/signal/instruments.py",
        old="        if not a < b:\n",
        new="        if False:\n",
        tests=(
            "test_assurance_guard_instruments.PolynomialInverseGuardTests.test_degenerate_range_is_refused",
        ),
        origin="defect 33 of ADR-0500",
        meaning=(
            "an empty or reversed search range is accepted by the polynomial inverse"
        ),
    ),
    Mutant(
        name="adr0500_inverse_constant_response_accepted",
        path="uncertis/measurement/signal/instruments.py",
        old="        if all(c == 0.0 for c in self.coefficients[1:]):\n",
        new="        if False:\n",
        tests=(
            "test_assurance_guard_instruments.PolynomialInverseGuardTests.test_constant_response_is_refused",
        ),
        origin="defect 33 of ADR-0500",
        meaning=(
            "the inverse of a constant response is attempted instead of being refused"
        ),
    ),
    Mutant(
        name="adr0500_affine_covariance_asymmetry_accepted",
        path="uncertis/measurement/signal/instruments.py",
        old=(
            "        abs(cov[i][j] - cov[j][i]) > 1e-12 * largest for "
            "i in range(n) for j in range(i)\n"
        ),
        new="        False for i in range(n) for j in range(i)\n",
        tests=(
            "test_assurance_guard_instruments.InstrumentInputGuardTests.test_affine_covariance_refuses_bad_arguments",
        ),
        origin="defect 34 of ADR-0500",
        meaning=(
            "an asymmetric covariance matrix is accepted by the affine "
            "observation covariance"
        ),
    ),
    Mutant(
        name="adr0500_exposure_sizes_not_checked",
        path="uncertis/measurement/signal/instruments.py",
        old="            _require_integer(getattr(self, name), name)\n",
        new="            pass\n",
        tests=(
            "test_assurance_guard_instruments.InstrumentInputGuardTests.test_exposure_operator_sizes_must_be_integers",
        ),
        origin="defect 34 of ADR-0500",
        meaning="non-integer sizes of an exposure operator are accepted",
    ),
    Mutant(
        name="adr0500_backlash_width_not_checked",
        path="uncertis/measurement/signal/instruments.py",
        old='        width = require_finite_real(self.width, name="width")\n',
        new="        width = self.width\n",
        tests=(
            "test_assurance_guard_instruments.InstrumentInputGuardTests.test_backlash_refuses_non_finite_values",
        ),
        origin="defect 34 of ADR-0500",
        meaning="a non-finite backlash width is accepted",
    ),
    Mutant(
        name="adr0500_simulate_negative_noise_accepted",
        path="uncertis/measurement/signal/instruments.py",
        old="        if sd < 0.0:\n",
        new="        if False:\n",
        tests=(
            "test_assurance_guard_instruments.InstrumentInputGuardTests.test_simulate_refuses_bad_arguments",
        ),
        origin="defect 34 of ADR-0500",
        meaning="a negative noise standard deviation is accepted by the simulation",
    ),
    Mutant(
        name="adr0500_step_named_length_scales",
        path="uncertis/inverse/sampling/local_approximation.py",
        old='    return _scales(step, n, "step")\n',
        new="    return _scales(step, n)\n",
        tests=("test_assurance_guard_local_approximation.StepArgumentNameTests",),
        origin="defect 35 of ADR-0500",
        meaning="an invalid step argument is blamed on the length scales",
    ),
    Mutant(
        name="adr0500_squared_unscaled_distance",
        path="uncertis/inverse/sampling/local_approximation.py",
        old=(
            "        math.hypot(*((a - b) / s for a, b, s in zip(p, x, "
            "scale, strict=True)))\n"
        ),
        new=(
            "        math.sqrt(math.fsum(((a - b) / s) ** 2 for a, b, "
            "s in zip(p, x, scale, strict=True)))\n"
        ),
        tests=("test_assurance_guard_local_approximation.LocalFitScaleTests",),
        origin="defect 35 of ADR-0500",
        meaning=(
            "distances overflow or underflow at extreme scales and the "
            "local fit is wrong or refused"
        ),
    ),
    Mutant(
        name="adr0500_nonfinite_distance_not_refused",
        path="uncertis/inverse/sampling/local_approximation.py",
        old="    if not all(math.isfinite(v) for v in dist):\n",
        new="    if False:\n",
        tests=(
            "test_assurance_guard_local_approximation.LocalFitScaleTests.test_unrepresentable_distance_is_refused",
        ),
        origin="defect 35 of ADR-0500",
        meaning=(
            "a distance that cannot be represented is used instead of being refused"
        ),
    ),
    Mutant(
        name="adr0500_misfit_overflow_not_refused",
        path="uncertis/inverse/sampling/local_approximation.py",
        old="        if not math.isfinite(total):\n",
        new="        if False:\n",
        tests=(
            "test_assurance_guard_local_approximation.NoiseScaleTests.test_tiny_noise_std_is_refused_by_name",
        ),
        origin="defect 35 of ADR-0500",
        meaning=(
            "a misfit that overflows because of a tiny noise standard "
            "deviation is accepted"
        ),
    ),
    Mutant(
        name="adr0500_inverse_step_against_one",
        path="uncertis/measurement/calibration/calibration_gain_quadratic.py",
        old=(
            "        out = [max(abs(v), length) for v, length in "
            "zip(point, lengths, strict=True)]\n"
        ),
        new=(
            "        out = [max(abs(v), 1.0) for v, length in "
            "zip(point, lengths, strict=True)]\n"
        ),
        tests=(
            "test_assurance_guard_calibration_quadratic.QuadraticInverseUnitOfReferenceTests.test_reading_with_a_root_is_found_at_every_scale",
        ),
        origin="defect 36 of ADR-0500",
        meaning=(
            "the step of the inverse prediction is measured against 1, "
            "so with references of 1e-12 the first iterate is returned "
            "as converged"
        ),
    ),
    Mutant(
        name="adr0500_inverse_step_against_the_estimate_alone",
        path="uncertis/measurement/calibration/calibration_gain_quadratic.py",
        old=(
            "        out = [max(abs(v), length) for v, length in "
            "zip(point, lengths, strict=True)]\n"
        ),
        new=(
            "        out = [abs(v) for v, length in zip(point, lengths, strict=True)]\n"
        ),
        tests=(
            "test_assurance_guard_calibration_quadratic.QuadraticInverseUnitOfReferenceTests.test_least_squares_estimate_far_below_the_calibrated_range",
        ),
        origin="defect 36 of ADR-0500",
        meaning=(
            "the step is measured against the estimate alone, so an "
            "estimate far below the calibrated range never meets the "
            "tolerance"
        ),
    ),
    Mutant(
        name="adr0500_eiv_step_against_one",
        path="uncertis/measurement/calibration/calibration_gain_quadratic.py",
        old=(
            "    lengths = [max(abs(v), e) for v, e in zip(theta, "
            "errors, strict=True)]\n"
        ),
        new=(
            "    lengths = [max(abs(v), 1.0) for v, e in zip(theta, "
            "errors, strict=True)]\n"
        ),
        tests=(
            "test_assurance_guard_calibration_quadratic.JointEivUnitTests.test_unit_of_the_readings",
        ),
        origin="defect 37 of ADR-0500",
        meaning=(
            "the step of the errors-in-variables fit is measured "
            "against 1, so with small coefficients the iteration stops "
            "one step from its start"
        ),
    ),
    Mutant(
        name="adr0500_eiv_step_against_the_coefficient_alone",
        path="uncertis/measurement/calibration/calibration_gain_quadratic.py",
        old=(
            "    lengths = [max(abs(v), e) for v, e in zip(theta, "
            "errors, strict=True)]\n"
        ),
        new="    lengths = [abs(v) for v, e in zip(theta, errors, strict=True)]\n",
        tests=(
            "test_assurance_guard_calibration_quadratic.JointEivUnitTests.test_offset_far_below_its_standard_error",
        ),
        origin="defect 37 of ADR-0500",
        meaning=(
            "the step is measured against the coefficient alone, so an "
            "offset far below its standard error never meets the "
            "tolerance"
        ),
    ),
    Mutant(
        name="adr0500_numerical_singularity_not_detected",
        path="uncertis/measurement/design/optimal/classical.py",
        old=(
            "    if not math.isfinite(condition) or condition * p * "
            "_EPSILON >= 1.0:\n"
            "        return None\n"
        ),
        new="    if not math.isfinite(condition):\n        return None\n",
        tests=(
            "test_assurance_cov_measurement_design_optimal.ExchangeGuards.test_singular_start_is_refused",
        ),
        origin="defect 16 of ADR-0500",
        meaning=(
            "a design whose condition number is finite but beyond "
            "rounding is factorised instead of being called singular"
        ),
    ),
    Mutant(
        name="adr0500_posterior_density_at_the_sum_of_mode_and_offset",
        path="uncertis/measurement/calibration/calibration_models.py",
        old="        return math.exp(log_density_about(mode, width * t) - top)\n",
        new="        return math.exp(log_density(mode + width * t) - top)\n",
        tests=(
            "test_assurance_guard_calibration_models.PosteriorNormalLimit.test_prior_far_narrower_than_the_slope",
        ),
        origin="defect 8 of ADR-0500",
        meaning=(
            "the density is evaluated at the mode plus the offset, so "
            "an offset far below the spacing of the mode is rounded "
            "away and the spread of a very narrow posterior is wrong"
        ),
    ),
    Mutant(
        name="adr0500_posterior_prior_term_merges_the_offset",
        path="uncertis/measurement/calibration/calibration_models.py",
        old="        total = -0.5 * (((origin - m0) + delta) / s0) ** 2\n",
        new="        total = -0.5 * ((origin + delta - m0) / s0) ** 2\n",
        tests=(
            "test_assurance_guard_calibration_models.PosteriorNormalLimit.test_prior_far_narrower_than_the_slope",
        ),
        origin="defect 8 of ADR-0500",
        meaning=(
            "the prior term adds the offset to the mode before the "
            "prior mean is subtracted, so a prior far narrower than "
            "the slope loses the offset to rounding"
        ),
    ),
    Mutant(
        name="adr0500_tied_largest_mass_titled_as_a_peak",
        path="uncertis/visualization/foundation_plots.py",
        old='    if len(tied) == 1:\n        return f"peaks at k = {first}"\n',
        new='    if tied:\n        return f"peaks at k = {first}"\n',
        tests=("test_assurance_guard_foundation_plots.IntegerPmfTiedMaximumTests",),
        origin="defect 6 of ADR-0500",
        meaning=(
            "a mass function whose largest mass is attained at several "
            "counts is titled with a peak at the first of them"
        ),
    ),
    Mutant(
        name="adr0500_largest_mass_tie_needs_exact_equality",
        path="uncertis/visualization/foundation_plots.py",
        old="    floor = largest * (1.0 - 1e-9)\n",
        new="    floor = largest\n",
        tests=(
            "test_assurance_guard_foundation_plots.IntegerPmfTiedMaximumTests.test_integer_rates_tie_at_the_rate_and_one_below",
            "test_assurance_guard_foundation_plots.IntegerPmfTiedMaximumTests.test_two_equal_largest_masses_are_both_named",
        ),
        origin="defect 6 of ADR-0500",
        meaning=(
            "masses that are equal up to rounding are not taken as "
            "equal, so one of two equal masses is called the peak"
        ),
    ),
    Mutant(
        name="adr0500_largest_mass_tolerance_too_wide",
        path="uncertis/visualization/foundation_plots.py",
        old="    floor = largest * (1.0 - 1e-9)\n",
        new="    floor = largest * (1.0 - 1e-3)\n",
        tests=(
            "test_assurance_guard_foundation_plots.IntegerPmfTiedMaximumTests.test_a_near_tie_outside_rounding_is_still_a_peak",
        ),
        origin="defect 6 of ADR-0500",
        meaning=(
            "a mass that is smaller by a part in a million is taken as "
            "equal to the largest, so a real peak is not named"
        ),
    ),
    Mutant(
        name="adr0500_flat_window_not_said_to_be_flat",
        path="uncertis/visualization/foundation_plots.py",
        old="    if len(tied) == len(support):\n",
        new="    if len(tied) > len(support):\n",
        tests=(
            "test_assurance_guard_foundation_plots.IntegerPmfTiedMaximumTests.test_flat_law_has_no_peak",
        ),
        origin="defect 6 of ADR-0500",
        meaning=(
            "a mass function that is equal at every count of the "
            "window is described as largest on a run instead of as the "
            "same everywhere"
        ),
    ),
    Mutant(
        name="adr0500_scattered_ties_described_as_a_run",
        path="uncertis/visualization/foundation_plots.py",
        old="    if last - first + 1 == len(tied):\n",
        new="    if last - first + 1 >= len(tied):\n",
        tests=(
            "test_assurance_guard_foundation_plots.IntegerPmfTiedMaximumTests.test_equal_masses_that_are_not_neighbours_are_counted",
        ),
        origin="defect 6 of ADR-0500",
        meaning=(
            "equal largest masses with a smaller one between them are "
            "described as a run of equal masses"
        ),
    ),
    Mutant(
        name="adr0500_negative_window_labelled_as_counts",
        path="uncertis/visualization/foundation_plots.py",
        old='        "Value k" if checked_lower < 0 else "Count k",\n',
        new='        "Count k",\n',
        tests=(
            "test_assurance_guard_foundation_plots.IntegerPmfTiedMaximumTests.test_axis_is_not_called_a_count_below_zero",
        ),
        origin="defect 6 of ADR-0500",
        meaning="a window with negative integers has its axis labelled as a count",
    ),
    Mutant(
        name="adr0501_mcmc_chains_not_rescaled_before_squaring",
        path="uncertis/stats/inference/mcmc/core.py",
        old="shift = _binary_exponent(max(abs(v) for chain in chains for v in chain))",
        new="shift = 0",
        tests=(
            "test_assurance_guard_mcmc_diagnostics.StandardErrorCarriesTheUnit.test_error_is_returned_when_only_the_deviation_overflows",
        ),
        origin="ADR-0501",
        meaning=(
            "chains whose deviations are huge are squared without a "
            "binary rescaling, so the diagnostic overflows instead "
            "of returning the exact result or a clear error"
        ),
    ),
    Mutant(
        name="adr0501_mcmc_pooled_mean_rescaled_by_a_product",
        path="uncertis/stats/inference/mcmc/core.py",
        old="    return math.ldexp(total / len(values), shift)",
        new="    return total / len(values) * 2.0**shift",
        tests=(
            "test_assurance_guard_mcmc_diagnostics.SummariesCarryTheUnit.test_result_mean_survives_values_near_the_double_limit",
        ),
        origin="ADR-0501",
        meaning=(
            "the pooled mean of values near the largest double is scaled "
            "back by a multiplication that overflows although the mean "
            "itself is representable"
        ),
    ),
    Mutant(
        name="adr0501_mcmc_pooled_mean_not_prescaled",
        path="uncertis/stats/inference/mcmc/core.py",
        old="    shift = _binary_exponent(max(abs(v) for v in values))\n    total",
        new="    shift = 0\n    total",
        tests=(
            "test_assurance_guard_mcmc_diagnostics.SummariesCarryTheUnit.test_result_mean_survives_values_near_the_double_limit",
        ),
        origin="ADR-0501",
        meaning=(
            "the pooled mean of values near the largest double is summed "
            "without first shrinking them, so the sum overflows"
        ),
    ),
    Mutant(
        name="adr0501_mcmc_scale_back_overflow_not_named",
        path="uncertis/stats/inference/mcmc/core.py",
        old=(
            "    except OverflowError as error:\n        raise ValueError(\n"
            '            "the result overflows'
        ),
        new=(
            "    except ZeroDivisionError as error:\n        raise "
            'ValueError(\n            "the result overflows'
        ),
        tests=(
            "test_assurance_guard_mcmc_diagnostics.StandardErrorCarriesTheUnit.test_scale_back_names_the_overflow",
        ),
        origin="ADR-0501",
        meaning=(
            "a result that is too large to scale back escapes as a "
            "bare overflow error instead of a message saying which "
            "result is not representable"
        ),
    ),
    Mutant(
        name="adr0501_mcmc_error_underflowing_to_zero_accepted",
        path="uncertis/stats/inference/mcmc/core.py",
        old="    if result == 0.0 and value != 0.0 and not allow_underflow:",
        new="    if False:",
        tests=(
            "test_assurance_guard_mcmc_diagnostics.StandardErrorCarriesTheUnit.test_error_below_the_smallest_double_is_refused",
        ),
        origin="ADR-0501",
        meaning=(
            "a standard error that is smaller than the smallest double "
            "is returned as exactly zero instead of being refused"
        ),
    ),
    Mutant(
        name="adr0501_mcmc_covariance_variance_may_underflow",
        path="uncertis/stats/inference/mcmc/core.py",
        old="allow_underflow=i != j",
        new="allow_underflow=True",
        tests=(
            "test_assurance_guard_mcmc_diagnostics.SummariesCarryTheUnit.test_result_covariance_refuses_what_it_cannot_represent",
        ),
        origin="ADR-0501",
        meaning=(
            "a variance on the diagonal of the sample covariance that "
            "underflows to zero is returned as zero instead of being "
            "refused"
        ),
    ),
    Mutant(
        name="adr0501_mcmc_between_chain_term_dropped_from_rhat",
        path="uncertis/stats/inference/mcmc/core.py",
        old="    between = n * math.fsum(o**2 for o in offsets) / (m - 1)",
        new="    between = 0.0",
        tests=("test_assurance_guard_mcmc_diagnostics.RatioDiagnosticsAreScaleFree",),
        origin="ADR-0501",
        meaning=(
            "the potential scale reduction ignores the differences "
            "between the chain means, so chains that disagree look "
            "converged"
        ),
    ),
    Mutant(
        name="adr0501_mcmc_between_chain_term_dropped_from_ess",
        path="uncertis/stats/inference/mcmc/core.py",
        old="        pooled += math.fsum(o**2 for o in offsets) / (m - 1)",
        new="        pooled += 0.0",
        tests=(
            "test_assurance_guard_mcmc_diagnostics.RatioDiagnosticsAreScaleFree.test_reference_values_at_unit_scale",
        ),
        origin="ADR-0501",
        meaning=(
            "the effective sample size ignores the differences between "
            "the chain means, so it is too large for chains that disagree"
        ),
    ),
    Mutant(
        name="adr0501_mcmc_standard_error_scale_not_restored",
        path="uncertis/stats/inference/mcmc/core.py",
        old="    return _restore_scale(math.sqrt(variance / ess), exponent)",
        new="    return math.sqrt(variance / ess)",
        tests=(
            "test_assurance_guard_mcmc_diagnostics.StandardErrorCarriesTheUnit.test_error_is_proportional_to_the_scale",
        ),
        origin="ADR-0501",
        meaning=(
            "the Monte Carlo standard error is returned in the internal "
            "unit and does not follow the scale of the draws"
        ),
    ),
    Mutant(
        name="adr0501_mcmc_summary_deviation_rescaled_by_a_product",
        path="uncertis/stats/inference/mcmc/core.py",
        old="    deviation = _restore_scale(math.sqrt(variance), exponent)",
        new="    deviation = math.sqrt(variance) * 2.0**exponent",
        tests=(
            "test_assurance_guard_mcmc_diagnostics.SummariesCarryTheUnit.test_summary_refuses_a_deviation_that_overflows",
        ),
        origin="ADR-0501",
        meaning=(
            "a posterior summary whose deviation does not fit in a "
            "double returns infinity instead of a refusal"
        ),
    ),
    Mutant(
        name="adr0501_laplace_stationarity_test_always_true",
        path="uncertis/stats/inference/mcmc/core.py",
        old="    return gradient_norm * math.sqrt(trace) <= math.sqrt(_MODE_DECREMENT)",
        new="    return True",
        tests=(
            "test_assurance_guard_mcmc_diagnostics.LaplaceModeIsFoundAtAnyScale.test_gaussian_mode_is_found_for_every_derivative_method",
        ),
        origin="ADR-0501",
        meaning=(
            "the Laplace approximation accepts any point as a mode, "
            "whatever the size of the gradient there"
        ),
    ),
    Mutant(
        name="adr0501_laplace_never_marks_the_mode_as_found",
        path="uncertis/stats/inference/mcmc/core.py",
        old="                converged = True\n                break",
        new="                converged = False\n                break",
        tests=(
            "test_assurance_guard_mcmc_diagnostics.LaplaceModeIsFoundAtAnyScale.test_gaussian_mode_is_found_for_every_derivative_method",
        ),
        origin="ADR-0501",
        meaning=(
            "the Laplace approximation never recognises that the Newton "
            "iteration has converged and so always fails or keeps iterating"
        ),
    ),
    Mutant(
        name="adr0501_damped_step_accepts_a_worse_objective",
        path="uncertis/stats/inference/mcmc/core.py",
        old="        if math.isfinite(trial_value) and trial_value <= value:",
        new="        if math.isfinite(trial_value):",
        tests=(
            "test_assurance_guard_mcmc_diagnostics.DampedNewtonStep.test_overshooting_step_is_halved_until_the_objective_drops",
        ),
        origin="ADR-0501",
        meaning=(
            "the damped Newton step is accepted when it overshoots "
            "and raises the objective, so the search can leave the "
            "mode"
        ),
    ),
    Mutant(
        name="adr0501_laplace_gradient_check_skipped",
        path="uncertis/stats/inference/mcmc/core.py",
        old="    if converged and not _stationary_by_gradient_norm(",
        new="    if False and not _stationary_by_gradient_norm(",
        tests=(
            "test_assurance_guard_mcmc_diagnostics.LaplaceModeIsFoundAtAnyScale.test_gaussian_mode_is_found_for_every_derivative_method",
        ),
        origin="ADR-0501",
        meaning=(
            "the Laplace approximation does not check the gradient "
            "at the point where the iteration stopped, so a point that "
            "is not a mode is accepted"
        ),
    ),
    Mutant(
        name="adr0501_mcmc_covariance_divided_by_count",
        path="uncertis/stats/inference/mcmc/core.py",
        old=(
            "            raw = math.fsum(map(operator.mul, columns[i], "
            "columns[j])) / (count - 1)"
        ),
        new=(
            "            raw = math.fsum(map(operator.mul, columns[i], "
            "columns[j])) / count"
        ),
        tests=(
            "test_assurance_guard_mcmc_diagnostics.SummariesCarryTheUnit.test_result_mean_and_covariance_follow_the_scale",
        ),
        origin="ADR-0501",
        meaning=(
            "the sample covariance of the draws is divided by the number "
            "of draws instead of by one less, so it is too small"
        ),
    ),
    Mutant(
        name="adr0501_mcmc_covariance_returned_as_zeros",
        path="uncertis/stats/inference/mcmc/core.py",
        old="    return tuple(tuple(row) for row in entries)",
        new="    return tuple(tuple(0.0 for _ in row) for row in entries)",
        tests=(
            "test_assurance_guard_mcmc_diagnostics.SummariesCarryTheUnit.test_result_mean_and_covariance_follow_the_scale",
        ),
        origin="ADR-0501",
        meaning="the sample covariance of the draws is returned as a matrix of zeros",
    ),
    Mutant(
        name="adr0501_mcmc_chain_variance_divided_by_length",
        path="uncertis/stats/inference/mcmc/core.py",
        old=(
            "    variances = [math.fsum(v**2 for v in chain) / (n - "
            "1) for chain in deviations]"
        ),
        new=(
            "    variances = [math.fsum(v**2 for v in chain) / n for "
            "chain in deviations]"
        ),
        tests=(
            "test_assurance_guard_mcmc_diagnostics.RatioDiagnosticsAreScaleFree.test_reference_values_at_unit_scale",
        ),
        origin="ADR-0501",
        meaning=(
            "the within-chain variance is divided by the chain length "
            "instead of by one less, so the potential scale reduction "
            "is wrong"
        ),
    ),
    Mutant(
        name="adr0501_laplace_failed_newton_step_not_noticed",
        path="uncertis/stats/inference/mcmc/core.py",
        old=(
            "            if trial is None:\n                break\n"
            "            mode, objective = trial, trial_value\n"
        ),
        new="            mode, objective = trial, trial_value\n",
        tests=("test_assurance_guard_mcmc_diagnostics.NewtonPointOutsideTheSupport",),
        origin="ADR-0501",
        meaning=(
            "when no Newton step can be taken inside the support the "
            "Laplace approximation keeps going with the old point instead "
            "of stopping"
        ),
    ),
    Mutant(
        name="adr0501_quantile_interpolation_not_overflow_safe",
        path="uncertis/stats/descriptive/_hyndman_fan.py",
        old="    return _interpolate(lower, upper, fraction)",
        new="    return lower + fraction * (upper - lower)",
        tests=("test_assurance_guard_quantile_types",),
        origin="ADR-0501",
        meaning=(
            "a quantile between two values near the largest double "
            "is computed with a difference that overflows and is returned "
            "as infinity"
        ),
    ),
    Mutant(
        name="adr0501_quantile_midpoint_sum_overflows",
        path="uncertis/stats/descriptive/_hyndman_fan.py",
        old=(
            "    if math.isfinite(total):\n        return 0.5 * total\n"
            "    return 0.5 * lower + 0.5 * upper"
        ),
        new="    return 0.5 * total",
        tests=("test_assurance_guard_quantile_types.AveragingTypeOverflowTest",),
        origin="ADR-0501",
        meaning=(
            "the quantile that averages two neighbouring values overflows "
            "to infinity when their sum is out of range"
        ),
    ),
    Mutant(
        name="adr0501_quantile_span_overflow_unchecked",
        path="uncertis/stats/descriptive/_hyndman_fan.py",
        old="    if math.isfinite(span):\n        return lower + fraction * span",
        new="    if True:\n        return lower + fraction * span",
        tests=("test_assurance_guard_quantile_types.InterpolatingTypesOverflowTest",),
        origin="ADR-0501",
        meaning=(
            "an interpolated quantile whose two neighbours are further "
            "apart than the double range is built from an infinite "
            "span"
        ),
    ),
    Mutant(
        name="adr0501_reliability_variance_loses_digits",
        path="uncertis/stats/descriptive/streaming.py",
        old="            denominator = 2.0 * self._pairs / self._weight",
        new="            denominator = self._weight - self._weight_sq / self._weight",
        tests=("test_assurance_guard_reliability_variance.ReliabilityVarianceTest",),
        origin="ADR-0501",
        meaning=(
            "the variance with reliability weights is computed from "
            "a difference that cancels when the weights are nearly "
            "equal, so it loses its digits"
        ),
    ),
    Mutant(
        name="adr0501_reliability_pair_sum_not_accumulated",
        path="uncertis/stats/descriptive/streaming.py",
        old="        self._pairs += w * old_weight\n",
        new="        self._pairs += 0.0\n",
        tests=("test_assurance_guard_reliability_variance.ReliabilityVarianceTest",),
        origin="ADR-0501",
        meaning=(
            "the running sum of the products of weights is not updated "
            "when a value arrives, so the reliability variance is wrong"
        ),
    ),
    Mutant(
        name="adr0501_reliability_pair_sum_lost_in_merge",
        path="uncertis/stats/descriptive/streaming.py",
        old="            + w_a * w_b\n        )\n        result._mean = shifted_mean",
        new="        )\n        result._mean = shifted_mean",
        tests=(
            "test_assurance_guard_reliability_variance.ReliabilityVarianceTest.test_merge_agrees_with_one_accumulator",
        ),
        origin="ADR-0501",
        meaning=(
            "merging two accumulators drops the cross products of their "
            "weights, so the merged variance differs from the one of "
            "a single accumulator"
        ),
    ),
    Mutant(
        name="adr0501_reliability_pair_sum_not_rescaled",
        path="uncertis/stats/descriptive/streaming.py",
        old="        self._pairs = _rescale(self._pairs, 2 * shift)\n",
        new="",
        tests=(
            "test_assurance_guard_reliability_variance.ReliabilityVarianceTest.test_weights_across_the_rescaling_limit",
        ),
        origin="ADR-0501",
        meaning=(
            "when the weights are rescaled the sum of weight products "
            "keeps its old scale, so the variance is wrong after the "
            "rescaling"
        ),
    ),
    Mutant(
        name="adr0501_restored_state_pair_sum_is_zero",
        path="uncertis/stats/descriptive/streaming.py",
        old=(
            "            self._pairs = _pair_weight_from_sums(self._weight, "
            "self._weight_sq)"
        ),
        new="            self._pairs = 0.0",
        tests=(
            "test_assurance_guard_reliability_variance.ReliabilityVarianceTest.test_pickle_state_without_the_pair_sum_is_restored",
        ),
        origin="ADR-0501",
        meaning=(
            "an accumulator restored from a saved state that has no "
            "sum of weight products takes that sum as zero"
        ),
    ),
    Mutant(
        name="adr0501_saved_state_without_pair_sum",
        path="uncertis/stats/descriptive/streaming.py",
        old='            state["scaled_pair_weight"] = encode_float(self._pairs)\n',
        new="            pass\n",
        tests=("test_assurance_guard_reliability_variance",),
        origin="ADR-0501",
        meaning=(
            "an accumulator whose weights are very unequal does not "
            "save its sum of weight products, so a restored copy gives "
            "another variance"
        ),
    ),
    Mutant(
        name="adr0501_normal_std_squared_then_rooted",
        path="uncertis/stats/distributions/location_scale/normal.py",
        old="        return self.sigma\n",
        new="        return math.sqrt(self.sigma * self.sigma)\n",
        tests=(
            "test_assurance_guard_distribution_moments.StandardDeviationFromParametersTests.test_std_matches_the_closed_form_at_every_scale",
        ),
        origin="ADR-0501",
        meaning=(
            "the standard deviation of a normal law is recomputed through "
            "a square and a root, so it overflows or underflows for "
            "an extreme scale"
        ),
    ),
    Mutant(
        name="adr0501_moment_beyond_range_returned_as_infinity",
        path="uncertis/stats/distributions/_base.py",
        old=(
            '    if not math.isfinite(value):\n        raise OverflowError(f"{family} '
            '{quantity} exceeds float range")\n    return value'
        ),
        new="    return value",
        tests=(
            "test_assurance_guard_distribution_moments.VarianceRangeRuleTests.test_variance_is_the_closed_form_or_names_the_overflow",
        ),
        origin="ADR-0501",
        meaning=(
            "a variance that exceeds the double range is returned as "
            "infinity instead of raising an overflow error that names "
            "it"
        ),
    ),
    Mutant(
        name="adr0501_standardised_moment_powers_taken_apart",
        path="uncertis/stats/distributions/_base.py",
        old="lambda x: ((x - mean) / std) ** order, 1.0)",
        new="lambda x: (x - mean) ** order / std**order, 1.0)",
        tests=(
            "test_assurance_guard_distribution_moments.ShapeMomentsAtFarScalesTests.test_shape_moments_match_the_unit_scale_closed_forms",
        ),
        origin="ADR-0501",
        meaning=(
            "skewness and kurtosis of a law with an extreme scale are "
            "computed from separate powers that overflow or underflow"
        ),
    ),
    Mutant(
        name="adr0501_triangular_quantile_product_inside_root",
        path="uncertis/stats/distributions/bounded/triangular.py",
        old="a + width * math.sqrt(lower * split), b)",
        new="a + math.sqrt(lower * width * (c - a)), b)",
        tests=(
            "test_assurance_guard_triangular_scale.TriangularScaleRelationTests.test_power_of_two_scales_relate_exactly",
        ),
        origin="ADR-0501",
        meaning=(
            "the quantile of a triangular law multiplies width and "
            "split inside the root, so it no longer scales exactly "
            "with the width"
        ),
    ),
    Mutant(
        name="adr0501_triangular_cdf_squared_numerator",
        path="uncertis/stats/distributions/bounded/triangular.py",
        old="return ((point - a) / self._width) * ((point - a) / (c - a))",
        new="return (point - a) ** 2 / (self._width * (c - a))",
        tests=(
            "test_assurance_guard_triangular_scale.TriangularAgainstExactFormulasTests.test_cdf_sf_pdf_match_exact_rationals",
        ),
        origin="ADR-0501",
        meaning=(
            "the distribution function of a triangular law squares "
            "the distance first, which overflows or underflows for "
            "extreme scales"
        ),
    ),
    Mutant(
        name="adr0501_triangular_pdf_product_in_denominator",
        path="uncertis/stats/distributions/bounded/triangular.py",
        old="return 2.0 * ((point - a) / (c - a)) / self._width",
        new="return 2.0 * (point - a) / (self._width * (c - a))",
        tests=(
            "test_assurance_guard_triangular_scale.TriangularAgainstExactFormulasTests.test_cdf_sf_pdf_match_exact_rationals",
        ),
        origin="ADR-0501",
        meaning=(
            "the density of a triangular law multiplies two widths "
            "in the denominator, which overflows or underflows for "
            "extreme scales"
        ),
    ),
    Mutant(
        name="adr0501_triangular_std_from_the_variance",
        path="uncertis/stats/distributions/bounded/triangular.py",
        old="return self._width * math.sqrt(self._variance_unit())",
        new="return math.sqrt(self.variance)",
        tests=(
            "test_assurance_guard_distribution_moments_bounded.TriangularMomentsTests",
        ),
        origin="ADR-0501",
        meaning=(
            "the standard deviation of a triangular law is the root "
            "of its variance, so it fails when the variance is out "
            "of range but the deviation is not"
        ),
    ),
    Mutant(
        name="adr0501_exponential_variance_from_squared_rate",
        path="uncertis/stats/distributions/positive/exponential.py",
        old=(
            "        mean = 1.0 / self.rate\n        return finite_or_overflow(mean "
            '* mean, "Exponential", "variance")'
        ),
        new="        return 1.0 / (self.rate * self.rate)",
        tests=(
            "test_assurance_guard_distribution_moments.VarianceRangeRuleTests.test_exponential_with_tiny_rate_does_not_divide_by_zero",
        ),
        origin="ADR-0501",
        meaning=(
            "the variance of an exponential law with a tiny rate divides "
            "by the square of the rate, which underflows to zero and "
            "raises a division error"
        ),
    ),
    Mutant(
        name="adr0501_gamma_std_from_the_variance_ratio",
        path="uncertis/stats/distributions/positive/gamma.py",
        old='math.sqrt(self.shape) / self.rate, "Gamma", "standard deviation"',
        new=(
            'math.sqrt(self.shape / self.rate / self.rate), "Gamma", '
            '"standard deviation"'
        ),
        tests=(
            "test_assurance_guard_distribution_moments.StandardDeviationFromParametersTests.test_std_matches_the_closed_form_at_every_scale",
        ),
        origin="ADR-0501",
        meaning=(
            "the standard deviation of a gamma law divides by the square "
            "of the rate, which overflows or underflows for an extreme "
            "rate"
        ),
    ),
    Mutant(
        name="adr0501_weibull_std_from_the_variance",
        path="uncertis/stats/distributions/positive/weibull.py",
        old="self.scale * math.sqrt(self._variance_factor()),",
        new="math.sqrt(self.variance),",
        tests=(
            "test_assurance_guard_distribution_moments.StandardDeviationFromParametersTests.test_std_matches_the_closed_form_at_every_scale",
        ),
        origin="ADR-0501",
        meaning=(
            "the standard deviation of a Weibull law is the root of "
            "its variance, which overflows for a large scale although "
            "the deviation fits"
        ),
    ),
    Mutant(
        name="adr0501_lognormal_range_through_expm1",
        path="uncertis/stats/distributions/positive/lognormal.py",
        old="log_expm1 = squared_scale + math.log1p(-math.exp(-squared_scale))",
        new="log_expm1 = math.log(math.expm1(squared_scale))",
        tests=(
            "test_assurance_guard_distribution_moments.VarianceRangeRuleTests.test_log_normal_ranges_are_judged_on_the_quantity_itself",
        ),
        origin="ADR-0501",
        meaning=(
            "the variance range of a log-normal law is judged through "
            "an exponential that overflows for a large spread, which "
            "gives a wrong refusal"
        ),
    ),
    Mutant(
        name="adr0501_uniform_mean_from_the_overflowing_sum",
        path="uncertis/stats/distributions/bounded/uniform.py",
        old=(
            "        if not math.isfinite(total):\n            return "
            "0.5 * self.lower + 0.5 * self.upper\n"
        ),
        new="",
        tests=(
            "test_assurance_guard_distribution_moments_bounded.UniformMomentsTests.test_mean_of_endpoints_that_sum_beyond_the_range",
        ),
        origin="ADR-0501",
        meaning=(
            "the mean of a uniform law with endpoints whose sum is "
            "out of range is returned as infinity"
        ),
    ),
    Mutant(
        name="adr0501_uniform_std_from_the_overflowing_width",
        path="uncertis/stats/distributions/bounded/uniform.py",
        old=(
            "        if not math.isfinite(width):\n            return "
            "self.upper / root - self.lower / root\n"
        ),
        new="",
        tests=(
            "test_assurance_guard_distribution_moments_bounded.UniformMomentsTests.test_std_when_the_width_itself_overflows",
        ),
        origin="ADR-0501",
        meaning=(
            "the standard deviation of a uniform law whose width is "
            "out of range is returned as infinity"
        ),
    ),
    Mutant(
        name="adr0501_affine_std_from_the_variance",
        path="uncertis/stats/distributions/derived/affine.py",
        old='abs(self.scale) * base, "Affine", "standard deviation"',
        new='math.sqrt(self.variance), "Affine", "standard deviation"',
        tests=(
            "test_assurance_guard_distribution_moments.DerivedAndDefaultTests.test_affine_std_is_scale_times_base_std",
        ),
        origin="ADR-0501",
        meaning=(
            "the standard deviation of an affine transform is taken "
            "from its variance instead of from the scale times the "
            "base deviation"
        ),
    ),
    Mutant(
        name="adr0501_truncated_normal_std_from_the_variance",
        path="uncertis/stats/distributions/bounded/truncated_normal.py",
        old="self.sigma * math.sqrt(self._variance_bracket()),",
        new="math.sqrt(self.variance),",
        tests=(
            "test_assurance_guard_distribution_moments_bounded.TruncatedNormalMomentsTests",
        ),
        origin="ADR-0501",
        meaning=(
            "the standard deviation of a truncated normal law is the "
            "root of its variance, so it fails for an extreme sigma"
        ),
    ),
    Mutant(
        name="adr0501_geometric_std_from_the_variance_ratio",
        path="uncertis/stats/distributions/discrete/geometric.py",
        old='math.sqrt(1.0 - self.p) / self.p, "Geometric", "standard deviation"',
        new=(
            'math.sqrt((1.0 - self.p) / self.p / self.p), "Geometric", '
            '"standard deviation"'
        ),
        tests=(
            "test_assurance_guard_distribution_moments_discrete.GeometricFamilyTests",
        ),
        origin="ADR-0501",
        meaning=(
            "the standard deviation of a geometric law divides by the "
            "square of the success probability, which overflows for "
            "a tiny probability"
        ),
    ),
    Mutant(
        name="adr0501_discrete_uniform_huge_count_in_floats",
        path="uncertis/stats/distributions/discrete/discrete_uniform.py",
        old="        if squared.bit_length() < 1000:\n",
        new="        if True:\n",
        tests=(
            "test_assurance_guard_distribution_moments_discrete.DiscreteUniformTests.test_std_and_variance_for_huge_counts",
        ),
        origin="ADR-0501",
        meaning=(
            "the variance of a discrete uniform law with a huge number "
            "of values is computed in floats and overflows"
        ),
    ),
    Mutant(
        name="adr0501_pareto_variance_infinite_only_below_one",
        path="uncertis/stats/distributions/positive/pareto.py",
        old="        if a <= 2.0:\n            return math.inf\n        unit =",
        new="        if a <= 1.0:\n            return math.inf\n        unit =",
        tests=(
            "test_assurance_guard_distribution_moments.VarianceRangeRuleTests.test_true_infinite_variance_stays_infinite",
        ),
        origin="ADR-0501",
        meaning=(
            "a Pareto law with tail index between one and two is given "
            "a finite variance although it is infinite"
        ),
    ),
    Mutant(
        name="adr0501_fisher_variance_quotient_overflows",
        path="uncertis/stats/distributions/positive/fisher_f.py",
        old=(
            "spread = (self.nu1 + self.nu2 - 2.0) / self.nu1 / (self.nu2 "
            "- 4.0)\n        return finite_or_overflow(2.0 * ratio "
            "* ratio * spread"
        ),
        new=(
            "spread = (self.nu1 + self.nu2 - 2.0) / (self.nu1 * (self.nu2 "
            "- 4.0))\n        return finite_or_overflow(2.0 * ratio "
            "* ratio * spread"
        ),
        tests=(
            "test_assurance_guard_distribution_moments.VarianceRangeRuleTests.test_fisher_f_with_huge_degrees_of_freedom",
        ),
        origin="ADR-0501",
        meaning=(
            "the variance of an F law with huge degrees of freedom "
            "is built from a product that overflows"
        ),
    ),
    Mutant(
        name="adr0501_chi_square_std_root_of_the_product",
        path="uncertis/stats/distributions/positive/chi_square.py",
        old="return math.sqrt(2.0) * math.sqrt(self.nu)",
        new="return math.sqrt(2.0 * self.nu)",
        tests=(
            "test_assurance_guard_distribution_moments.VarianceRangeRuleTests.test_chi_square_with_huge_degrees_of_freedom",
        ),
        origin="ADR-0501",
        meaning=(
            "the standard deviation of a chi-square law with huge degrees "
            "of freedom takes the root of a product that overflows"
        ),
    ),
    Mutant(
        name="adr0501_observed_order_coarse_difference_not_checked",
        path="uncertis/uq/verification/solution.py",
        old="if math.isfinite(coarse_difference) and math.isfinite(fine_difference):",
        new="if True and math.isfinite(fine_difference):",
        tests=("test_assurance_guard_observed_order",),
        origin="ADR-0501",
        meaning=(
            "an observed convergence order is computed from a coarse "
            "difference that has overflowed to infinity"
        ),
    ),
    Mutant(
        name="adr0501_observed_order_fine_difference_not_checked",
        path="uncertis/uq/verification/solution.py",
        old="if math.isfinite(coarse_difference) and math.isfinite(fine_difference):",
        new="if math.isfinite(coarse_difference) and True:",
        tests=("test_assurance_guard_observed_order",),
        origin="ADR-0501",
        meaning=(
            "an observed convergence order is computed from a fine "
            "difference that has overflowed to infinity"
        ),
    ),
    Mutant(
        name="adr0501_observed_order_quotient_not_checked",
        path="uncertis/uq/verification/solution.py",
        old="    if 0.0 < quotient < math.inf:\n",
        new="    if True:\n",
        tests=("test_assurance_guard_observed_order",),
        origin="ADR-0501",
        meaning=(
            "the ratio of two grid differences is used as it stands "
            "even when it is zero or infinite, so the observed order "
            "is infinite or undefined"
        ),
    ),
    Mutant(
        name="adr0501_distillation_responses_not_prescaled",
        path="uncertis/uq/surrogates/physics_informed.py",
        old="    y_unit = tuple(math.ldexp(v, shift) for v in y)\n",
        new="    y_unit = tuple(y)\n",
        tests=("test_assurance_guard_sparse_distillation",),
        origin="ADR-0501",
        meaning=(
            "the responses used to fit a sparse polynomial are not "
            "brought to a unit scale, so a huge response overflows "
            "the fit"
        ),
    ),
    Mutant(
        name="adr0501_distillation_overflowing_cut_becomes_zero",
        path="uncertis/uq/surrogates/physics_informed.py",
        old="        cut_unit = math.inf\n    cut_unit = max(",
        new="        cut_unit = 0.0\n    cut_unit = max(",
        tests=("test_assurance_guard_sparse_distillation",),
        origin="ADR-0501",
        meaning=(
            "a coefficient threshold that overflows after scaling is "
            "replaced by zero, so no term is ever dropped"
        ),
    ),
    Mutant(
        name="adr0501_polynomial_term_overflow_not_noticed",
        path="uncertis/uq/surrogates/physics_informed.py",
        old="        value = math.inf\n    if not math.isfinite(value):\n",
        new="        value = math.inf\n    if False:\n",
        tests=("test_assurance_guard_sparse_distillation",),
        origin="ADR-0501",
        meaning=(
            "a monomial of a polynomial term that overflows is used "
            "as it stands instead of being refused"
        ),
    ),
    Mutant(
        name="adr0501_polynomial_power_overflow_becomes_zero",
        path="uncertis/uq/surrogates/physics_informed.py",
        old="    except OverflowError:\n        value = math.inf\n",
        new="    except OverflowError:\n        value = 0.0\n",
        tests=(
            "test_assurance_guard_sparse_distillation.InputScaleRefusals.test_overflowing_power_with_a_small_second_input",
        ),
        origin="ADR-0501",
        meaning=(
            "a power that overflows is replaced by zero, so a term "
            "that should be huge vanishes"
        ),
    ),
    Mutant(
        name="adr0501_distillation_fit_with_infinite_coefficient",
        path="uncertis/uq/surrogates/physics_informed.py",
        old="        if not all(math.isfinite(c) for c in solution):\n",
        new="        if False:\n",
        tests=("test_assurance_guard_sparse_distillation",),
        origin="ADR-0501",
        meaning=(
            "a fitted coefficient that is not finite is accepted instead "
            "of being refused"
        ),
    ),
    Mutant(
        name="adr0501_polynomial_value_overflow_not_refused",
        path="uncertis/uq/surrogates/physics_informed.py",
        old=(
            "        if not math.isfinite(value):\n            raise "
            'ValueError("the polynomial overflows at this point")\n'
        ),
        new=(
            '        if False:\n            raise ValueError("the '
            'polynomial overflows at this point")\n'
        ),
        tests=(
            "test_assurance_guard_sparse_distillation.InputScaleRefusals.test_evaluate_term_overflow_is_a_value_error",
        ),
        origin="ADR-0501",
        meaning=(
            "a polynomial value that overflows at a point is returned "
            "as infinity instead of raising an error"
        ),
    ),
    Mutant(
        name="adr0501_gp_outputs_not_prescaled",
        path="uncertis/uq/surrogates/gaussian_process.py",
        old="shift = -math.frexp(max(abs(v) for v in y))[1]",
        new="shift = 0",
        tests=("test_assurance_guard_gp_output_scale",),
        origin="ADR-0501",
        meaning=(
            "the outputs of a Gaussian process are not brought to a "
            "unit scale, so huge outputs overflow in the fit"
        ),
    ),
    Mutant(
        name="adr0501_gp_length_scale_start_not_checked",
        path="uncertis/uq/surrogates/gaussian_process.py",
        old="        _require_length_scale_start(ranges)",
        new="        pass",
        tests=("test_assurance_guard_gp_output_scale",),
        origin="ADR-0501",
        meaning=(
            "a starting length scale that lies outside the allowed range is accepted"
        ),
    ),
    Mutant(
        name="adr0501_gp_length_scale_range_not_checked",
        path="uncertis/uq/surrogates/gaussian_process.py",
        old="if not low <= width <= high:",
        new="if False:",
        tests=("test_assurance_guard_gp_output_scale",),
        origin="ADR-0501",
        meaning="a fitted length scale outside the allowed range is accepted",
    ),
    Mutant(
        name="adr0501_gp_variance_squares_the_output_scale",
        path="uncertis/uq/surrogates/gaussian_process.py",
        old="self.output_scale * self.output_scale * variance,",
        new="self.output_scale**2 * variance,",
        tests=("test_assurance_guard_gp_output_scale",),
        origin="ADR-0501",
        meaning=(
            "the predictive variance squares the output scale with "
            "a power that overflows for a huge scale"
        ),
    ),
    Mutant(
        name="adr0501_gp_residuals_squared_before_scaling",
        path="uncertis/uq/surrogates/gaussian_process.py",
        old="math.fsum(math.ldexp(r, shift) ** 2 for r in residuals)",
        new="math.fsum(r**2 for r in residuals)",
        tests=("test_assurance_guard_gp_output_scale",),
        origin="ADR-0501",
        meaning=(
            "the residuals of a Gaussian process fit are squared without "
            "scaling first, so they overflow for huge outputs"
        ),
    ),
    Mutant(
        name="adr0501_gp_std_taken_through_the_squared_scale",
        path="uncertis/uq/surrogates/gaussian_process.py",
        old="self.output_scale * math.sqrt(variance),",
        new="math.sqrt(self.output_scale * self.output_scale * variance),",
        tests=("test_assurance_guard_gp_output_scale",),
        origin="ADR-0501",
        meaning=(
            "the predictive standard deviation squares the output scale "
            "first, so it overflows for a huge scale although it fits"
        ),
    ),
    Mutant(
        name="adr0501_gp_scale_back_overflow_not_named",
        path="uncertis/uq/surrogates/gaussian_process.py",
        old=(
            "    except OverflowError:\n        raise ValueError(\n"
            '            f"{what} exceeds the largest'
        ),
        new=(
            "    except ZeroDivisionError:\n        raise ValueError(\n"
            '            f"{what} exceeds the largest'
        ),
        tests=("test_assurance_guard_gp_output_scale",),
        origin="ADR-0501",
        meaning=(
            "a prediction too large to scale back escapes as a bare "
            "overflow error instead of a message saying so"
        ),
    ),
    Mutant(
        name="adr0501_warped_gp_exponent_always_zero",
        path="uncertis/uq/surrogates/gp_bayes.py",
        old="self.exponent = round(math.fsum(logs) / (len(logs) * math.log(2.0)))",
        new="self.exponent = 0",
        tests=("test_assurance_guard_warped_gp_scale",),
        origin="ADR-0501",
        meaning=(
            "the warped Gaussian process never rescales its data by "
            "a power of two, so data of extreme size overflow"
        ),
    ),
    Mutant(
        name="adr0501_warped_gp_jacobian_of_scale_dropped",
        path="uncertis/uq/surrogates/gp_bayes.py",
        old="            - len(self.values) * self.exponent * math.log(2.0)\n",
        new="\n",
        tests=("test_assurance_guard_warped_gp_scale",),
        origin="ADR-0501",
        meaning=(
            "the likelihood of the warped Gaussian process omits the "
            "term for the change of unit, so it depends on the unit"
        ),
    ),
    Mutant(
        name="adr0501_warped_gp_quantile_not_scaled_back",
        path="uncertis/uq/surrogates/gp_bayes.py",
        old="result = math.ldexp(unit, self.scale_exponent)",
        new="result = unit",
        tests=("test_assurance_guard_warped_gp_scale",),
        origin="ADR-0501",
        meaning=(
            "a quantile of the warped Gaussian process is returned "
            "in the internal unit instead of the unit of the data"
        ),
    ),
    Mutant(
        name="adr0501_warped_gp_quantile_range_not_checked",
        path="uncertis/uq/surrogates/gp_bayes.py",
        old=(
            "if not 0.0 < result < math.inf:\n            raise ValueError(\n"
            '                "the quantile'
        ),
        new='if False:\n            raise ValueError(\n                "the quantile',
        tests=("test_assurance_guard_warped_gp_scale",),
        origin="ADR-0501",
        meaning=(
            "a quantile that is zero or infinite is returned instead of being refused"
        ),
    ),
    Mutant(
        name="adr0501_bayesian_gp_start_outside_box_accepted",
        path="uncertis/uq/surrogates/gp_bayes.py",
        old="    _require_start_in_box(chosen, x, default=prior is None)",
        new="    pass",
        tests=("test_assurance_guard_bayesian_gp_inputs",),
        origin="ADR-0501",
        meaning=(
            "a starting point outside the search box is accepted by "
            "the Bayesian Gaussian process"
        ),
    ),
    Mutant(
        name="adr0501_bayesian_gp_log_bound_doubled",
        path="uncertis/uq/surrogates/gp_bayes.py",
        old="        if abs(value) <= _LOG_BOUND:\n            continue",
        new="        if abs(value) <= 2 * _LOG_BOUND:\n            continue",
        tests=("test_assurance_guard_bayesian_gp_inputs",),
        origin="ADR-0501",
        meaning="values whose logarithm is larger than the stated bound are accepted",
    ),
    Mutant(
        name="adr0501_bayesian_gp_infinite_span_accepted",
        path="uncertis/uq/surrogates/gp_bayes.py",
        old="if not math.isfinite(span):",
        new="if False:",
        tests=("test_assurance_guard_bayesian_gp_inputs",),
        origin="ADR-0501",
        meaning=(
            "a search range whose span overflows is accepted instead of being refused"
        ),
    ),
    Mutant(
        name="adr0501_edmd_negative_index_accepted",
        path="uncertis/uq/surrogates/reduced_order.py",
        old="if not 0 <= index < len(self.eigenvectors):",
        new="if not index < len(self.eigenvectors):",
        tests=("test_assurance_guard_edmd_index",),
        origin="ADR-0501",
        meaning=(
            "a negative mode index is accepted and silently selects "
            "a mode counted from the end"
        ),
    ),
    Mutant(
        name="adr0501_distance_correlation_not_prescaled",
        path="uncertis/stats/descriptive/dependence.py",
        old="    shift = math.frexp(top)[1] if top > 0.0 else 0\n",
        new="    shift = 0\n",
        tests=("test_assurance_guard_distance_correlation",),
        origin="ADR-0501",
        meaning=(
            "the distance correlation of data of extreme size is computed "
            "without a power-of-two scaling and overflows or underflows"
        ),
    ),
    Mutant(
        name="adr0501_distance_correlation_second_pass_dropped",
        path="uncertis/stats/descriptive/dependence.py",
        old="        shift += again\n",
        new="        shift += 0\n",
        tests=("test_assurance_guard_distance_correlation",),
        origin="ADR-0501",
        meaning=(
            "the second rescaling of the distance matrices is dropped, "
            "so data whose distances still overflow give a wrong result"
        ),
    ),
    Mutant(
        name="adr0501_distance_correlation_overflow_not_named",
        path="uncertis/stats/descriptive/dependence.py",
        old=(
            "    except OverflowError:\n        raise ValueError(\n"
            '            f"the {name} exceeds'
        ),
        new=(
            "    except ZeroDivisionError:\n        raise ValueError(\n"
            '            f"the {name} exceeds'
        ),
        tests=("test_assurance_guard_distance_correlation",),
        origin="ADR-0501",
        meaning=(
            "an overflow while scaling back escapes as a bare error "
            "instead of a message naming the quantity"
        ),
    ),
    Mutant(
        name="adr0501_distance_correlation_odd_exponent_ignored",
        path="uncertis/stats/descriptive/dependence.py",
        old="    odd = exponent % 2\n",
        new="    odd = 0\n",
        tests=("test_assurance_guard_distance_correlation",),
        origin="ADR-0501",
        meaning=(
            "an odd binary exponent is not handled when a square root "
            "is scaled back, so the result is off by a factor of the "
            "root of two"
        ),
    ),
    Mutant(
        name="adr0501_shape_moments_mean_correction_dropped",
        path="uncertis/stats/descriptive/order.py",
        old="    shift = math.fsum(scaled) / len(scaled)\n",
        new="    shift = 0.0\n",
        tests=("test_assurance_guard_shape_moments_scale",),
        origin="ADR-0501",
        meaning=(
            "the skewness and kurtosis do not correct the deviations "
            "by their own mean, so a large offset spoils them"
        ),
    ),
    Mutant(
        name="adr0501_shape_moments_constant_sample_accepted",
        path="uncertis/stats/descriptive/order.py",
        old="    if not any(centred):\n        raise ValueError(message)\n",
        new="    if False:\n        raise ValueError(message)\n",
        tests=("test_assurance_guard_shape_moments_scale",),
        origin="ADR-0501",
        meaning="a sample with no spread is not refused by the shape moments",
    ),
    Mutant(
        name="adr0501_shape_moments_deviations_not_scaled",
        path="uncertis/stats/descriptive/order.py",
        old="    scaled, _ = _scaled_deviations(sample, _refined_center(sample))\n",
        new=(
            "    centre = _refined_center(sample)\n    scaled = [v "
            "- centre for v in sample]\n"
        ),
        tests=("test_assurance_guard_shape_moments_scale",),
        origin="ADR-0501",
        meaning=(
            "the deviations behind the shape moments are not scaled "
            "by a power of two, so data of extreme size overflow"
        ),
    ),
    Mutant(
        name="adr0501_bandwidth_not_prescaled",
        path="uncertis/stats/descriptive/bandwidth_selection.py",
        old="    shift = math.frexp(half_range)[1] + 1\n",
        new="    shift = 0\n",
        tests=("test_assurance_guard_bandwidth_scale",),
        origin="ADR-0501",
        meaning=(
            "a kernel bandwidth rule for data of extreme size works "
            "on the unscaled values and overflows or underflows"
        ),
    ),
    Mutant(
        name="adr0501_bandwidth_scaled_value_not_checked",
        path="uncertis/stats/descriptive/bandwidth_selection.py",
        old="    if not 0.0 < scaled < math.inf:\n",
        new="    if False:\n",
        tests=("test_assurance_guard_bandwidth_scale",),
        origin="ADR-0501",
        meaning=(
            "a scaled spread that is zero or infinite is accepted, "
            "so a nonsense bandwidth is returned"
        ),
    ),
    Mutant(
        name="adr0501_bandwidth_overflow_not_named",
        path="uncertis/stats/descriptive/bandwidth_selection.py",
        old=(
            '    except OverflowError:\n        raise ValueError(f"the '
            '{name} exceeds the largest double") from None\n'
        ),
        new=(
            '    except ZeroDivisionError:\n        raise ValueError(f"the '
            '{name} exceeds the largest double") from None\n'
        ),
        tests=("test_assurance_guard_bandwidth_scale",),
        origin="ADR-0501",
        meaning=(
            "a bandwidth that exceeds the double range escapes as a "
            "bare overflow error instead of a message"
        ),
    ),
    Mutant(
        name="adr0501_oversmoothed_overflow_not_named",
        path="uncertis/stats/descriptive/bandwidth_selection.py",
        old=(
            "    except OverflowError:\n        raise ValueError(\n"
            '            "the standard deviation behind the oversmoothed'
        ),
        new=(
            "    except ZeroDivisionError:\n        raise ValueError(\n"
            '            "the standard deviation behind the oversmoothed'
        ),
        tests=("test_assurance_guard_bandwidth_scale",),
        origin="ADR-0501",
        meaning=(
            "an overflow in the standard deviation behind the oversmoothed "
            "bandwidth escapes as a bare error"
        ),
    ),
    Mutant(
        name="adr0501_density_tolerance_ignores_bandwidth",
        path="uncertis/stats/descriptive/density.py",
        old="        tolerance = 1e-13 * max(h, abs(low), abs(high))\n",
        new="        tolerance = 1e-13 * max(1.0, abs(low))\n",
        tests=("test_assurance_guard_bandwidth_scale",),
        origin="ADR-0501",
        meaning=(
            "the tolerance used to place the density does not grow "
            "with the bandwidth, so a wide bandwidth is judged wrongly"
        ),
    ),
    Mutant(
        name="adr0501_density_std_overflow_not_caught",
        path="uncertis/stats/descriptive/density.py",
        old=(
            "        sd = standard_deviation(sample, ddof=1)\n    except OverflowError:"
        ),
        new=(
            "        sd = standard_deviation(sample, ddof=1)\n    except "
            "ZeroDivisionError:"
        ),
        tests=("test_assurance_guard_bandwidth_scale",),
        origin="ADR-0501",
        meaning=(
            "an overflow in the standard deviation used for the default "
            "bandwidth of the density is not turned into the intended "
            "error"
        ),
    ),
    Mutant(
        name="adr0501_density_scores_squared_by_power",
        path="uncertis/stats/descriptive/density.py",
        old=(
            "        scores = [(x - v) / h for v in self.sample]\n "
            "       terms = (math.exp(-0.5 * z * z) for z in scores)\n"
        ),
        new=(
            "        scores = [(x - v) / h for v in self.sample]\n "
            "       terms = (math.exp(-0.5 * z**2) for z in scores)\n"
        ),
        tests=("test_assurance_guard_bandwidth_scale",),
        origin="ADR-0501",
        meaning=(
            "the density squares the scaled distance with a power that "
            "behaves differently at the extremes"
        ),
    ),
    Mutant(
        name="adr0501_bandwidth_factor_order_changed",
        path="uncertis/stats/descriptive/bandwidth_selection.py",
        old="    return 1.144 * math.pow(len(sample), -0.2) * sd\n",
        new="    return 1.144 * sd * math.pow(len(sample), -0.2)\n",
        tests=("test_assurance_guard_bandwidth_scale",),
        origin="ADR-0501",
        meaning=(
            "the rule-of-thumb bandwidth multiplies in another order, "
            "so the product overflows for a huge spread"
        ),
    ),
    Mutant(
        name="adr0501_multivariate_kde_not_prescaled",
        path="uncertis/stats/descriptive/multivariate_density.py",
        old="        shifts.append(math.frexp(half_range)[1] + 1)\n",
        new="        shifts.append(0)\n",
        tests=("test_assurance_guard_multivariate_kde_scale",),
        origin="ADR-0501",
        meaning=(
            "the multivariate kernel density is evaluated on unscaled "
            "columns, so extreme sizes overflow or underflow"
        ),
    ),
    Mutant(
        name="adr0501_multivariate_kde_log_scale_term_dropped",
        path="uncertis/stats/descriptive/multivariate_density.py",
        old="    return scaled + 2.0 * math.log(2.0) * sum(shifts)\n",
        new="    return scaled\n",
        tests=("test_assurance_guard_multivariate_kde_scale",),
        origin="ADR-0501",
        meaning=(
            "the log density of the multivariate kernel estimate omits "
            "the term for the change of unit, so it depends on the "
            "unit"
        ),
    ),
    Mutant(
        name="adr0501_multivariate_kde_overflow_not_named",
        path="uncertis/stats/descriptive/multivariate_density.py",
        old=(
            "        except OverflowError:\n            raise OverflowError(\n"
            '                "the density exceeds'
        ),
        new=(
            "        except ZeroDivisionError:\n            raise OverflowError(\n"
            '                "the density exceeds'
        ),
        tests=("test_assurance_guard_multivariate_kde_scale",),
        origin="ADR-0501",
        meaning=(
            "an overflow of the density escapes as a bare error instead "
            "of the message that the density exceeds the range"
        ),
    ),
    Mutant(
        name="adr0501_multivariate_kde_infinite_sign_lost",
        path="uncertis/stats/descriptive/multivariate_density.py",
        old="            return math.copysign(math.inf, value)\n",
        new="            return value\n",
        tests=("test_assurance_guard_multivariate_kde_scale",),
        origin="ADR-0501",
        meaning="an infinite value is returned without its sign",
    ),
    Mutant(
        name="adr0501_multivariate_kde_far_point_not_minus_infinity",
        path="uncertis/stats/descriptive/multivariate_density.py",
        old="        if math.isinf(nearest):\n            return -math.inf\n",
        new="",
        tests=("test_assurance_guard_multivariate_kde_scale",),
        origin="ADR-0501",
        meaning=(
            "a point infinitely far from every sample point does not "
            "get a log density of minus infinity"
        ),
    ),
    Mutant(
        name="adr0501_covariance_overflow_message_lost",
        path="uncertis/stats/descriptive/descriptive.py",
        old=(
            '        raise ValueError("the covariance exceeds the '
            'largest double") from None'
        ),
        new='        raise ValueError("covariance") from None',
        tests=("test_assurance_guard_moment_refusals",),
        origin="ADR-0501",
        meaning=(
            "the refusal for a covariance beyond the double range does "
            "not say what exceeded it"
        ),
    ),
    Mutant(
        name="adr0501_variance_overflow_not_caught",
        path="uncertis/stats/descriptive/descriptive.py",
        old=(
            "    try:\n        return math.ldexp(total / (len(sample) "
            "- ddof), 2 * exponent)\n    except OverflowError:"
        ),
        new=(
            "    try:\n        return math.ldexp(total / (len(sample) "
            "- ddof), 2 * exponent)\n    except ZeroDivisionError:"
        ),
        tests=("test_assurance_guard_moment_refusals",),
        origin="ADR-0501",
        meaning=(
            "a variance beyond the double range escapes as a bare overflow "
            "error instead of a refusal"
        ),
    ),
    Mutant(
        name="adr0501_std_overflow_not_caught",
        path="uncertis/stats/descriptive/descriptive.py",
        old=(
            "        return math.ldexp(math.sqrt(total / (len(sample) "
            "- ddof)), exponent)\n    except OverflowError:"
        ),
        new=(
            "        return math.ldexp(math.sqrt(total / (len(sample) "
            "- ddof)), exponent)\n    except ZeroDivisionError:"
        ),
        tests=("test_assurance_guard_moment_refusals",),
        origin="ADR-0501",
        meaning=(
            "a standard deviation beyond the double range escapes as "
            "a bare overflow error instead of a refusal"
        ),
    ),
    Mutant(
        name="adr0501_covariance_scale_of_second_variable_lost",
        path="uncertis/stats/descriptive/descriptive.py",
        old="        return math.ldexp(unit, x_exponent + y_exponent)\n",
        new="        return math.ldexp(unit, x_exponent)\n",
        tests=("test_assurance_guard_moment_refusals",),
        origin="ADR-0501",
        meaning=(
            "the covariance of two variables is scaled back with the "
            "exponent of one variable only"
        ),
    ),
    Mutant(
        name="adr0501_robust_mean_half_range_test_dropped",
        path="uncertis/stats/descriptive/robust_mean.py",
        old="    halved = math.isinf(upper - lower)\n",
        new="    halved = False\n",
        tests=("test_assurance_guard_robust_mean_scale",),
        origin="ADR-0501",
        meaning=(
            "a range whose width overflows is not halved before the "
            "robust mean is searched, so the search fails"
        ),
    ),
    Mutant(
        name="adr0501_robust_mean_stop_not_floored",
        path="uncertis/stats/descriptive/robust_mean.py",
        old="        unit_stop = max(math.ldexp(stop, -shift), 5e-324)\n",
        new="        unit_stop = stop\n",
        tests=("test_assurance_guard_robust_mean_scale",),
        origin="ADR-0501",
        meaning=(
            "the stopping tolerance of the robust mean is not kept "
            "above the smallest double, so the search can stop too "
            "early or never"
        ),
    ),
    Mutant(
        name="adr0501_robust_mean_bound_not_scaled_back",
        path="uncertis/stats/descriptive/robust_mean.py",
        old="                bound = math.ldexp(unit_bound, 2 * shift)\n",
        new="                bound = unit_bound\n",
        tests=("test_assurance_guard_robust_mean_scale",),
        origin="ADR-0501",
        meaning="the bound used by the robust mean is left in the internal unit",
    ),
    Mutant(
        name="adr0501_robust_mean_reference_not_added_back",
        path="uncertis/stats/descriptive/robust_mean.py",
        old="        estimate = lower + math.ldexp(root.root, exponent)\n",
        new="        estimate = math.ldexp(root.root, exponent)\n",
        tests=("test_assurance_guard_robust_mean_scale",),
        origin="ADR-0501",
        meaning=(
            "the robust mean forgets to add back the reference point "
            "it was computed about"
        ),
    ),
    Mutant(
        name="adr0501_robust_mean_median_sum_overflows",
        path="uncertis/stats/descriptive/robust_mean.py",
        old=(
            "            0.5 * total\n            if math.isfinite(total)\n"
            "            else 0.5 * ordered[middle - 1] + 0.5 * ordered[middle]\n"
        ),
        new="            0.5 * total\n",
        tests=("test_assurance_guard_robust_mean_scale",),
        origin="ADR-0501",
        meaning=(
            "the median of two middle values is formed from their sum, "
            "which overflows near the largest double"
        ),
    ),
    Mutant(
        name="adr0501_robust_mean_subsample_means_plain_sum",
        path="uncertis/stats/descriptive/robust_mean.py",
        old=(
            "        means.append(_sample_mean(tuple(sample[index] "
            "for index in members)))\n"
        ),
        new=(
            "        means.append(math.fsum(sample[index] for index "
            "in members) / size)\n"
        ),
        tests=("test_assurance_guard_robust_mean_scale",),
        origin="ADR-0501",
        meaning=(
            "the means of the subsamples are formed with a plain sum "
            "that overflows or loses digits"
        ),
    ),
    Mutant(
        name="adr0501_robust_mean_scaled_value_not_checked",
        path="uncertis/stats/descriptive/robust_mean.py",
        old="    if not 0.0 < scaled < math.inf:\n",
        new="    if False:\n",
        tests=("test_assurance_guard_robust_mean_scale",),
        origin="ADR-0501",
        meaning=(
            "a scaled quantity that is zero or infinite is accepted by the robust mean"
        ),
    ),
    Mutant(
        name="adr0501_kde_exponents_default_to_one_not_zero",
        path="uncertis/stats/descriptive/multivariate_density.py",
        old=(
            '            object.__setattr__(self, "_shifts", (0,) '
            "* len(self.points[0]))\n"
        ),
        new=(
            '            object.__setattr__(self, "_shifts", (1,) '
            "* len(self.points[0]))\n"
        ),
        tests=("test_assurance_guard_multivariate_kde_fields",),
        origin="ADR-0501",
        meaning=(
            "a density rebuilt from its seven fields starts with the "
            "wrong binary exponents and so evaluates differently"
        ),
    ),
    Mutant(
        name="adr0501_kde_empty_exponents_left_empty",
        path="uncertis/stats/descriptive/multivariate_density.py",
        old="        if not self._shifts:\n",
        new="        if False:\n",
        tests=("test_assurance_guard_multivariate_kde_fields",),
        origin="ADR-0501",
        meaning=(
            "a density rebuilt from its fields without exponents keeps "
            "them empty, so it cannot be evaluated"
        ),
    ),
    Mutant(
        name="adr0501_matrix_gain_mean_correction_dropped",
        path="uncertis/measurement/calibration/calibration_matrix_gain.py",
        old=(
            "    shift = math.fsum(dev) / n\n    mean += shift\n   "
            " dev = [d - shift for d in dev]\n"
        ),
        new="    shift = 0.0\n    mean += shift\n    dev = [d - shift for d in dev]\n",
        tests=(
            "test_assurance_guard_matrix_gain_origin.ScalarLineOriginTests.test_x_offset_keeps_gain_and_moves_offset",
        ),
        origin="ADR-0501",
        meaning=(
            "the matrix gain fit does not correct the column mean by "
            "the mean of the deviations, so a large offset of the inputs "
            "spoils the offset estimate"
        ),
    ),
    Mutant(
        name="adr0501_matrix_gain_columns_not_centred",
        path="uncertis/measurement/calibration/calibration_matrix_gain.py",
        old="    mean = math.fsum(unit) / n\n",
        new="    mean = 0.0\n",
        tests=(
            "test_assurance_guard_matrix_gain_origin.ScalarLineOriginTests.test_x_offset_keeps_gain_and_moves_offset",
        ),
        origin="ADR-0501",
        meaning=(
            "the columns of the matrix gain fit are not centred, so "
            "a large offset of the inputs spoils the fit"
        ),
    ),
    Mutant(
        name="adr0501_matrix_gain_unit_scale_not_refused",
        path="uncertis/measurement/calibration/calibration_matrix_gain.py",
        old=(
            "    if not math.isfinite(out):\n        raise ValueError(\n"
            '            f"{what} is not representable'
        ),
        new=(
            "    if False:\n        raise ValueError(\n            "
            'f"{what} is not representable'
        ),
        tests=(
            "test_assurance_guard_matrix_gain_origin.ScalarLineOriginTests.test_unit_scale_beyond_the_double_range_is_refused",
        ),
        origin="ADR-0501",
        meaning=(
            "a unit scale beyond the double range is accepted by the "
            "matrix gain fit instead of being refused"
        ),
    ),
    Mutant(
        name="adr0501_matrix_gain_inverse_not_saturated",
        path="uncertis/measurement/calibration/calibration_matrix_gain.py",
        old="        return math.copysign(math.inf, value)",
        new="        return 0.0",
        tests=(
            "test_assurance_guard_matrix_gain_origin.ScalarLineOriginTests.test_design_inverse_beyond_the_double_range_is_infinite",
        ),
        origin="ADR-0501",
        meaning=(
            "a design inverse entry beyond the double range is returned "
            "as zero instead of as an infinity of the right sign"
        ),
    ),
    Mutant(
        name="adr0501_matrix_gain_offset_variance_loses_one_over_n",
        path="uncertis/measurement/calibration/calibration_matrix_gain.py",
        old="    out[q][q] = 1.0 / n + math.fsum",
        new="    out[q][q] = math.fsum",
        tests=(
            "test_assurance_guard_matrix_gain_origin.ScalarLineOriginTests.test_x_offset_keeps_gain_and_moves_offset",
        ),
        origin="ADR-0501",
        meaning="the variance of the fitted offset omits the one-over-n term",
    ),
    Mutant(
        name="adr0501_matrix_gain_error_unit_dropped",
        path="uncertis/measurement/calibration/calibration_matrix_gain.py",
        old="                        power += ey[j] + ey[m]\n",
        new="                        power += 0\n",
        tests=(
            "test_assurance_guard_matrix_gain_origin.TwoChannelOriginTests.test_unit_scales_per_column",
        ),
        origin="ADR-0501",
        meaning=(
            "the unit of the columns is left out of the error covariance, "
            "so the errors do not follow a change of unit"
        ),
    ),
    Mutant(
        name="adr0501_matrix_gain_no_power_of_two_scaling",
        path="uncertis/measurement/calibration/calibration_matrix_gain.py",
        old="    return math.frexp(top)[1] if top > 0.0 else 0\n\n\n",
        new="    return 0\n\n\n",
        tests=(
            "test_assurance_guard_matrix_gain_origin.ScalarLineOriginTests.test_unit_scales",
        ),
        origin="ADR-0501",
        meaning=(
            "the columns of the matrix gain fit are not scaled by a "
            "power of two, so data of extreme size overflow"
        ),
    ),
    Mutant(
        name="adr0501_matrix_gain_cross_entry_sign",
        path="uncertis/measurement/calibration/calibration_matrix_gain.py",
        old="out[a][q] = out[q][a] = -cm[a]",
        new="out[a][q] = out[q][a] = cm[a]",
        tests=(
            "test_assurance_guard_matrix_gain_origin.ScalarLineOriginTests.test_x_offset_keeps_gain_and_moves_offset",
        ),
        origin="ADR-0501",
        meaning=(
            "the cross entries of the design inverse between the offset "
            "and a gain have the wrong sign"
        ),
    ),
    Mutant(
        name="adr0501_polygon_area_no_reference_vertex",
        path="uncertis/measurement/calibration/calibration_models.py",
        old="    x0, y0 = pts[0]\n",
        new="    x0, y0 = 0.0, 0.0\n",
        tests=(
            "test_assurance_guard_polygon_area_origin.PolygonAreaOriginTests.test_offsets_in_each_coordinate_and_both",
        ),
        origin="ADR-0501",
        meaning=(
            "the area of a polygon is computed from the raw coordinates, "
            "so a large common offset spoils it"
        ),
    ),
    Mutant(
        name="adr0501_polygon_area_span_not_checked",
        path="uncertis/measurement/calibration/calibration_models.py",
        old="    if not all(math.isfinite(v) for v in dx + dy):",
        new="    if False:",
        tests=(
            "test_assurance_guard_polygon_area_origin.PolygonAreaOriginTests.test_coordinate_span_beyond_the_double_range_is_refused",
        ),
        origin="ADR-0501",
        meaning=(
            "a polygon whose coordinates span more than the double "
            "range is accepted instead of being refused"
        ),
    ),
    Mutant(
        name="adr0501_polygon_area_overflow_returned_as_infinity",
        path="uncertis/measurement/calibration/calibration_models.py",
        old=(
            '        raise ValueError("the area is not representable '
            'as a finite double") from None'
        ),
        new="        return _orient(math.inf)",
        tests=(
            "test_assurance_guard_polygon_area_origin.PolygonAreaOriginTests.test_area_beyond_the_double_range_is_refused",
        ),
        origin="ADR-0501",
        meaning=(
            "an area beyond the double range is returned as an infinity "
            "instead of being refused"
        ),
    ),
    Mutant(
        name="adr0501_polygon_area_no_power_of_two_scaling",
        path="uncertis/measurement/calibration/calibration_models.py",
        old="    ex, ey = _binary_exponent(dx), _binary_exponent(dy)\n",
        new="    ex, ey = 0, 0\n",
        tests=(
            "test_assurance_guard_polygon_area_origin.PolygonAreaOriginTests.test_long_thin_triangle_whose_coordinate_products_overflow",
        ),
        origin="ADR-0501",
        meaning=(
            "the area of a long thin polygon is computed without a "
            "power-of-two scaling, so the products of coordinates overflow"
        ),
    ),
    Mutant(
        name="adr0501_polygon_area_second_product_sign",
        path="uncertis/measurement/calibration/calibration_models.py",
        old="        terms.append(-(u[j] * w[i]))",
        new="        terms.append(u[j] * w[i])",
        tests=(
            "test_assurance_guard_polygon_area_origin.PolygonAreaOriginTests.test_offsets_in_each_coordinate_and_both",
        ),
        origin="ADR-0501",
        meaning="the second product of each term of the area has the wrong sign",
    ),
    Mutant(
        name="adr0501_ar1_baseline_not_centred",
        path="uncertis/measurement/quality_control/monitor_baseline_ar1.py",
        old=(
            "    mean = math.fsum(unit) / n\n    dev = [v - mean for "
            "v in unit]\n    big"
        ),
        new="    mean = 0.0\n    dev = [v - mean for v in unit]\n    big",
        tests=("test_assurance_guard_ar1_origin.Ar1OriginTests.test_offsets",),
        origin="ADR-0501",
        meaning=(
            "the AR(1) baseline fit does not remove the mean, so a "
            "large offset of the series spoils the fit"
        ),
    ),
    Mutant(
        name="adr0501_ar1_unit_scale_not_refused",
        path="uncertis/measurement/quality_control/monitor_baseline_ar1.py",
        old="    if not math.isfinite(out) or (out == 0.0 and value != 0.0):",
        new="    if False:",
        tests=(
            "test_assurance_guard_ar1_origin.Ar1OriginTests.test_unit_beyond_the_double_range_is_refused",
        ),
        origin="ADR-0501",
        meaning=(
            "a unit beyond the double range is accepted by the AR(1) "
            "fit instead of being refused"
        ),
    ),
    Mutant(
        name="adr0501_ar1_likelihood_unit_term_dropped",
        path="uncertis/measurement/quality_control/monitor_baseline_ar1.py",
        old=" - n * power * math.log(2.0)",
        new="",
        tests=("test_assurance_guard_ar1_origin.Ar1OriginTests.test_unit_scales",),
        origin="ADR-0501",
        meaning=(
            "the log likelihood of the AR(1) fit omits the term for "
            "the change of unit, so it depends on the unit"
        ),
    ),
    Mutant(
        name="adr0501_ar1_variance_error_unit_halved",
        path="uncertis/measurement/quality_control/monitor_baseline_ar1.py",
        old="_in_units(math.sqrt(cov[1][1]), 2 * power,",
        new="_in_units(math.sqrt(cov[1][1]), power,",
        tests=("test_assurance_guard_ar1_origin.Ar1OriginTests.test_unit_scales",),
        origin="ADR-0501",
        meaning=(
            "the error of the variance estimate is scaled back with "
            "the unit instead of its square"
        ),
    ),
    Mutant(
        name="adr0501_ar1_no_standardisation",
        path="uncertis/measurement/quality_control/monitor_baseline_ar1.py",
        old="    centre, power, z = _standardise(xs)\n",
        new="    centre, power, z = 0.0, 0, xs\n",
        tests=("test_assurance_guard_ar1_origin.Ar1OriginTests.test_offsets",),
        origin="ADR-0501",
        meaning=(
            "the AR(1) fit works on the raw series, so a large offset "
            "or an extreme unit spoils it"
        ),
    ),
    Mutant(
        name="adr0501_ar1_underflow_to_zero_accepted",
        path="uncertis/measurement/quality_control/monitor_baseline_ar1.py",
        old="or (out == 0.0 and value != 0.0)",
        new="",
        tests=(
            "test_assurance_guard_ar1_origin.Ar1OriginTests.test_unit_beyond_the_double_range_is_refused",
        ),
        origin="ADR-0501",
        meaning=(
            "a value that underflows to zero when scaled is accepted "
            "instead of being refused"
        ),
    ),
    Mutant(
        name="adr0501_correlation_zero_total_not_refused",
        path="uncertis/measurement/comparison/agreement.py",
        old="    if x_total == 0.0 or y_total == 0.0:\n",
        new="    if False:\n",
        tests=(
            "test_assurance_guard_correlation_scale.PairwiseCorrelationScaleTests.test_missing_values_and_constant_column",
        ),
        origin="ADR-0501",
        meaning=(
            "a column with no spread is not recognised in a pairwise "
            "correlation and a division by zero follows"
        ),
    ),
    Mutant(
        name="adr0501_pearson_constant_sample_accepted",
        path="uncertis/measurement/comparison/agreement.py",
        old="    if value is None:\n",
        new="    if False:\n",
        tests=(
            "test_assurance_guard_correlation_scale.PearsonScaleTests.test_constant_sample_is_still_refused",
        ),
        origin="ADR-0501",
        meaning="a constant sample is not refused by the Pearson correlation",
    ),
    Mutant(
        name="adr0501_pairwise_undefined_entry_shown_as_zero",
        path="uncertis/measurement/data/quality.py",
        old="math.nan if value is None else value",
        new="0.0 if value is None else value",
        tests=(
            "test_assurance_guard_correlation_scale.PairwiseCorrelationScaleTests.test_missing_values_and_constant_column",
        ),
        origin="ADR-0501",
        meaning=(
            "a correlation that is undefined because a column is constant "
            "appears as zero in the matrix instead of as not-a-number"
        ),
    ),
    Mutant(
        name="adr0501_correlation_cross_sum_not_corrected",
        path="uncertis/measurement/comparison/agreement.py",
        old="    cross = _corrected_cross_sum(x_scaled, y_scaled)\n",
        new=(
            "    cross = math.fsum(p * q for p, q in zip(x_scaled, "
            "y_scaled, strict=True))\n"
        ),
        tests=(
            "test_assurance_guard_correlation_scale.PairwiseCorrelationScaleTests.test_offset_up_to_2_pow_40",
        ),
        origin="ADR-0501",
        meaning=(
            "the cross sum of the correlation is a plain sum, so a "
            "large offset of the data spoils the value"
        ),
    ),
    Mutant(
        name="adr0501_correlation_no_centring_or_scaling",
        path="uncertis/measurement/comparison/agreement.py",
        old="    x_scaled, x_total, _ = _scaled_moments(tuple(xs))\n",
        new="    x_scaled, x_total, _ = (tuple(xs), math.fsum(v * v for v in xs), 0)\n",
        tests=(
            "test_assurance_guard_correlation_scale.PairwiseCorrelationScaleTests.test_missing_values_and_constant_column",
        ),
        origin="ADR-0501",
        meaning=(
            "the correlation works on raw values with a plain sum of "
            "squares, so extreme sizes or offsets give a wrong value"
        ),
    ),
    Mutant(
        name="adr0501_concordance_mean_difference_from_plain_means",
        path="uncertis/measurement/comparison/agreement.py",
        old="delta = _refined_center(tuple(_differences(xs, ys)))",
        new="delta = math.fsum(xs) / n - math.fsum(ys) / n",
        tests=(
            "test_assurance_guard_agreement_origin.ConcordanceOriginTests.test_common_offset",
        ),
        origin="ADR-0501",
        meaning=(
            "the concordance correlation takes the difference of the "
            "means from plain sums, so a large common offset spoils "
            "it"
        ),
    ),
    Mutant(
        name="adr0501_concordance_joint_scale_not_used",
        path="uncertis/measurement/comparison/agreement.py",
        old="top = max(exponents)",
        new="top = 0",
        tests=(
            "test_assurance_guard_agreement_origin.ConcordanceOriginTests.test_identical_readings_give_one",
        ),
        origin="ADR-0501",
        meaning=(
            "the concordance correlation does not scale the three sums "
            "by one common power of two, so identical readings no longer "
            "give exactly one"
        ),
    ),
    Mutant(
        name="adr0501_bland_altman_equal_levels_accepted",
        path="uncertis/measurement/comparison/agreement.py",
        old="    if saa == 0.0:",
        new="    if False:",
        tests=(
            "test_assurance_guard_agreement_origin.BlandAltmanOriginTests.test_equal_levels_are_still_refused",
        ),
        origin="ADR-0501",
        meaning="a Bland-Altman trend is fitted although every level is equal",
    ),
    Mutant(
        name="adr0501_bland_altman_zero_spread_taken_as_spread",
        path="uncertis/measurement/comparison/agreement.py",
        old="    if d_total > 0.0:",
        new="    if d_total >= 0.0:",
        tests=(
            "test_assurance_guard_agreement_origin.BlandAltmanOriginTests.test_constant_difference_at_a_large_offset",
        ),
        origin="ADR-0501",
        meaning="a constant difference at a large offset is treated as having spread",
    ),
    Mutant(
        name="adr0501_bland_altman_slope_not_rescaled",
        path="uncertis/measurement/comparison/agreement.py",
        old='beta = _ldexp(slope, d_exp - u_exp, "the trend slope")',
        new="beta = slope",
        tests=(
            "test_assurance_guard_agreement_origin.BlandAltmanOriginTests.test_scale_of_the_unit",
        ),
        origin="ADR-0501",
        meaning=(
            "the trend slope of a Bland-Altman analysis is returned "
            "in the internal unit instead of following the unit of "
            "the readings"
        ),
    ),
    Mutant(
        name="adr0501_bland_altman_overflowing_difference_accepted",
        path="uncertis/measurement/comparison/agreement.py",
        old="if not all(math.isfinite(v) for v in diffs):",
        new="if False:",
        tests=(
            "test_assurance_guard_agreement_origin.BlandAltmanOriginTests.test_overflowing_difference_is_refused_with_a_reason",
        ),
        origin="ADR-0501",
        meaning="a paired difference that overflows is not refused with a reason",
    ),
    Mutant(
        name="adr0501_bland_altman_residual_without_slope",
        path="uncertis/measurement/comparison/agreement.py",
        old="residual = [v - slope * u for u, v in zip(u_dev, d_dev, strict=True)]",
        new="residual = [v for u, v in zip(u_dev, d_dev, strict=True)]",
        tests=(
            "test_assurance_guard_agreement_origin.BlandAltmanOriginTests.test_common_offset_of_either_sign",
        ),
        origin="ADR-0501",
        meaning=(
            "the residuals of the Bland-Altman trend are formed without "
            "subtracting the fitted slope, so the standard error is "
            "wrong"
        ),
    ),
    Mutant(
        name="adr0501_bland_altman_levels_not_centred",
        path="uncertis/measurement/comparison/agreement.py",
        old=(
            "level_dev = [0.5 * (x - cx) + 0.5 * (y - cy) for x, y "
            "in zip(xs, ys, strict=True)]"
        ),
        new="level_dev = [0.5 * (x + y) for x, y in zip(xs, ys, strict=True)]",
        tests=(
            "test_assurance_guard_agreement_origin.BlandAltmanOriginTests.test_common_offset_of_either_sign",
        ),
        origin="ADR-0501",
        meaning=(
            "the levels of the Bland-Altman trend are formed from the "
            "raw readings, so a large common offset spoils them"
        ),
    ),
    Mutant(
        name="adr0501_gaussian_sequence_mean_not_scaled_back",
        path="uncertis/measurement/design/sequential/betting.py",
        old="mean = reference + math.ldexp(mean_dev, exponent)",
        new="mean = reference + mean_dev",
        tests=(
            "test_assurance_guard_confidence_sequence_origin.GaussianSequenceTests.test_unshifted_bounds_are_the_exact_ones",
        ),
        origin="ADR-0501",
        meaning=(
            "the bounds of a Gaussian confidence sequence lose the "
            "power-of-two scale of the mean deviation"
        ),
    ),
    Mutant(
        name="adr0501_gaussian_log_e_deviations_not_scaled",
        path="uncertis/measurement/design/sequential/betting.py",
        old="scaled, _ = _scaled_deviations(values, mu0)",
        new="scaled = [v - mu0 for v in values]",
        tests=(
            "test_assurance_guard_confidence_sequence_origin.GaussianLogEProcessTests.test_scale_of_the_unit",
        ),
        origin="ADR-0501",
        meaning=(
            "the log e-process of a Gaussian sequence forms its deviations "
            "without a power-of-two scale, so extreme units overflow"
        ),
    ),
    Mutant(
        name="adr0501_gaussian_first_reading_equal_to_null_accepted",
        path="uncertis/measurement/design/sequential/betting.py",
        old="    if values[0] == mu0:",
        new="    if False:",
        tests=(
            "test_assurance_guard_confidence_sequence_origin.GaussianLogEProcessTests.test_first_reading_equal_to_the_null_is_still_refused",
        ),
        origin="ADR-0501",
        meaning=(
            "a first reading equal to the null mean is not refused "
            "with the intended message"
        ),
    ),
    Mutant(
        name="adr0501_universal_sequence_prior_shift_misplaced",
        path="uncertis/measurement/design/universal_inference/normal_mean.py",
        old="residual = (x - prior.mean) - shift",
        new="residual = x - (prior.mean + shift)",
        tests=(
            "test_assurance_guard_confidence_sequence_origin.UniversalSequenceTests.test_confidence_sequence_follows_an_offset",
        ),
        origin="ADR-0501",
        meaning=(
            "the residual of the universal confidence sequence is formed "
            "in another order, so an offset of the data and the prior "
            "is not followed exactly"
        ),
    ),
    Mutant(
        name="adr0501_universal_estimates_reference_zero",
        path="uncertis/measurement/design/universal_inference/normal_mean.py",
        old="    distance = 0.0\n    reference = values[0]",
        new="    distance = 0.0\n    reference = 0.0",
        tests=(
            "test_assurance_guard_confidence_sequence_origin.UniversalSequenceTests.test_estimates_follow_an_offset_of_data_and_prior",
        ),
        origin="ADR-0501",
        meaning=(
            "the estimates of the universal sequence are formed about "
            "zero instead of the first reading, so an offset spoils "
            "them"
        ),
    ),
    Mutant(
        name="adr0501_universal_overflowing_squares_accepted",
        path="uncertis/measurement/design/universal_inference/normal_mean.py",
        old="if not (math.isfinite(distance) and math.isfinite(ss)):",
        new="if False:",
        tests=(
            "test_assurance_guard_confidence_sequence_origin.UniversalSequenceTests.test_overflowing_squares_are_refused_with_a_reason",
        ),
        origin="ADR-0501",
        meaning="sums of squares that overflow are not refused with a reason",
    ),
    Mutant(
        name="adr0501_universal_leading_readings_always_differ",
        path="uncertis/measurement/design/universal_inference/normal_mean.py",
        old="differs = differs or x != centre",
        new="differs = True",
        tests=(
            "test_assurance_guard_confidence_sequence_origin.UniversalLogEProcessTests.test_leading_readings_equal_to_the_null_give_minus_infinity",
        ),
        origin="ADR-0501",
        meaning=(
            "leading readings that equal the null mean are counted "
            "as different, so the log e-process does not start at minus "
            "infinity"
        ),
    ),
    Mutant(
        name="adr0501_universal_log_e_shift_term_dropped",
        path="uncertis/measurement/design/universal_inference/normal_mean.py",
        old="out.append(a + 0.5 * n * (_LOG_2PIE + math.log(v / n) + shift_log))",
        new="out.append(a + 0.5 * n * (_LOG_2PIE + math.log(v / n)))",
        tests=(
            "test_assurance_guard_confidence_sequence_origin.UniversalLogEProcessTests.test_shift_of_readings_null_mean_and_prior",
        ),
        origin="ADR-0501",
        meaning=(
            "the log e-process of the universal sequence omits the "
            "term of the unit shift, so it depends on the unit"
        ),
    ),
    Mutant(
        name="adr0501_huber_no_reference_value",
        path="uncertis/measurement/data/quality.py",
        old="    reference = _low_median(x)",
        new="    reference = 0.0",
        tests=(
            "test_assurance_guard_huber_origin.HuberOriginTests.test_offsets_move_the_estimate_and_nothing_else",
        ),
        origin="ADR-0501",
        meaning=(
            "the Huber location estimate works on the raw values, so "
            "a large offset changes its weights, scale and iterations"
        ),
    ),
    Mutant(
        name="adr0501_huber_reference_not_added_back",
        path="uncertis/measurement/data/quality.py",
        old="    mu += reference",
        new="    mu += 0.0",
        tests=(
            "test_assurance_guard_huber_origin.HuberOriginTests.test_offsets_move_the_estimate_and_nothing_else",
        ),
        origin="ADR-0501",
        meaning=(
            "the Huber location estimate does not add back the reference "
            "value it was computed about"
        ),
    ),
    Mutant(
        name="adr0501_huber_scale_about_zero",
        path="uncertis/measurement/data/quality.py",
        old="median([abs(d - med) for d in dev])",
        new="median([abs(d) for d in dev])",
        tests=(
            "test_assurance_guard_huber_origin.HuberOriginTests.test_unshifted_estimate_is_the_exact_root",
        ),
        origin="ADR-0501",
        meaning=(
            "the median absolute deviation inside the Huber estimate "
            "is taken about zero instead of the median"
        ),
    ),
    Mutant(
        name="adr0501_huber_far_apart_values_accepted",
        path="uncertis/measurement/data/quality.py",
        old="if not all(math.isfinite(d) for d in dev):",
        new="if False:",
        tests=(
            "test_assurance_guard_huber_origin.HuberOriginTests.test_values_further_apart_than_the_float_range_are_refused",
        ),
        origin="ADR-0501",
        meaning=(
            "values that are further apart than the double range are "
            "accepted by the Huber estimate instead of being refused"
        ),
    ),
    Mutant(
        name="adr0501_norm_small_sum_of_squares_not_rescaled",
        path="uncertis/core/_dense.py",
        old="    if _SQUARES_REPRESENTABLE <= total < math.inf:\n",
        new="    if 0.0 <= total < math.inf:\n",
        tests=("test_assurance_guard_euclidean_norm",),
        origin="ADR-0501",
        meaning=(
            "the Euclidean norm of a vector of tiny entries uses the "
            "underflowed sum of squares instead of rescaling first"
        ),
    ),
    Mutant(
        name="adr0501_norm_overflowed_sum_of_squares_used",
        path="uncertis/core/_dense.py",
        old="    if _SQUARES_REPRESENTABLE <= total < math.inf:\n",
        new="    if _SQUARES_REPRESENTABLE <= total:\n",
        tests=("test_assurance_guard_euclidean_norm",),
        origin="ADR-0501",
        meaning=(
            "the Euclidean norm of a vector of huge entries uses the "
            "overflowed sum of squares instead of rescaling first"
        ),
    ),
    Mutant(
        name="adr0501_norm_summation_overflow_not_caught",
        path="uncertis/core/_dense.py",
        old="    except OverflowError:\n        total = math.inf\n",
        new="    except OverflowError:\n        raise\n",
        tests=("test_assurance_guard_euclidean_norm",),
        origin="ADR-0501",
        meaning=(
            "an overflow while summing the squares escapes as an error "
            "instead of triggering the rescaled computation"
        ),
    ),
    Mutant(
        name="adr0501_norm_undefined_component_not_noticed",
        path="uncertis/core/_dense.py",
        old="        if v != v:\n            return math.nan\n",
        new="",
        tests=("test_assurance_guard_euclidean_norm",),
        origin="ADR-0501",
        meaning=(
            "the norm of a vector with an undefined entry is not-a-number "
            "only by accident instead of by a check"
        ),
    ),
    Mutant(
        name="adr0501_norm_infinite_component_scaled",
        path="uncertis/core/_dense.py",
        old="    if math.isinf(largest):\n        return math.inf\n",
        new="",
        tests=("test_assurance_guard_euclidean_norm",),
        origin="ADR-0501",
        meaning=(
            "the norm of a vector with an infinite entry goes through "
            "the rescaling and returns not-a-number instead of infinity"
        ),
    ),
    Mutant(
        name="adr0501_norm_beyond_range_raised",
        path="uncertis/core/_dense.py",
        old="    except OverflowError:\n        return math.inf\n",
        new="    except OverflowError:\n        raise\n",
        tests=("test_assurance_guard_euclidean_norm",),
        origin="ADR-0501",
        meaning=(
            "a norm that exceeds the double range raises an overflow "
            "error instead of being infinity"
        ),
    ),
    Mutant(
        name="adr0501_norm_entries_multiplied_by_the_scale",
        path="uncertis/core/_dense.py",
        old="math.ldexp(v, -exponent) ** 2",
        new="math.ldexp(v, exponent) ** 2",
        tests=("test_assurance_guard_euclidean_norm",),
        origin="ADR-0501",
        meaning=(
            "the entries are multiplied by the scale instead of divided, "
            "so the norm is wrong for large or tiny vectors"
        ),
    ),
    Mutant(
        name="adr0501_norm_scale_not_restored",
        path="uncertis/core/_dense.py",
        old="        return math.ldexp(math.sqrt(total), exponent)\n",
        new="        return math.sqrt(total)\n",
        tests=("test_assurance_guard_euclidean_norm",),
        origin="ADR-0501",
        meaning="the norm of a rescaled vector is returned without restoring the scale",
    ),
    Mutant(
        name="adr0501_norm_square_threshold_too_low",
        path="uncertis/core/_dense.py",
        old="_SQUARES_REPRESENTABLE = 2.0**-960\n",
        new="_SQUARES_REPRESENTABLE = 2.0**-1070\n",
        tests=("test_assurance_guard_euclidean_norm",),
        origin="ADR-0501",
        meaning=(
            "a sum of squares that has already lost digits to underflow "
            "is accepted as it stands"
        ),
    ),
    Mutant(
        name="adr0501_rank_correlation_pair_from_product",
        path="uncertis/uq/modeling/fitting.py",
        old=(
            "            if da == 0.0 or db == 0.0:\n              "
            "  continue\n            if (da > 0.0) == (db > 0.0):\n"
        ),
        new=(
            "            if da * db == 0.0:\n                continue\n"
            "            if da * db > 0.0:\n"
        ),
        tests=("test_assurance_guard_rank_correlation",),
        origin="ADR-0501",
        meaning=(
            "a pair of observations is classified as concordant or "
            "discordant from the product of differences, which underflows "
            "to zero for tiny differences"
        ),
    ),
    Mutant(
        name="adr0501_rank_correlation_concordance_inverted",
        path="uncertis/uq/modeling/fitting.py",
        old="            if (da > 0.0) == (db > 0.0):\n",
        new="            if (da > 0.0) != (db > 0.0):\n",
        tests=("test_assurance_guard_rank_correlation",),
        origin="ADR-0501",
        meaning=(
            "concordant and discordant pairs are swapped, so the rank "
            "correlation has the wrong sign"
        ),
    ),
    Mutant(
        name="adr0501_rank_correlation_one_sided_tie_counted",
        path="uncertis/uq/modeling/fitting.py",
        old="            if da == 0.0 or db == 0.0:\n                continue\n",
        new="            if da == 0.0 and db == 0.0:\n                continue\n",
        tests=("test_assurance_guard_rank_correlation",),
        origin="ADR-0501",
        meaning="a pair tied in one sample only is counted as concordant or discordant",
    ),
    Mutant(
        name="adr0501_line_posterior_residuals_from_intercept",
        path="uncertis/uq/bayesian/correlated.py",
        old="            ((v - ybar) - slope * (u - xbar)) ** 2\n",
        new="            (v - intercept - slope * u) ** 2\n",
        tests=("test_assurance_guard_line_posterior",),
        origin="ADR-0501",
        meaning=(
            "the residuals of the line are formed from the intercept, "
            "so a large offset of the data spoils the posterior"
        ),
    ),
    Mutant(
        name="adr0501_vif_columns_not_centred",
        path="uncertis/stats/inference/regression/linear_models.py",
        old="    deviations = [value - mean for value in scaled]\n    correction",
        new="    deviations = list(scaled)\n    correction",
        tests=("test_assurance_guard_vif_origin.VarianceInflationOriginTests",),
        origin="ADR-0501",
        meaning=(
            "the variance inflation factors are computed from uncentred "
            "columns, so a large offset of a predictor changes them"
        ),
    ),
    Mutant(
        name="adr0501_vif_single_predictor_not_one",
        path="uncertis/stats/inference/regression/linear_models.py",
        old=(
            "        if not others:\n            result[names[j]] = "
            "1.0\n            continue"
        ),
        new="        if False:\n            continue",
        tests=(
            "test_assurance_guard_vif_origin.VarianceInflationOriginTests.test_single_predictor_is_one",
        ),
        origin="ADR-0501",
        meaning=(
            "a model with a single predictor is not given the inflation "
            "factor one by a shortcut and goes through the general "
            "path"
        ),
    ),
    Mutant(
        name="adr0501_vif_columns_not_scaled_by_a_power_of_two",
        path="uncertis/stats/inference/regression/linear_models.py",
        old=(
            "    exponent = math.frexp(max(abs(value) for value in "
            "values))[1]\n    scaled"
        ),
        new="    exponent = 0\n    scaled",
        tests=(
            "test_assurance_guard_vif_origin.VarianceInflationOriginTests.test_columns_near_the_largest_double",
        ),
        origin="ADR-0501",
        meaning=(
            "predictor columns near the largest double are not scaled "
            "before the inflation factors are formed, so they overflow"
        ),
    ),
    Mutant(
        name="adr0501_regression_fit_never_centres_columns",
        path="uncertis/stats/inference/regression/linear_models.py",
        old="        if abs(mean) > high - low:\n            centres[j] = mean",
        new="        if False:\n            centres[j] = mean",
        tests=("test_assurance_guard_vif_origin.InterceptFitOriginTests",),
        origin="ADR-0501",
        meaning=(
            "the least squares fit never centres a column with a large "
            "offset, so the coefficients lose digits"
        ),
    ),
    Mutant(
        name="adr0501_regression_intercept_correction_sign",
        path="uncertis/stats/inference/regression/linear_models.py",
        old="out[constant_index] = coefficients[constant_index] - absorbed",
        new="out[constant_index] = coefficients[constant_index] + absorbed",
        tests=("test_assurance_guard_vif_origin.InterceptFitOriginTests",),
        origin="ADR-0501",
        meaning=(
            "the intercept of a fit with centred columns is corrected "
            "in the wrong direction"
        ),
    ),
    Mutant(
        name="adr0501_gram_inverse_corner_term_dropped",
        path="uncertis/stats/inference/regression/linear_models.py",
        old=(
            "    corner = math.fsum([row_c[c]] + [t[k] * row_c[k] for "
            "k in range(size) if k != c])"
        ),
        new="    corner = row_c[c]",
        tests=("test_assurance_guard_vif_origin.InterceptFitOriginTests",),
        origin="ADR-0501",
        meaning=(
            "the corner entry of the inverse of the Gram matrix leaves "
            "out the terms from the other columns, so the intercept "
            "variance is wrong"
        ),
    ),
    Mutant(
        name="adr0501_kernel_score_not_scaled_back",
        path="uncertis/stats/inference/smoothing/smoothing.py",
        old="    if exponent == 0 or not math.isfinite(score):\n        return score",
        new="    if True:\n        return score",
        tests=(
            "test_assurance_guard_kernel_regression_origin.KernelRegressionScaleTests",
        ),
        origin="ADR-0501",
        meaning=(
            "the cross-validation score of kernel regression is returned "
            "in the internal unit instead of the unit of the responses"
        ),
    ),
    Mutant(
        name="adr0501_kernel_fit_restore_drops_the_centre",
        path="uncertis/stats/inference/smoothing/smoothing.py",
        old="        return math.ldexp(value, exponent) + centre",
        new="        return math.ldexp(value, exponent)",
        tests=(
            "test_assurance_guard_kernel_regression_origin.KernelRegressionOriginTests.test_fitted_values_follow_the_shift_of_y",
        ),
        origin="ADR-0501",
        meaning=(
            "the fitted values of kernel regression are returned without "
            "adding back the centre of the responses"
        ),
    ),
    Mutant(
        name="adr0501_loess_fitted_drops_the_centre",
        path="uncertis/stats/inference/smoothing/smoothing.py",
        old="    fitted = tuple(m + centre for m in local)",
        new="    fitted = tuple(m for m in local)",
        tests=(
            "test_assurance_guard_kernel_regression_origin.LoessOriginTests.test_fitted_and_residuals_against_the_exact_fit",
        ),
        origin="ADR-0501",
        meaning=(
            "the fitted values of a local regression are returned without "
            "the centre of the responses"
        ),
    ),
    Mutant(
        name="adr0501_loess_prediction_drops_the_centre",
        path="uncertis/stats/inference/smoothing/smoothing.py",
        old=(
            "            + centre\n            for x0 in coerce_finite_sample(points, "
            'name="points")'
        ),
        new='            for x0 in coerce_finite_sample(points, name="points")',
        tests=(
            "test_assurance_guard_kernel_regression_origin.LoessOriginTests.test_predict_at_the_data_equals_the_fitted_values",
        ),
        origin="ADR-0501",
        meaning=(
            "predictions of a local regression are returned without "
            "the centre of the responses"
        ),
    ),
    Mutant(
        name="adr0501_working_response_never_centred",
        path="uncertis/stats/inference/smoothing/splines.py",
        old=(
            "    centre = _origin_centre(ys)\n    work = _centred(ys, "
            "centre)\n    exponent = _power_of_two_exponent(max(abs(value) "
            "for value in work))"
        ),
        new=(
            "    centre = 0.0\n    work = _centred(ys, centre)\n   "
            " exponent = _power_of_two_exponent(max(abs(value) for "
            "value in work))"
        ),
        tests=(
            "test_assurance_guard_kernel_regression_origin.KernelRegressionOriginTests.test_exact_score_at_every_origin",
        ),
        origin="ADR-0501",
        meaning=(
            "the working response of the smoothers is never centred, "
            "so a large offset of the responses spoils kernel and local "
            "regression"
        ),
    ),
    Mutant(
        name="adr0501_loess_robustness_cutoff_on_uncentred_responses",
        path="uncertis/stats/inference/smoothing/smoothing.py",
        old="        tiny = 1e-12 * max(1.0, max(abs(v) for v in work))",
        new="        tiny = 1e-12 * max(1.0, max(abs(v) for v in ys))",
        tests=(
            "test_assurance_guard_kernel_regression_origin.LoessOriginTests.test_robustness_iterations_do_not_see_the_offset",
        ),
        origin="ADR-0501",
        meaning=(
            "the robustness cut-off of local regression is taken from "
            "the uncentred responses, so an offset changes the robustness "
            "iterations"
        ),
    ),
    Mutant(
        name="adr0501_pspline_basis_on_uncentred_x",
        path="uncertis/stats/inference/smoothing/splines.py",
        old=(
            "    centre = _origin_centre((lower, upper))\n    if centre "
            "== 0.0:\n        return bspline_design_matrix(xs, knots, "
            "p)"
        ),
        new=(
            "    centre = 0.0\n    if centre == 0.0:\n        return "
            "bspline_design_matrix(xs, knots, p)"
        ),
        tests=(
            "test_assurance_guard_spline_origin.PenalizedSplineOriginTests.test_fixed_smoothing_matches_the_exact_fit",
        ),
        origin="ADR-0501",
        meaning=(
            "the basis of a penalised spline is built on uncentred "
            "abscissae, so a large offset of x spoils the fit"
        ),
    ),
    Mutant(
        name="adr0501_pspline_response_uncentred",
        path="uncertis/stats/inference/smoothing/splines.py",
        old=(
            "    centre, exponent, work = _working_response(ys)\n  "
            "  problem = PenalizedProblem("
        ),
        new="    centre, exponent, work = 0.0, 0, ys\n    problem = PenalizedProblem(",
        tests=(
            "test_assurance_guard_spline_origin.PenalizedSplineOriginTests.test_fixed_smoothing_matches_the_exact_fit",
        ),
        origin="ADR-0501",
        meaning=(
            "the response of a penalised spline is not centred, so "
            "a large offset of the responses spoils the fit"
        ),
    ),
    Mutant(
        name="adr0501_pspline_coefficients_lose_the_centre",
        path="uncertis/stats/inference/smoothing/splines.py",
        old="        coefficients = tuple(v + centre for v in coefficients)",
        new="        coefficients = tuple(v for v in coefficients)",
        tests=(
            "test_assurance_guard_spline_origin.PenalizedSplineOriginTests.test_fixed_smoothing_matches_the_exact_fit",
        ),
        origin="ADR-0501",
        meaning=(
            "the coefficients of a penalised spline are returned without "
            "the centre of the responses"
        ),
    ),
    Mutant(
        name="adr0501_pspline_fitted_loses_the_centre",
        path="uncertis/stats/inference/smoothing/splines.py",
        old="        fitted = tuple(v + centre for v in fitted)",
        new="        fitted = tuple(v for v in fitted)",
        tests=(
            "test_assurance_guard_spline_origin.PenalizedSplineOriginTests.test_fixed_smoothing_matches_the_exact_fit",
        ),
        origin="ADR-0501",
        meaning=(
            "the fitted values of a penalised spline are returned without "
            "the centre of the responses"
        ),
    ),
    Mutant(
        name="adr0501_pspline_reml_criterion_not_shifted_back",
        path="uncertis/stats/inference/smoothing/splines.py",
        old=(
            "                return criterion + (n - null_dimension) "
            "* exponent * math.log(2.0)"
        ),
        new="                return criterion",
        tests=(
            "test_assurance_guard_spline_origin.PenalizedSplineScaleTests.test_reml_criterion_shifts_by_the_log_unit",
        ),
        origin="ADR-0501",
        meaning=(
            "the REML criterion of a penalised spline does not include "
            "the term for the change of unit, so it depends on the "
            "unit"
        ),
    ),
    Mutant(
        name="adr0501_pspline_response_not_scaled",
        path="uncertis/stats/inference/smoothing/splines.py",
        old=(
            "    exponent = _power_of_two_exponent(max(abs(value) for "
            "value in work))\n    if exponent:\n        work = tuple(math.ldexp(value, "
            "-exponent) for value in work)\n    return centre, exponent, "
            "work"
        ),
        new="    exponent = 0\n    return centre, exponent, work",
        tests=(
            "test_assurance_guard_spline_origin.PenalizedSplineScaleTests.test_selected_smoothing_is_unit_free",
        ),
        origin="ADR-0501",
        meaning=(
            "the response of a penalised spline is not scaled by a "
            "power of two, so the selected smoothing depends on the "
            "unit"
        ),
    ),
    Mutant(
        name="adr0501_smoothing_spline_values_lose_the_centre",
        path="uncertis/stats/inference/smoothing/splines.py",
        old=(
            "    if centre:\n        values = tuple(v + centre for "
            "v in values)\n    return SmoothingSplineFit("
        ),
        new="    return SmoothingSplineFit(",
        tests=(
            "test_assurance_guard_spline_origin.SmoothingSplineOriginTests.test_fixed_smoothing_matches_the_exact_fit",
        ),
        origin="ADR-0501",
        meaning=(
            "the fitted values of a smoothing spline are returned without "
            "the centre of the responses"
        ),
    ),
    Mutant(
        name="adr0501_smoothing_spline_response_uncentred",
        path="uncertis/stats/inference/smoothing/splines.py",
        old="    centre, ey, work = _working_response(ys)\n    if ex:",
        new="    centre, ey, work = 0.0, 0, ys\n    if ex:",
        tests=(
            "test_assurance_guard_spline_origin.SmoothingSplineOriginTests.test_fixed_smoothing_matches_the_exact_fit",
        ),
        origin="ADR-0501",
        meaning=(
            "a smoothing spline works on uncentred responses, so a "
            "large offset spoils the fit"
        ),
    ),
    Mutant(
        name="adr0501_pspline_outside_domain_check_dropped",
        path="uncertis/stats/inference/smoothing/splines.py",
        old=(
            "    if not all(lower <= v <= upper for v in xs):\n    "
            "    return bspline_design_matrix(xs, knots, p)\n"
        ),
        new="",
        tests=(
            "test_assurance_guard_spline_origin.PenalizedSplineOriginTests.test_points_outside_the_domain_are_still_reported",
        ),
        origin="ADR-0501",
        meaning=(
            "a point outside the domain of a penalised spline is no "
            "longer named with its original coordinate"
        ),
    ),
    Mutant(
        name="adr0501_incomplete_normal_no_centring",
        path="uncertis/stats/inference/multivariate/missing.py",
        old=(
            "            centre = mean if abs(mean) > max(column) - "
            "min(column) else 0.0"
        ),
        new="            centre = 0.0",
        tests=(
            "test_assurance_guard_incomplete_normal_origin.IncompleteNormalOriginTests.test_complete_data_match_the_exact_moments",
        ),
        origin="ADR-0501",
        meaning=(
            "the normal fit to incomplete data does not centre a variable "
            "with a large offset, so the estimates lose digits"
        ),
    ),
    Mutant(
        name="adr0501_incomplete_normal_no_power_of_two_scaling",
        path="uncertis/stats/inference/multivariate/missing.py",
        old=(
            "            exponents.append(exponent if abs(exponent) "
            "> _UNIT_WINDOW else 0)"
        ),
        new="            exponents.append(0)",
        tests=(
            "test_assurance_guard_incomplete_normal_origin.IncompleteNormalScaleTests.test_tiny_unit_keeps_the_standard_errors",
        ),
        origin="ADR-0501",
        meaning=(
            "the normal fit to incomplete data does not scale variables "
            "by a power of two, so a tiny or huge unit spoils the standard "
            "errors"
        ),
    ),
    Mutant(
        name="adr0501_incomplete_normal_mean_loses_the_centre",
        path="uncertis/stats/inference/multivariate/missing.py",
        old='            _unscaled(m, k, "a mean", strict=False) + c',
        new='            _unscaled(m, k, "a mean", strict=False)',
        tests=(
            "test_assurance_guard_incomplete_normal_origin.IncompleteNormalOriginTests.test_complete_data_match_the_exact_moments",
        ),
        origin="ADR-0501",
        meaning=(
            "the estimated means of the normal fit to incomplete data "
            "are returned without adding back the centre"
        ),
    ),
    Mutant(
        name="adr0501_incomplete_normal_jacobian_sign",
        path="uncertis/stats/inference/multivariate/missing.py",
        old="            log_likelihood=result.log_likelihood - jacobian,",
        new="            log_likelihood=result.log_likelihood + jacobian,",
        tests=(
            "test_assurance_guard_incomplete_normal_origin.IncompleteNormalScaleTests.test_unit_scaling_of_every_estimate",
        ),
        origin="ADR-0501",
        meaning=(
            "the log likelihood of the normal fit to incomplete data "
            "is corrected for the change of unit with the wrong sign"
        ),
    ),
    Mutant(
        name="adr0501_incomplete_normal_errors_not_scaled_back",
        path="uncertis/stats/inference/multivariate/missing.py",
        old=(
            '            errors = standard.back_vector(errors, "a '
            'standard error of the mean")'
        ),
        new="            pass",
        tests=(
            "test_assurance_guard_incomplete_normal_origin.IncompleteNormalScaleTests.test_unit_scaling_of_every_estimate",
        ),
        origin="ADR-0501",
        meaning=(
            "the standard errors of the means are returned in the internal "
            "unit instead of the unit of the data"
        ),
    ),
    Mutant(
        name="adr0501_incomplete_normal_underflow_not_refused",
        path="uncertis/stats/inference/multivariate/missing.py",
        old=(
            "    if not math.isfinite(result) or (strict and value "
            "!= 0.0 and result == 0.0):"
        ),
        new="    if not math.isfinite(result):",
        tests=(
            "test_assurance_guard_incomplete_normal_origin.IncompleteNormalScaleTests.test_unrepresentable_estimates_are_refused_with_a_reason",
        ),
        origin="ADR-0501",
        meaning=(
            "a variance that underflows to zero is returned instead of being refused"
        ),
    ),
    Mutant(
        name="adr0501_incomplete_normal_imputation_scale_not_refused",
        path="uncertis/stats/inference/multivariate/missing.py",
        old="    if any(_Standardization(data).exponents):",
        new="    if False:",
        tests=(
            "test_assurance_guard_incomplete_normal_origin.IncompleteNormalScaleTests.test_imputation_names_the_scale_instead_of_overflowing",
        ),
        origin="ADR-0501",
        meaning=(
            "imputation on data that needed rescaling overflows instead "
            "of refusing with a message that names the scale"
        ),
    ),
    Mutant(
        name="adr0501_incomplete_normal_start_not_mapped",
        path="uncertis/stats/inference/multivariate/missing.py",
        old=(
            "        start = standard.forward_parameters(\n        "
            "    *_checked_parameters(initial[0], initial[1], width)\n"
            "        )"
        ),
        new="        start = _checked_parameters(initial[0], initial[1], width)",
        tests=(
            "test_assurance_guard_incomplete_normal_origin.IncompleteNormalOriginTests.test_start_values_are_mapped_into_the_working_coordinates",
        ),
        origin="ADR-0501",
        meaning=(
            "a starting value given by the user is not mapped into "
            "the working coordinates, so the iteration starts from "
            "the wrong point"
        ),
    ),
    Mutant(
        name="adr0501_effect_sizes_never_rescaled",
        path="uncertis/stats/inference/testing/power.py",
        old="    return exponent if abs(exponent) > _UNIT_WINDOW else 0",
        new="    return 0",
        tests=("test_assurance_guard_effect_size_scale.EffectSizeScaleTests",),
        origin="ADR-0501",
        meaning=(
            "effect sizes are computed on the data as they are, so "
            "data of extreme size overflow or underflow"
        ),
    ),
    Mutant(
        name="adr0501_pooled_sd_not_scaled_back",
        path="uncertis/stats/inference/testing/power.py",
        old="        restored = math.ldexp(value, exponent)\n    except OverflowError:",
        new="        restored = value\n    except OverflowError:",
        tests=(
            "test_assurance_guard_effect_size_scale.EffectSizeScaleTests.test_pooled_standard_deviation_carries_the_unit",
        ),
        origin="ADR-0501",
        meaning=(
            "the pooled standard deviation is returned in the internal "
            "unit instead of the unit of the data"
        ),
    ),
    Mutant(
        name="adr0501_pooled_sd_unrepresentable_not_refused",
        path="uncertis/stats/inference/testing/power.py",
        old="    if not math.isfinite(restored) or restored == 0.0:",
        new="    if False:",
        tests=(
            "test_assurance_guard_effect_size_scale.EffectSizeScaleTests.test_unrepresentable_pooled_deviation_is_refused_with_a_reason",
        ),
        origin="ADR-0501",
        meaning=(
            "a pooled standard deviation that is zero or infinite after "
            "scaling back is returned instead of being refused"
        ),
    ),
    Mutant(
        name="adr0501_effect_size_null_value_not_scaled",
        path="uncertis/stats/inference/testing/power.py",
        old=(
            "            centre = math.ldexp(reference, -exponent) "
            "if exponent else reference"
        ),
        new="            centre = reference",
        tests=(
            "test_assurance_guard_effect_size_scale.EffectSizeScaleTests.test_one_sample_reference_value_is_in_the_unit_of_the_data",
        ),
        origin="ADR-0501",
        meaning=(
            "the null value of a one-sample effect size is not brought "
            "into the unit used for the data"
        ),
    ),
    Mutant(
        name="adr0501_effect_size_samples_not_scaled",
        path="uncertis/stats/inference/testing/power.py",
        old="    a, b = _in_unit(a, exponent), _in_unit(b, exponent)",
        new="    pass",
        tests=(
            "test_assurance_guard_effect_size_scale.EffectSizeScaleTests.test_cohens_d_is_a_ratio",
        ),
        origin="ADR-0501",
        meaning=(
            "the samples of a two-sample or paired effect size are "
            "not scaled, so data of extreme size overflow or underflow"
        ),
    ),
    Mutant(
        name="adr0501_durbin_watson_not_rescaled",
        path="uncertis/stats/inference/regression/model_comparison.py",
        old="    if abs(exponent) > _SCALE_WINDOW:",
        new="    if False:",
        tests=(
            "test_assurance_guard_effect_size_scale.DurbinWatsonScaleTests.test_ratio_is_the_same_at_every_scale",
        ),
        origin="ADR-0501",
        meaning=(
            "the Durbin-Watson statistic of residuals of extreme size "
            "is formed from unscaled squares and overflows or underflows"
        ),
    ),
    Mutant(
        name="adr0501_mac_first_shape_not_scaled",
        path="uncertis/inverse/identification/modal.py",
        old="    a = _scaled_to_unit_magnitude(a)\n",
        new="",
        tests=("test_assurance_guard_modal_mac",),
        origin="ADR-0501",
        meaning=(
            "the modal assurance criterion of a first mode shape of "
            "extreme size overflows or underflows"
        ),
    ),
    Mutant(
        name="adr0501_mac_second_shape_not_scaled",
        path="uncertis/inverse/identification/modal.py",
        old="    b = _scaled_to_unit_magnitude(b)\n",
        new="",
        tests=("test_assurance_guard_modal_mac",),
        origin="ADR-0501",
        meaning=(
            "the modal assurance criterion of a second mode shape of "
            "extreme size overflows or underflows"
        ),
    ),
    Mutant(
        name="adr0501_mac_shapes_scaled_up_not_down",
        path="uncertis/inverse/identification/modal.py",
        old="    return tuple(math.ldexp(value, -exponent) for value in vector)\n",
        new="    return tuple(math.ldexp(value, exponent) for value in vector)\n",
        tests=("test_assurance_guard_modal_mac",),
        origin="ADR-0501",
        meaning=(
            "mode shapes are scaled in the wrong direction, so a shape "
            "of extreme size overflows or underflows"
        ),
    ),
    Mutant(
        name="adr0501_mac_shapes_scaled_by_a_fixed_exponent",
        path="uncertis/inverse/identification/modal.py",
        old="    exponent = math.frexp(largest)[1]\n",
        new="    exponent = 0\n",
        tests=("test_assurance_guard_modal_mac",),
        origin="ADR-0501",
        meaning=(
            "mode shapes are scaled by one fixed exponent instead of "
            "their own, so shapes of very different size are mishandled"
        ),
    ),
    Mutant(
        name="adr0501_inverse_prediction_low_part_dropped",
        path="uncertis/measurement/calibration/calibration_matrix_gain.py",
        old="            (a - b) - e for a, b, e in",
        new="            (a - b) for a, b, e in",
        tests=(
            "test_assurance_guard_matrix_gain_inverse_origin.ScalarInverseTests.test_both_offsets",
            "test_assurance_guard_matrix_gain_inverse_origin.ScalarInverseTests.test_offsets_of_y",
        ),
        origin="ADR-0501",
        meaning=(
            "the centred inverse prediction drops the low-order part "
            "of a sum, so a large offset costs digits"
        ),
    ),
    Mutant(
        name="adr0501_inverse_prediction_centre_subtracted",
        path="uncertis/measurement/calibration/calibration_matrix_gain.py",
        old="        x = tuple(a + b for a, b in zip(x, fit.centre, strict=True))",
        new="        x = tuple(a - b for a, b in zip(x, fit.centre, strict=True))",
        tests=(
            "test_assurance_guard_matrix_gain_inverse_origin.ScalarInverseTests.test_offsets_of_x",
        ),
        origin="ADR-0501",
        meaning=(
            "the centred inverse prediction subtracts the centre of "
            "the inputs where it should add it"
        ),
    ),
    Mutant(
        name="adr0501_inverse_prediction_uncentred_covariance",
        path="uncertis/measurement/calibration/calibration_matrix_gain.py",
        old="        cov_b = fit.centred_covariance\n",
        new="        cov_b = fit.covariance\n",
        tests=(
            "test_assurance_guard_matrix_gain_inverse_origin.ScalarInverseTests.test_offsets_of_x",
        ),
        origin="ADR-0501",
        meaning=(
            "the uncertainty of the centred inverse prediction is taken "
            "from the uncentred covariance, so it depends on the offset"
        ),
    ),
    Mutant(
        name="adr0501_inverse_prediction_centred_path_disabled",
        path="uncertis/measurement/calibration/calibration_matrix_gain.py",
        old="    centred = (\n        bool(fit.centred_covariance)\n",
        new="    centred = (\n        False\n",
        tests=(
            "test_assurance_guard_matrix_gain_inverse_origin.ScalarInverseTests.test_offsets_of_x",
        ),
        origin="ADR-0501",
        meaning=(
            "the matrix gain inverse prediction never uses the centred "
            "computation, so a large offset spoils it"
        ),
    ),
    Mutant(
        name="adr0501_inverse_prediction_offset_error_term_dropped",
        path="uncertis/measurement/calibration/calibration_matrix_gain.py",
        old="        hi, lo = _two_sum(ycols[j][3], delta)\n",
        new="        hi, lo = ycols[j][3] + delta, 0.0\n",
        tests=(
            "test_assurance_guard_matrix_gain_inverse_origin.ScalarInverseTests.test_both_offsets",
            "test_assurance_guard_matrix_gain_inverse_origin.ScalarInverseTests.test_offsets_of_y",
        ),
        origin="ADR-0501",
        meaning=(
            "the centred offset is stored without its rounding error "
            "term, so a large offset costs digits"
        ),
    ),
    Mutant(
        name="adr0501_inverse_prediction_covariance_from_uncentred_mean",
        path="uncertis/measurement/calibration/calibration_matrix_gain.py",
        old="centred_cov = stacked(_augmented_inverse(c_inv, lag_x, n))",
        new="centred_cov = stacked(_augmented_inverse(c_inv, tuple(xmean), n))",
        tests=(
            "test_assurance_guard_matrix_gain_inverse_origin.ScalarInverseTests.test_offsets_of_x",
        ),
        origin="ADR-0501",
        meaning=(
            "the covariance of the centred inverse prediction is built "
            "from the uncentred mean, so it depends on the offset"
        ),
    ),
    Mutant(
        name="adr0501_inverse_prediction_lag_correction_sign",
        path="uncertis/measurement/calibration/calibration_matrix_gain.py",
        old="[lag_y] + [-coef[j][a] * lag_x[a] for a in range(q)]",
        new="[lag_y] + [coef[j][a] * lag_x[a] for a in range(q)]",
        tests=(
            "test_assurance_guard_matrix_gain_inverse_origin.ScalarInverseTests.test_offsets_of_x",
        ),
        origin="ADR-0501",
        meaning=(
            "the lag correction of the centred offset is applied with the wrong sign"
        ),
    ),
    Mutant(
        name="adr0501_old_style_fit_wrong_covariance",
        path="uncertis/measurement/calibration/calibration_matrix_gain.py",
        old="        cov_b = fit.covariance\n",
        new="        cov_b = fit.design_inverse\n",
        tests=(
            "test_assurance_guard_matrix_gain_inverse_origin.ScalarInverseTests.test_old_style_fit_keeps_its_value",
        ),
        origin="ADR-0501",
        meaning=(
            "a fit made the old way keeps its value but is given a wrong covariance"
        ),
    ),
    Mutant(
        name="adr0501_common_mean_data_not_scaled",
        path="uncertis/measurement/inference/imputation_stacked_lr.py",
        old=(
            "    scaled = [[math.ldexp(v, -exponent) for v in row] for row in data]\n"
        ),
        new="    exponent = 0\n    scaled = data\n",
        tests=("test_assurance_guard_common_mean_scale",),
        origin="ADR-0501",
        meaning=(
            "the common-mean fit of data in a very large or very small "
            "unit overflows or loses its digits because the data are no "
            "longer divided by a power of two"
        ),
    ),
    Mutant(
        name="adr0501_common_mean_log_det_unit_lost",
        path="uncertis/measurement/inference/imputation_stacked_lr.py",
        old=("    log_det = log_det_spd(cov) + 2.0 * p * exponent * math.log(2.0)\n"),
        new="    log_det = log_det_spd(cov)\n",
        tests=("test_assurance_guard_common_mean_scale",),
        origin="ADR-0501",
        meaning=(
            "the log-likelihoods of the common-mean fit change with the "
            "unit of the data because the scaling is not put back into "
            "the log-determinant"
        ),
    ),
    Mutant(
        name="adr0501_common_mean_origin_shift_lost",
        path="uncertis/measurement/inference/imputation_stacked_lr.py",
        old="    shift = list(data[0])\n",
        new="    shift = [0.0] * p\n",
        tests=("test_assurance_guard_common_mean_scale",),
        origin="ADR-0501",
        meaning=(
            "the common-mean fit of data far from zero loses its digits "
            "because the moments are no longer formed about the first row"
        ),
    ),
    Mutant(
        name="adr0501_common_mean_difference_from_rounded_means",
        path="uncertis/measurement/inference/imputation_stacked_lr.py",
        old=(
            "            ones_p[j] * ((shift[i] - shift[j]) + (offset[i] "
            "- offset[j]))\n"
        ),
        new=(
            "            ones_p[j] * ((shift[i] + offset[i]) - (shift[j] "
            "+ offset[j]))\n"
        ),
        tests=("test_assurance_guard_common_mean_scale",),
        origin="ADR-0501",
        meaning=(
            "the common mean of data with a large offset is wrong in its "
            "last digits because the means are added before they are "
            "subtracted"
        ),
    ),
    Mutant(
        name="adr0501_common_mean_covariance_unit_sign",
        path="uncertis/measurement/inference/imputation_stacked_lr.py",
        old="    twice = 2 * exponent\n",
        new="    twice = -2 * exponent\n",
        tests=("test_assurance_guard_common_mean_scale",),
        origin="ADR-0501",
        meaning=(
            "the covariance of the common-mean fit is given in the wrong "
            "unit, scaled the opposite way, whenever the data are not of "
            "order one"
        ),
    ),
    Mutant(
        name="adr0501_common_mean_overflow_unnamed",
        path="uncertis/measurement/inference/imputation_stacked_lr.py",
        old=(
            '    except OverflowError:\n        raise ValueError(\n            f"{name}'
        ),
        new=(
            "    except ZeroDivisionError:\n        raise "
            'ValueError(\n            f"{name}'
        ),
        tests=("test_assurance_guard_common_mean_scale",),
        origin="ADR-0501",
        meaning=(
            "a covariance that is not a finite double raises an "
            "unrelated overflow error instead of a message that names "
            "the covariance"
        ),
    ),
    Mutant(
        name="adr0501_concordance_interval_unit_not_removed",
        path="uncertis/measurement/comparison/proficiency.py",
        old="    xs, ys = _common_unit_scaled(xs, ys)\n",
        new="",
        tests=("test_assurance_guard_concordance_scale",),
        origin="ADR-0501",
        meaning=(
            "the concordance interval of readings in a very large or "
            "very small unit overflows or loses its digits because the "
            "readings are not scaled"
        ),
    ),
    Mutant(
        name="adr0501_concordance_interval_scaled_up",
        path="uncertis/measurement/comparison/proficiency.py",
        old="        [math.ldexp(v, -exponent) for v in xs],\n",
        new="        [math.ldexp(v, exponent) for v in xs],\n",
        tests=("test_assurance_guard_concordance_scale",),
        origin="ADR-0501",
        meaning=(
            "the concordance interval of large readings overflows "
            "because the first sample is multiplied by the power of two "
            "instead of divided"
        ),
    ),
    Mutant(
        name="adr0501_concordance_second_sample_unscaled",
        path="uncertis/measurement/comparison/proficiency.py",
        old="        [math.ldexp(v, -exponent) for v in ys],\n",
        new="        [v for v in ys],\n",
        tests=("test_assurance_guard_concordance_scale",),
        origin="ADR-0501",
        meaning=(
            "the concordance interval is wrong when the two samples are "
            "in a large unit because only the first sample is scaled"
        ),
    ),
    Mutant(
        name="adr0501_ellipse_outer_unit_zero",
        path="uncertis/engineering/aerospace/ascent.py",
        old="    outer = _exponent_of_largest([*xs, *ys])\n",
        new="    outer = 0\n",
        tests=("test_assurance_guard_dispersion_ellipse_scale",),
        origin="ADR-0501",
        meaning=(
            "the dispersion ellipse of samples in a very large or very "
            "small unit overflows or underflows because no common "
            "scaling is applied"
        ),
    ),
    Mutant(
        name="adr0501_ellipse_x_not_scaled",
        path="uncertis/engineering/aerospace/ascent.py",
        old="    xs = [math.ldexp(v, -outer) for v in xs]\n",
        new="",
        tests=("test_assurance_guard_dispersion_ellipse_scale",),
        origin="ADR-0501",
        meaning=(
            "the dispersion ellipse is distorted when the samples are in "
            "a large unit because the first coordinate is not scaled "
            "like the second"
        ),
    ),
    Mutant(
        name="adr0501_ellipse_centre_not_scaled_back",
        path="uncertis/engineering/aerospace/ascent.py",
        old="        (math.ldexp(mx, outer), math.ldexp(my, outer)),\n",
        new="        (mx, my),\n",
        tests=("test_assurance_guard_dispersion_ellipse_scale",),
        origin="ADR-0501",
        meaning=(
            "the centre of the dispersion ellipse is returned in the "
            "scaled unit instead of the unit of the data"
        ),
    ),
    Mutant(
        name="adr0501_ellipse_major_axis_unit_sign",
        path="uncertis/engineering/aerospace/ascent.py",
        old="_unscaled_semi_axis(k * math.sqrt(lam1), outer)",
        new="_unscaled_semi_axis(k * math.sqrt(lam1), -outer)",
        tests=("test_assurance_guard_dispersion_ellipse_scale",),
        origin="ADR-0501",
        meaning=(
            "the major semi-axis of the dispersion ellipse is scaled "
            "back the wrong way, so it is wrong by a power of two squared"
        ),
    ),
    Mutant(
        name="adr0501_ellipse_infinite_axis_accepted",
        path="uncertis/engineering/aerospace/ascent.py",
        old="    if not 0.0 < axis < math.inf:\n",
        new="    if False:\n",
        tests=("test_assurance_guard_dispersion_ellipse_scale",),
        origin="ADR-0501",
        meaning=(
            "a dispersion ellipse whose semi-axis is not a finite "
            "positive double is returned instead of refused"
        ),
    ),
    Mutant(
        name="adr0501_ellipse_overflow_not_converted",
        path="uncertis/engineering/aerospace/ascent.py",
        old="    except OverflowError:\n        axis = math.inf\n",
        new="    except ZeroDivisionError:\n        axis = math.inf\n",
        tests=("test_assurance_guard_dispersion_ellipse_scale",),
        origin="ADR-0501",
        meaning=(
            "a semi-axis that overflows raises an unrelated overflow "
            "error instead of the message that the semi-axis is not "
            "representable"
        ),
    ),
    Mutant(
        name="adr0501_l_moments_centring_removed",
        path="uncertis/engineering/risk/hazard/extremes.py",
        old="    deviations = [x - centre for x in ordered]\n",
        new="    deviations = list(ordered)\n",
        tests=("test_assurance_guard_extremes_scale.LMomentsOffsetTest",),
        origin="ADR-0501",
        meaning=(
            "the higher sample L-moments of data with a large offset "
            "lose their digits because the deviations from the median "
            "are not formed"
        ),
    ),
    Mutant(
        name="adr0501_l_moments_mean_from_deviations",
        path="uncertis/engineering/risk/hazard/extremes.py",
        old="        math.fsum(ordered) / n,\n",
        new="        b[0],\n",
        tests=("test_assurance_guard_extremes_scale.LMomentsOffsetTest",),
        origin="ADR-0501",
        meaning=(
            "the first sample L-moment, the mean, is wrong by the offset "
            "because it is read from the centred sums"
        ),
    ),
    Mutant(
        name="adr0501_mean_residual_life_not_scaled",
        path="uncertis/engineering/risk/hazard/extremes.py",
        old="    exponent = math.frexp(max(excess))[1]\n",
        new="    exponent = 0\n",
        tests=("test_assurance_guard_extremes_scale.MeanResidualLifeScaleTest",),
        origin="ADR-0501",
        meaning=(
            "the mean residual life of excesses of very large size "
            "overflows in the squares because the excesses are not "
            "divided by a power of two"
        ),
    ),
    Mutant(
        name="adr0501_mean_residual_life_scaled_up",
        path="uncertis/engineering/risk/hazard/extremes.py",
        old="    scaled = [math.ldexp(e, -exponent) for e in excess]\n",
        new="    scaled = [math.ldexp(e, exponent) for e in excess]\n",
        tests=("test_assurance_guard_extremes_scale.MeanResidualLifeScaleTest",),
        origin="ADR-0501",
        meaning=(
            "the mean residual life of large excesses overflows because "
            "the excesses are multiplied by the power of two instead of "
            "divided"
        ),
    ),
    Mutant(
        name="adr0501_mean_residual_life_upper_not_scaled_back",
        path="uncertis/engineering/risk/hazard/extremes.py",
        old="        upper = math.ldexp(mean + half, exponent)\n",
        new="        upper = mean + half\n",
        tests=("test_assurance_guard_extremes_scale.MeanResidualLifeScaleTest",),
        origin="ADR-0501",
        meaning=(
            "the upper confidence limit of the mean residual life is "
            "returned in the scaled unit while the mean and the lower "
            "limit are in the unit of the data"
        ),
    ),
    Mutant(
        name="adr0501_mean_residual_life_infinite_excess_accepted",
        path="uncertis/engineering/risk/hazard/extremes.py",
        old="    if not all(math.isfinite(e) for e in excess):\n",
        new="    if False:\n",
        tests=("test_assurance_guard_extremes_scale.MeanResidualLifeScaleTest",),
        origin="ADR-0501",
        meaning=(
            "an excess that is not a finite double is accepted and gives "
            "a nan or infinite mean residual life instead of an error"
        ),
    ),
    Mutant(
        name="adr0501_mean_residual_life_overflow_unnamed",
        path="uncertis/engineering/risk/hazard/extremes.py",
        old=(
            "    except OverflowError:\n        raise "
            'ValueError(\n            "a confidence limit'
        ),
        new=(
            "    except ZeroDivisionError:\n        raise "
            'ValueError(\n            "a confidence limit'
        ),
        tests=("test_assurance_guard_extremes_scale.MeanResidualLifeScaleTest",),
        origin="ADR-0501",
        meaning=(
            "a confidence limit that overflows raises an unrelated "
            "overflow error instead of a message that names the limit"
        ),
    ),
    Mutant(
        name="adr0501_robust_location_centring_removed",
        path="uncertis/stats/inference/regression/robust.py",
        old="    sample = [x - origin for x in raw]\n",
        new="    sample = list(raw)\n    origin = 0.0\n",
        tests=("test_assurance_guard_robust_location_offset",),
        origin="ADR-0501",
        meaning=(
            "the robust location of data far from zero loses its digits "
            "because the sample is not centred before the iteration"
        ),
    ),
    Mutant(
        name="adr0501_robust_location_origin_not_added_back",
        path="uncertis/stats/inference/regression/robust.py",
        old="    mu += origin\n",
        new="",
        tests=("test_assurance_guard_robust_location_offset",),
        origin="ADR-0501",
        meaning=(
            "the robust location is returned relative to the centring "
            "point instead of in the unit and origin of the data"
        ),
    ),
    Mutant(
        name="adr0501_robust_location_origin_subtracted",
        path="uncertis/stats/inference/regression/robust.py",
        old="    mu += origin\n",
        new="    mu -= origin\n",
        tests=("test_assurance_guard_robust_location_offset",),
        origin="ADR-0501",
        meaning=(
            "the robust location is shifted the wrong way by twice the centring point"
        ),
    ),
    Mutant(
        name="adr0501_line_inverse_estimate_without_centre",
        path="uncertis/measurement/calibration/calibration.py",
        old="x = rel if c0 == 0.0 else c0 + rel",
        new="x = rel",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the inverse prediction about a centre returns the distance "
            "from the centre instead of the reference value"
        ),
    ),
    Mutant(
        name="adr0501_line_inverse_zero_centre_added",
        path="uncertis/measurement/calibration/calibration.py",
        old="x = rel if c0 == 0.0 else c0 + rel",
        new="x = c0 + rel",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "a zero estimate from a negative slope loses its sign "
            "because a centre of zero is added to it"
        ),
    ),
    Mutant(
        name="adr0501_ols_centred_covariance_at_zero",
        path="uncertis/measurement/calibration/calibration.py",
        old=(
            "centred_covariance=((va, centred_cov_ab), (centred_cov_ab, "
            "centred_vb)),\n    )\n\n\n"
        ),
        new=(
            "centred_covariance=((va, cov_ab), (cov_ab, vb)),\n    "
            ")\n\n\n"
        ),
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the least-squares fit gives the covariance at zero as its "
            "centred covariance, which cancels for reference values far "
            "from zero"
        ),
    ),
    Mutant(
        name="adr0501_ols_centred_cross_term_sign",
        path="uncertis/measurement/calibration/calibration.py",
        old="centred_cov_ab = -gap_x * va",
        new="centred_cov_ab = gap_x * va",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the covariance of the slope and of the centred intercept of "
            "the least-squares fit has the wrong sign"
        ),
    ),
    Mutant(
        name="adr0501_ols_centred_variance_without_gap",
        path="uncertis/measurement/calibration/calibration.py",
        old="centred_vb = s2 / n + gap_x * gap_x * va",
        new="centred_vb = s2 / n",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the variance of the centred intercept of the least-squares "
            "fit omits the distance between the centre and the mean of "
            "the references"
        ),
    ),
    Mutant(
        name="adr0501_ols_centred_intercept_at_zero",
        path="uncertis/measurement/calibration/calibration.py",
        old="centred_b = mz + _mean_residue(zs, mz) - a * gap_x",
        new="centred_b = b",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the least-squares fit gives its intercept at zero as the "
            "value of the line at the centre"
        ),
    ),
    Mutant(
        name="adr0501_ols_centred_intercept_at_the_mean",
        path="uncertis/measurement/calibration/calibration.py",
        old="centred_b = mz + _mean_residue(zs, mz) - a * gap_x",
        new="centred_b = mz + _mean_residue(zs, mz)",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the centred intercept of the least-squares fit is the value "
            "of the line at the mean of the references, not at the "
            "stated centre"
        ),
    ),
    Mutant(
        name="adr0501_deming_centred_intercept_at_zero",
        path="uncertis/measurement/calibration/calibration.py",
        old=("centred_b = mz + _mean_residue(zs, mz) - a * _mean_residue(xs, mx)"),
        new="centred_b = b",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the Deming fit gives its intercept at zero as the value of "
            "the line at the centre"
        ),
    ),
    Mutant(
        name="adr0501_deming_centred_intercept_from_rounded_means",
        path="uncertis/measurement/calibration/calibration.py",
        old=("centred_b = mz + _mean_residue(zs, mz) - a * _mean_residue(xs, mx)"),
        new="centred_b = mz - a * mx",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the centred intercept of the Deming fit is formed from the "
            "rounded means and loses its digits for reference values far "
            "from zero"
        ),
    ),
    Mutant(
        name="adr0501_york_centred_intercept_at_zero",
        path="uncertis/measurement/calibration/calibration.py",
        old="centre=cx,\n        centred_intercept=centred_b,",
        new="centre=cx,\n        centred_intercept=b,",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the weighted fit gives its intercept at zero as the value "
            "of the line at the centre"
        ),
    ),
    Mutant(
        name="adr0501_york_centred_covariance_at_zero",
        path="uncertis/measurement/calibration/calibration.py",
        old=(
            "centred_covariance=((var_slope, centred_cab), (centred_cab, centred_vb)),"
        ),
        new="centred_covariance=((var_slope, cab), (cab, vb)),",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the weighted fit gives the covariance at zero as its "
            "centred covariance, which cancels for reference values far "
            "from zero"
        ),
    ),
    Mutant(
        name="adr0501_york_centred_cross_term_at_the_mean",
        path="uncertis/measurement/calibration/calibration.py",
        old=('-xm_gap * var_slope, "covariance of slope and centred intercept"'),
        new=('-xm_total * var_slope, "covariance of slope and centred intercept"'),
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the covariance of the slope and of the centred intercept of "
            "the weighted fit is taken about zero instead of about the "
            "centre"
        ),
    ),
    Mutant(
        name="adr0501_york_centred_variance_at_the_mean",
        path="uncertis/measurement/calibration/calibration.py",
        old="var_mean + xm_gap * xm_gap * var_slope,",
        new="var_mean + xm_total * xm_total * var_slope,",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the variance of the centred intercept of the weighted fit "
            "is taken about zero instead of about the centre"
        ),
    ),
    Mutant(
        name="adr0501_line_inverse_cancellation_floor_looser",
        path="uncertis/measurement/calibration/calibration.py",
        old="_CANCELLATION_FLOOR = 2.0**-40",
        new="_CANCELLATION_FLOOR = 2.0**-50",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "an inverse prediction whose coefficient terms cancel to "
            "fifty bits is answered with a wrong uncertainty"
        ),
    ),
    Mutant(
        name="adr0501_line_inverse_cancellation_floor_stricter",
        path="uncertis/measurement/calibration/calibration.py",
        old="_CANCELLATION_FLOOR = 2.0**-40",
        new="_CANCELLATION_FLOOR = 2.0**-30",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "an inverse prediction that keeps seven digits is refused as unresolved"
        ),
    ),
    Mutant(
        name="adr0501_line_inverse_monte_carlo_draws_shifted",
        path="uncertis/measurement/calibration/calibration.py",
        old="values.append((zz + uz * rng.gauss(0.0, 1.0) - bb) / aa)",
        new=("values.append(c0 + (zz + uz * rng.gauss(0.0, 1.0) - bb) / aa)"),
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the Monte Carlo spread of the inverse prediction is formed "
            "from values of the size of the centre and loses its digits"
        ),
    ),
    Mutant(
        name="adr0501_line_inverse_gradient_subtracts_centre",
        path="uncertis/measurement/calibration/calibration.py",
        old="grad = (1.0 / a, -1.0 / a, -(zz - b) / (a * a))",
        new="grad = (1.0 / a, -1.0 / a, -(zz - b - c0) / (a * a))",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the sensitivity to the slope is wrong when a centre is "
            "given because the centre is subtracted from the indication"
        ),
    ),
    Mutant(
        name="adr0501_line_inverse_cancellation_not_refused",
        path="uncertis/measurement/calibration/calibration.py",
        old="        if not remaining > _CANCELLATION_FLOOR:\n",
        new="        if False:\n",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the inverse prediction from coefficients at zero returns a "
            "wrong uncertainty for reference values far from zero "
            "without an error"
        ),
    ),
    Mutant(
        name="adr0501_line_inverse_refuses_negative_only",
        path="uncertis/measurement/calibration/calibration.py",
        old="        if not remaining > _CANCELLATION_FLOOR:\n",
        new="        if remaining < -_CANCELLATION_FLOOR:\n",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "an inverse prediction whose coefficient terms cancel to a "
            "small positive remainder is answered with a wrong "
            "uncertainty"
        ),
    ),
    Mutant(
        name="adr0501_line_inverse_remainder_over_signed_sum",
        path="uncertis/measurement/calibration/calibration.py",
        old=("remaining = math.fsum(terms) / math.fsum(abs(t) for t in terms)"),
        new="remaining = math.fsum(terms) / math.fsum(terms)",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the cancellation of the coefficient terms is measured "
            "against their signed sum, so it is never seen"
        ),
    ),
    Mutant(
        name="adr0501_line_inverse_contributions_not_scaled",
        path="uncertis/measurement/calibration/calibration.py",
        old=("        p, q = slope_part / largest, intercept_part / largest\n"),
        new="        p, q = slope_part, intercept_part\n",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the cancellation test fails with a division by zero for "
            "coefficients in a very small unit because the squares "
            "underflow"
        ),
    ),
    Mutant(
        name="adr0501_line_inverse_zero_covariance_divided",
        path="uncertis/measurement/calibration/calibration.py",
        old="    if 0.0 < largest < math.inf:\n",
        new="    if largest < math.inf:\n",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "exact coefficients, with a zero covariance, raise a "
            "division by zero in the cancellation test"
        ),
    ),
    Mutant(
        name="adr0501_line_inverse_overflow_called_cancellation",
        path="uncertis/measurement/calibration/calibration.py",
        old="    if 0.0 < largest < math.inf:\n",
        new="    if 0.0 < largest:\n",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "a sensitivity that is not a finite double is described as a "
            "cancellation instead of a value that is not finite"
        ),
    ),
    Mutant(
        name="adr0501_line_inverse_test_without_cross_term",
        path="uncertis/measurement/calibration/calibration.py",
        old="terms = (p * p, q * q, 2.0 * p * q * rho)",
        new="terms = (p * p, q * q, 0.0)",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the cancellation test leaves out the covariance of slope "
            "and intercept, so it never sees a cancellation"
        ),
    ),
    Mutant(
        name="adr0501_line_inverse_test_cross_term_sign",
        path="uncertis/measurement/calibration/calibration.py",
        old="terms = (p * p, q * q, 2.0 * p * q * rho)",
        new="terms = (p * p, q * q, -2.0 * p * q * rho)",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the cancellation test takes the covariance of slope and "
            "intercept with the wrong sign and answers a call that "
            "cancels"
        ),
    ),
    Mutant(
        name="adr0501_line_inverse_test_cross_term_once",
        path="uncertis/measurement/calibration/calibration.py",
        old="terms = (p * p, q * q, 2.0 * p * q * rho)",
        new="terms = (p * p, q * q, p * q * rho)",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the cancellation test counts the covariance of slope and "
            "intercept once instead of twice and answers a call that "
            "cancels"
        ),
    ),
    Mutant(
        name="adr0501_line_inverse_scaled_by_slope_part_alone",
        path="uncertis/measurement/calibration/calibration.py",
        old="    largest = max(abs(slope_part), abs(intercept_part))\n",
        new="    largest = abs(slope_part)\n",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "an indication next to the intercept is refused because the "
            "contributions are divided by the slope part alone and "
            "overflow"
        ),
    ),
    Mutant(
        name="adr0501_line_fit_method_does_not_use_centre",
        path="uncertis/measurement/calibration/calibration.py",
        old=(
            "            if (\n                self.centre is "
            "None\n                or self.centred_intercept is "
            "None\n                or self.centred_covariance is "
            "None\n            ):\n                raise\n"
        ),
        new="            raise\n",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the inverse prediction of a fitted line is refused for "
            "reference values far from zero although the fit holds the "
            "centred description"
        ),
    ),
    Mutant(
        name="adr0501_line_fit_method_centre_not_passed",
        path="uncertis/measurement/calibration/calibration.py",
        old="            centre=self.centre,\n",
        new="",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the inverse prediction of a fitted line far from zero "
            "returns the distance from the centre as the reference value"
        ),
    ),
    Mutant(
        name="adr0501_line_fit_method_covariance_at_zero",
        path="uncertis/measurement/calibration/calibration.py",
        old="            self.centred_covariance,\n            z,\n",
        new="            self.covariance,\n            z,\n",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the inverse prediction of a fitted line pairs the centred "
            "intercept with the covariance at zero"
        ),
    ),
    Mutant(
        name="adr0501_line_fit_method_intercept_at_zero",
        path="uncertis/measurement/calibration/calibration.py",
        old=(
            "            self.centred_intercept,\n            "
            "self.centred_covariance,\n"
        ),
        new=("            self.intercept,\n            self.centred_covariance,\n"),
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the inverse prediction of a fitted line pairs the centred "
            "covariance with the intercept at zero"
        ),
    ),
    Mutant(
        name="adr0501_line_fit_method_missing_covariance_unnamed",
        path="uncertis/measurement/calibration/calibration.py",
        old=(
            "        if self.covariance is None:\n            raise "
            'ValueError("the fit gives no covariance; use ols_line or '
            'york_line")\n        try:\n'
        ),
        new="        try:\n",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "a fit without a covariance fails with an unrelated type "
            "error instead of the message that the fit gives no "
            "covariance"
        ),
    ),
    Mutant(
        name="adr0501_line_fit_method_monte_carlo_dropped",
        path="uncertis/measurement/calibration/calibration.py",
        old=(
            "            centre=self.centre,\n            "
            "monte_carlo_draws=monte_carlo_draws,\n"
        ),
        new="            centre=self.centre,\n",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the Monte Carlo check is silently left out when the inverse "
            "prediction is taken about the centre"
        ),
    ),
    Mutant(
        name="adr0501_line_fit_method_seed_dropped",
        path="uncertis/measurement/calibration/calibration.py",
        old=(
            "            "
            "monte_carlo_draws=monte_carlo_draws,\n            "
            "seed=seed,\n        )\n\n"
        ),
        new=(
            "            monte_carlo_draws=monte_carlo_draws,\n        "
            ")\n\n"
        ),
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the seed is not passed on when the inverse prediction is "
            "taken about the centre, so a seeded call is refused"
        ),
    ),
    Mutant(
        name="adr0501_line_fit_method_hides_invalid_covariance",
        path="uncertis/measurement/calibration/calibration.py",
        old="        except _CoefficientCancellation:\n",
        new="        except ValueError:\n",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "a fit whose covariance at zero is not a covariance is "
            "answered from the centred fields instead of being refused"
        ),
    ),
    Mutant(
        name="adr0501_line_fit_method_missing_centre_unnamed",
        path="uncertis/measurement/calibration/calibration.py",
        old=(
            "                self.centre is None\n                or "
            "self.centred_intercept is None\n"
        ),
        new=(
            "                False\n                or self.centred_intercept is None\n"
        ),
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "a fit without centred fields far from zero fails with an "
            "unrelated type error instead of the refusal that names the "
            "cancellation"
        ),
    ),
    Mutant(
        name="adr0501_line_inverse_refusal_not_recognised",
        path="uncertis/measurement/calibration/calibration.py",
        old="            raise _CoefficientCancellation(\n",
        new="            raise ValueError(\n",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the inverse prediction of a fitted line is refused for "
            "reference values far from zero because the cancellation is "
            "not told apart from other refusals"
        ),
    ),
    Mutant(
        name="adr0501_holdout_check_coefficients_at_zero",
        path="uncertis/measurement/calibration/holdout.py",
        old=("    pred = fit.inverse_prediction(mean, uz / math.sqrt(len(values)))\n"),
        new=(
            "    from uncertis.measurement.calibration.calibration "
            "import inverse_prediction\n\n    pred = "
            "inverse_prediction(\n        fit.slope, fit.intercept, "
            "fit.covariance, mean, uz / math.sqrt(len(values))\n    )\n"
        ),
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the held-out check is refused for reference values far from "
            "zero because it inverts with the coefficients at zero"
        ),
    ),
    Mutant(
        name="adr0501_line_fit_method_missing_intercept_unnamed",
        path="uncertis/measurement/calibration/calibration.py",
        old="                or self.centred_intercept is None\n",
        new="                or False\n",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "a fit without a centred intercept far from zero fails with "
            "an unrelated type error instead of the refusal that names "
            "the cancellation"
        ),
    ),
    Mutant(
        name="adr0501_line_fit_method_missing_covariance_field",
        path="uncertis/measurement/calibration/calibration.py",
        old="                or self.centred_covariance is None\n",
        new="                or False\n",
        tests=("test_assurance_guard_line_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "a fit without a centred covariance far from zero fails with "
            "an unrelated type error instead of the refusal that names "
            "the cancellation"
        ),
    ),
    Mutant(
        name="adr0501_quadratic_inverse_start_at_zero",
        path="uncertis/measurement/calibration/calibration_gain_quadratic.py",
        old=("x = _centre_start(model, (0.0,) * q if centred else fit.centre, y0, w)"),
        new="x = _centre_start(model, (), y0, w)",
        tests=("test_assurance_guard_quadratic_gain_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the inverse prediction of the quadratic gain model starts "
            "at the tangent at zero and returns the root outside the "
            "range of the references for references that do not lie "
            "around zero"
        ),
    ),
    Mutant(
        name="adr0501_quadratic_inverse_centre_not_added_back",
        path="uncertis/measurement/calibration/calibration_gain_quadratic.py",
        old=("        x = tuple(a + b for a, b in zip(x, shift, strict=True))"),
        new="        pass",
        tests=("test_assurance_guard_quadratic_gain_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the inverse prediction of the quadratic gain model returns "
            "the distance from the centre instead of the reference value"
        ),
    ),
    Mutant(
        name="adr0501_quadratic_inverse_covariance_at_zero",
        path="uncertis/measurement/calibration/calibration_gain_quadratic.py",
        old=("cov_theta = matmul(matmul(pjac, model.covariance), transpose(pjac))"),
        new=("cov_theta = matmul(matmul(pjac, fit.covariance), transpose(pjac))"),
        tests=("test_assurance_guard_quadratic_gain_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the covariance of the estimate is formed from the "
            "coefficient covariance about zero, which cancels for "
            "references far from zero"
        ),
    ),
    Mutant(
        name="adr0501_quadratic_centred_coefficients_not_scaled",
        path="uncertis/measurement/calibration/calibration_gain_quadratic.py",
        old=(
            "coef = tuple(tuple(c[t] / factor[t] for t in range(width)) "
            "for c in coef_ref)"
        ),
        new=("coef = tuple(tuple(c[t] for t in range(width)) for c in coef_ref)"),
        tests=("test_assurance_guard_quadratic_gain_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the centred model of the quadratic gain fit holds the "
            "coefficients of the scaled frame, so it is a different "
            "model unless the half-range is one"
        ),
    ),
    Mutant(
        name="adr0501_quadratic_centred_design_inverse_not_scaled",
        path="uncertis/measurement/calibration/calibration_gain_quadratic.py",
        old=("tuple(c_ref[a][b] / (factor[a] * factor[b]) for b in range(width))"),
        new="tuple(c_ref[a][b] for b in range(width))",
        tests=("test_assurance_guard_quadratic_gain_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the centred covariance of the quadratic gain fit is that of "
            "the scaled frame, so the covariance of an estimate is wrong "
            "unless the half-range is one"
        ),
    ),
    Mutant(
        name="adr0501_quadratic_inverse_given_start_not_centred",
        path="uncertis/measurement/calibration/calibration_gain_quadratic.py",
        old="x = tuple(a - b for a, b in zip(given, shift, strict=True))",
        new="x = given",
        tests=("test_assurance_guard_quadratic_gain_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "a start given in the units of the references is taken as a "
            "distance from the centre, so the iteration starts far from "
            "the point that was asked for"
        ),
    ),
    Mutant(
        name="adr0501_quadratic_inverse_jacobian_at_centred_point",
        path="uncertis/measurement/calibration/calibration_gain_quadratic.py",
        old=(
            "phi = _features(tuple(a + b for a, b in zip(x, shift, "
            "strict=True)), fit.terms)"
        ),
        new="phi = _features(x, fit.terms)",
        tests=("test_assurance_guard_quadratic_gain_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the sensitivity to the coefficients about zero is evaluated "
            "at the distance from the centre instead of at the estimate"
        ),
    ),
    Mutant(
        name="adr0501_quadratic_inverse_start_step_reversed",
        path="uncertis/measurement/calibration/calibration_gain_quadratic.py",
        old=("return tuple(a + s for a, s in zip(centre, step, strict=True))"),
        new=("return tuple(a - s for a, s in zip(centre, step, strict=True))"),
        tests=("test_assurance_guard_quadratic_gain_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the starting step at the centre is taken in the wrong "
            "direction, so the iteration can reach the root on the other "
            "side of the references"
        ),
    ),
    Mutant(
        name="adr0501_quadratic_fit_centre_not_recorded",
        path="uncertis/measurement/calibration/calibration_gain_quadratic.py",
        old="        centre=centre,",
        new="        centre=(),",
        tests=("test_assurance_guard_quadratic_gain_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the quadratic gain fit does not record the centre of its "
            "references, so the inverse prediction falls back to the "
            "start at zero"
        ),
    ),
    Mutant(
        name="adr0501_quadratic_fit_centred_model_not_recorded",
        path="uncertis/measurement/calibration/calibration_gain_quadratic.py",
        old="        centred=centred,",
        new="        centred=None,",
        tests=("test_assurance_guard_quadratic_gain_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the quadratic gain fit does not record its model about the "
            "centre, so the inverse prediction far from zero cancels as "
            "before"
        ),
    ),
    Mutant(
        name="adr0501_quadratic_inverse_centred_model_unused",
        path="uncertis/measurement/calibration/calibration_gain_quadratic.py",
        old="    model = _centred_model(fit)",
        new="    model = fit",
        tests=("test_assurance_guard_quadratic_gain_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the inverse prediction of the quadratic gain model ignores "
            "the model about the centre and fails or is wrong far from "
            "zero"
        ),
    ),
    Mutant(
        name="adr0501_quadratic_centred_model_always_used",
        path="uncertis/measurement/calibration/calibration_gain_quadratic.py",
        old=(
            "    if fit.centred_source is None or held != "
            "fit.centred_source:\n        return fit\n    return model\n"
        ),
        new="    return model\n",
        tests=("test_assurance_guard_quadratic_gain_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "a quadratic gain fit whose coefficients were replaced is "
            "inverted with the coefficients it was built with"
        ),
    ),
    Mutant(
        name="adr0501_quadratic_replaced_covariance_ignored",
        path="uncertis/measurement/calibration/calibration_gain_quadratic.py",
        old=("    if fit.centred_source is None or held != fit.centred_source:\n"),
        new=(
            "    if fit.centred_source is None or held[:3] != fit.centred_source[:3]:\n"
        ),
        tests=("test_assurance_guard_quadratic_gain_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "a quadratic gain fit whose covariance was replaced is "
            "propagated with the covariance it was built with"
        ),
    ),
    Mutant(
        name="adr0501_quadratic_replaced_offset_ignored",
        path="uncertis/measurement/calibration/calibration_gain_quadratic.py",
        old=("    if fit.centred_source is None or held != fit.centred_source:\n"),
        new=(
            "    if fit.centred_source is None or held[:2] + held[3:] != "
            "(\n        fit.centred_source[:2] + "
            "fit.centred_source[3:]\n    ):\n"
        ),
        tests=("test_assurance_guard_quadratic_gain_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "a quadratic gain fit whose offset was replaced is inverted "
            "with the offset it was built with"
        ),
    ),
    Mutant(
        name="adr0501_quadratic_replaced_gain_ignored",
        path="uncertis/measurement/calibration/calibration_gain_quadratic.py",
        old=("    if fit.centred_source is None or held != fit.centred_source:\n"),
        new=(
            "    if fit.centred_source is None or held[1:] != fit.centred_source[1:]:\n"
        ),
        tests=("test_assurance_guard_quadratic_gain_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "a quadratic gain fit whose gain was replaced is inverted "
            "with the gain it was built with"
        ),
    ),
    Mutant(
        name="adr0501_quadratic_fit_source_not_recorded",
        path="uncertis/measurement/calibration/calibration_gain_quadratic.py",
        old="        centred_source=(gain, quadratic, offset, cov),\n",
        new="",
        tests=("test_assurance_guard_quadratic_gain_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the quadratic gain fit does not record what its centred "
            "model was built from, so the centred model is never used"
        ),
    ),
    Mutant(
        name="adr0501_quadratic_centred_model_without_source",
        path="uncertis/measurement/calibration/calibration_gain_quadratic.py",
        old=("    if fit.centred_source is None or held != fit.centred_source:\n"),
        new=("    if fit.centred_source is not None and held != fit.centred_source:\n"),
        tests=("test_assurance_guard_quadratic_gain_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "a centred model with no record of the coefficients it "
            "belongs to is used for a fit that holds other coefficients"
        ),
    ),
    Mutant(
        name="adr0501_campaign_rebuilt_fit_without_centre",
        path="uncertis/workflow/campaign.py",
        old='        data.get("centre"),\n',
        new="        None,\n",
        tests=("test_assurance_guard_campaign_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the line rebuilt from a calibrate event has no centre, so "
            "the inference of a campaign is refused for reference values "
            "far from zero"
        ),
    ),
    Mutant(
        name="adr0501_campaign_rebuilt_fit_intercept_at_zero",
        path="uncertis/workflow/campaign.py",
        old='        data.get("centred_intercept"),\n',
        new='        data.get("intercept"),\n',
        tests=("test_assurance_guard_campaign_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the line rebuilt from a calibrate event takes its intercept "
            "at zero as the value at the centre"
        ),
    ),
    Mutant(
        name="adr0501_campaign_rebuilt_fit_covariance_at_zero",
        path="uncertis/workflow/campaign.py",
        old='        matrix(data.get("centred_covariance")),\n',
        new='        matrix(data.get("covariance")),\n',
        tests=("test_assurance_guard_campaign_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the line rebuilt from a calibrate event takes the "
            "covariance at zero as the centred one, which cancels for "
            "reference values far from zero"
        ),
    ),
    Mutant(
        name="adr0501_campaign_old_record_needs_centre",
        path="uncertis/workflow/campaign.py",
        old='        data.get("centre"),\n',
        new='        data["centre"],\n',
        tests=("test_assurance_guard_campaign_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "a calibrate event written before the centre was stored cannot be read"
        ),
    ),
    Mutant(
        name="adr0501_campaign_old_record_needs_centred_intercept",
        path="uncertis/workflow/campaign.py",
        old='        data.get("centred_intercept"),\n',
        new='        data["centred_intercept"],\n',
        tests=("test_assurance_guard_campaign_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "a calibrate event written before the centred intercept was "
            "stored cannot be read"
        ),
    ),
    Mutant(
        name="adr0501_campaign_old_record_needs_centred_covariance",
        path="uncertis/workflow/campaign.py",
        old='        matrix(data.get("centred_covariance")),\n',
        new='        matrix(data["centred_covariance"]),\n',
        tests=("test_assurance_guard_campaign_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "a calibrate event written before the centred covariance was "
            "stored cannot be read"
        ),
    ),
    Mutant(
        name="adr0501_campaign_stored_fit_without_centre",
        path="uncertis/workflow/campaign.py",
        old='        "centre": fit.centre,\n',
        new='        "centre": None,\n',
        tests=("test_assurance_guard_campaign_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the calibrate event does not store the centre of the line, "
            "so a campaign cannot infer for reference values far from "
            "zero"
        ),
    ),
    Mutant(
        name="adr0501_campaign_stored_fit_intercept_at_zero",
        path="uncertis/workflow/campaign.py",
        old='        "centred_intercept": fit.centred_intercept,\n',
        new='        "centred_intercept": fit.intercept,\n',
        tests=("test_assurance_guard_campaign_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the calibrate event stores the intercept at zero as the "
            "value of the line at the centre"
        ),
    ),
    Mutant(
        name="adr0501_campaign_stored_fit_covariance_at_zero",
        path="uncertis/workflow/campaign.py",
        old="            else [list(r) for r in fit.centred_covariance]\n",
        new="            else [list(r) for r in fit.covariance]\n",
        tests=("test_assurance_guard_campaign_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the calibrate event stores the covariance at zero as the "
            "centred covariance"
        ),
    ),
    Mutant(
        name="adr0501_campaign_stored_fit_centred_covariance_lost",
        path="uncertis/workflow/campaign.py",
        old="            if fit.centred_covariance is None\n",
        new="            if fit.centred_covariance is not None\n",
        tests=("test_assurance_guard_campaign_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the calibrate event stores no centred covariance although the fit has one"
        ),
    ),
    Mutant(
        name="adr0501_campaign_inference_monte_carlo_dropped",
        path="uncertis/workflow/campaign.py",
        old=(
            "            found = "
            "fit.inverse_prediction(\n                "
            "indication,\n                u_indication,\n                "
            "monte_carlo_draws=monte_carlo_draws,\n"
        ),
        new=(
            "            found = "
            "fit.inverse_prediction(\n                "
            "indication,\n                u_indication,\n                "
            "monte_carlo_draws=0,\n"
        ),
        tests=("test_assurance_guard_campaign_inverse_origin",),
        origin="ADR-0501",
        meaning=("the Monte Carlo check of a campaign inference is silently left out"),
    ),
    Mutant(
        name="adr0501_campaign_inference_coefficients_at_zero",
        path="uncertis/workflow/campaign.py",
        old=(
            "            found = fit.inverse_prediction(\n                indication,\n"
        ),
        new=(
            "            found = StraightLineFit(fit.method, fit.slope, "
            "fit.intercept, fit.covariance, "
            "fit.standard_error_convention, fit.objective, "
            "fit.dof).inverse_prediction(\n                indication,\n"
        ),
        tests=("test_assurance_guard_campaign_inverse_origin",),
        origin="ADR-0501",
        meaning=(
            "the inference of a campaign uses the coefficients at zero "
            "only and is refused for reference values far from zero"
        ),
    ),
    # --- end of the numerical assurance block ---
    # --- structure-exploiting computation, stage A ---
    # --- structure-exploiting computation, stage A: sparse derivatives ---
    Mutant(
        name="structure_sparse_product_drops_a_dependency",
        path="uncertis/numerics/autodiff/sparse/detection.py",
        old=(
            "            self._primal_value * value, self._deps | deps, "
            "self._own() + parents\n"
        ),
        new=(
            "            self._primal_value * value, self._deps, "
            "self._own() + parents\n"
        ),
        tests=(
            "test_sparse_autodiff.DetectionTests.test_jacobian_patterns_equal_the_hand_patterns",
        ),
        origin="ADR-0560",
        meaning=(
            "a product keeps the inputs of its left factor only, so a "
            "structural nonzero is missing from the detected pattern"
        ),
    ),
    Mutant(
        name="structure_sparse_reverse_detection_follows_one_parent",
        path="uncertis/numerics/autodiff/sparse/detection.py",
        old="            for parent in parents[node]:\n",
        new="            for parent in parents[node][:1]:\n",
        tests=(
            "test_sparse_autodiff.DetectionTests.test_jacobian_patterns_equal_the_hand_patterns",
        ),
        origin="ADR-0560",
        meaning=(
            "the backward propagation of dependent outputs reaches the first "
            "argument of an operation only"
        ),
    ),
    Mutant(
        name="structure_sparse_product_is_not_coupled",
        path="uncertis/numerics/autodiff/sparse/detection.py",
        old=(
            "        self._trace.couple(self._deps, deps)\n"
            "        return self._result(\n"
            "            self._primal_value * value,"
        ),
        new=("        return self._result(\n            self._primal_value * value,"),
        tests=(
            "test_sparse_autodiff.DetectionTests.test_hessian_patterns_equal_the_hand_patterns",
            "test_sparse_autodiff.DetectionTests.test_hessian_coupling_rules",
        ),
        origin="ADR-0560",
        meaning=(
            "a product does not couple the inputs of its factors, so mixed "
            "second derivatives are missing from the Hessian pattern"
        ),
    ),
    Mutant(
        name="structure_sparse_coupling_is_one_sided",
        path="uncertis/numerics/autodiff/sparse/detection.py",
        old="                interactions[i] = interactions.get(i, 0) | first\n",
        new="                interactions[i] = interactions.get(i, 0)\n",
        tests=(
            "test_sparse_autodiff.DetectionTests.test_hessian_patterns_equal_the_hand_patterns",
            "test_sparse_autodiff.DetectionTests.test_hessian_coupling_rules",
        ),
        origin="ADR-0560",
        meaning=(
            "a coupled pair (i, j) is recorded without (j, i): the Hessian "
            "pattern loses its symmetric entries"
        ),
    ),
    Mutant(
        name="structure_sparse_column_coloring_ignores_a_row",
        path="uncertis/numerics/autodiff/sparse/coloring.py",
        old="        for i in columns[j]:\n            mask |= used[i]\n",
        new="        for i in columns[j][1:]:\n            mask |= used[i]\n",
        tests=("test_sparse_autodiff.ColoringTests.test_column_and_row_partitions",),
        origin="ADR-0560",
        meaning=(
            "the colors used in the first row of a column are not forbidden, "
            "so two columns with a common row can share a direction"
        ),
    ),
    Mutant(
        name="structure_sparse_star_coloring_misses_end_paths",
        path="uncertis/numerics/autodiff/sparse/coloring.py",
        old=(
            "                if x != vertex and colors[x] >= 0 and "
            "counts[x].get(colors[w], 0) >= 2:\n"
        ),
        new=(
            "                if x != vertex and colors[x] >= 0 and "
            "counts[x].get(colors[w], 0) >= 3:\n"
        ),
        tests=(
            "test_sparse_autodiff.ColoringTests.test_colorings_are_valid_for_every_order",
            "test_sparse_autodiff.ColoringTests.test_known_graphs",
        ),
        origin="ADR-0560",
        meaning=(
            "a path on four vertices that ends at the new vertex can get two "
            "colors: the coloring is proper but not a star coloring"
        ),
    ),
    Mutant(
        name="structure_sparse_acyclic_coloring_skips_the_cycle_search",
        path="uncertis/numerics/autodiff/sparse/coloring.py",
        old=(
            "        while color in by_color or any(\n"
            "            _closes_cycle(graph, colors, group, color) "
            "for group in repeated\n"
            "        ):\n"
        ),
        new="        while color in by_color:\n",
        tests=(
            "test_sparse_autodiff.ColoringTests.test_colorings_are_valid_for_every_order",
            "test_sparse_autodiff.ColoringTests.test_known_graphs",
        ),
        origin="ADR-0560",
        meaning=(
            "a color that closes a cycle with two colors is accepted: the "
            "coloring is proper but not acyclic"
        ),
    ),
    Mutant(
        name="structure_sparse_star_validator_accepts_proper_colorings",
        path="uncertis/numerics/autodiff/sparse/coloring.py",
        old="                    if x != v and x != a and colors[x] == colors[v]:\n",
        new="                    if x != v and x != a and colors[x] == colors[a]:\n",
        tests=(
            "test_sparse_autodiff.ColoringTests.test_validators_agree_with_brute_force_on_every_coloring",
        ),
        origin="ADR-0560",
        meaning=(
            "the validator compares the wrong pair of colors and accepts "
            "every proper coloring as a star coloring"
        ),
    ),
    Mutant(
        name="structure_sparse_seed_matrix_is_cumulative",
        path="uncertis/numerics/autodiff/sparse/compression.py",
        old=(
            "        rows.append(tuple(1.0 if c == color else 0.0 "
            "for c in range(width)))\n"
        ),
        new=(
            "        rows.append(tuple(1.0 if c <= color else 0.0 "
            "for c in range(width)))\n"
        ),
        tests=(
            "test_sparse_autodiff.RecoveryTests.test_seed_matrix_matches_the_definition",
        ),
        origin="ADR-0560",
        meaning=(
            "a column of color c is seeded in every direction up to c "
            "instead of in direction c alone"
        ),
    ),
    Mutant(
        name="structure_sparse_recovery_reads_the_first_column_color",
        path="uncertis/numerics/autodiff/sparse/compression.py",
        old=(
            "                data.append(float(forward_product[i]"
            "[plan.column_colors[j]]))\n"
        ),
        new=(
            "                data.append(float(forward_product[i]"
            "[plan.column_colors[row[0]]]))\n"
        ),
        tests=(
            "test_sparse_autodiff.RecoveryTests.test_jacobian_recovery_from_exact_products",
        ),
        origin="ADR-0560",
        meaning=(
            "every entry of a row is read from the compressed column of the "
            "first entry of that row"
        ),
    ),
    Mutant(
        name="structure_sparse_split_reads_the_wrong_product",
        path="uncertis/numerics/autodiff/sparse/compression.py",
        old="            return row in self._selected\n",
        new="            return row not in self._selected\n",
        tests=(
            "test_sparse_autodiff.RecoveryTests.test_jacobian_recovery_from_exact_products",
        ),
        origin="ADR-0560",
        meaning=(
            "in a split by rows the rows swept in reverse are read from the "
            "forward product and the others from the reverse product"
        ),
    ),
    Mutant(
        name="structure_sparse_direct_recovery_reads_a_sum",
        path="uncertis/numerics/autodiff/sparse/compression.py",
        old="            elif counts[i][colors[j]] == 1:\n",
        new="            elif counts[i][colors[j]] >= 1:\n",
        tests=(
            "test_sparse_autodiff.RecoveryTests.test_hessian_recovery_from_exact_products",
        ),
        origin="ADR-0560",
        meaning=(
            "an entry is read from a compressed column that holds the sum of "
            "several entries of its row"
        ),
    ),
    Mutant(
        name="structure_sparse_substitution_skips_the_subtraction",
        path="uncertis/numerics/autodiff/sparse/compression.py",
        old="        residual[other][back] -= value\n",
        new="        residual[other][back] -= 0.0\n",
        tests=(
            "test_sparse_autodiff.RecoveryTests.test_hessian_recovery_from_exact_products",
        ),
        origin="ADR-0560",
        meaning=(
            "a recovered entry is not removed from the compressed sum of its "
            "neighbour, so the next entry of the tree is wrong"
        ),
    ),
    Mutant(
        name="structure_sparse_hessian_lower_triangle_is_dropped",
        path="uncertis/numerics/autodiff/sparse/compression.py",
        old=(
            "        upper[(min(i, j), max(i, j))] "
            "for i, row in enumerate(pattern.rows) for j in row\n"
        ),
        new=(
            "        upper.get((i, j), 0.0) "
            "for i, row in enumerate(pattern.rows) for j in row\n"
        ),
        tests=(
            "test_sparse_autodiff.RecoveryTests.test_hessian_recovery_from_exact_products",
            "test_sparse_autodiff.SparseHessianTests.test_both_methods_reproduce_the_analytic_hessian",
        ),
        origin="ADR-0560",
        meaning=(
            "the entries below the diagonal of a recovered Hessian are stored as zeros"
        ),
    ),
    Mutant(
        name="structure_sparse_pattern_check_is_reversed",
        path="uncertis/numerics/autodiff/sparse/compression.py",
        old="    missing = detected.pattern.missing_from(pattern)\n",
        new="    missing = pattern.missing_from(detected.pattern)\n",
        tests=(
            "test_sparse_autodiff.SparseJacobianTests.test_supplied_pattern_is_checked",
        ),
        origin="ADR-0560",
        meaning=(
            "a supplied pattern that lacks a detected entry is accepted and "
            "one that contains more entries is refused"
        ),
    ),
    # --- structure-exploiting computation, stage A: truncated power series ---
    Mutant(
        name="structure_series_factorial_is_dropped",
        path="uncertis/numerics/differential_algebra/series.py",
        old="factor = math.prod(math.factorial(a) for a in exponents)",
        new="factor = 1",
        tests=(
            "test_differential_algebra.TestNormalisation.test_partial_derivatives_match_mpmath",
            "test_differential_algebra.TestNormalisation.test_partial_derivatives_carry_the_factorials",
        ),
        origin="ADR-0560",
        meaning=(
            "a partial derivative is returned as the Taylor coefficient: the "
            "factor alpha! between the two normalisations is missing"
        ),
    ),
    Mutant(
        name="structure_series_factorial_is_applied_twice",
        path="uncertis/numerics/differential_algebra/series.py",
        old="factor = math.prod(math.factorial(a) for a in exponents)",
        new="factor = math.prod(math.factorial(a) ** 2 for a in exponents)",
        tests=(
            "test_differential_algebra.TestNormalisation.test_partial_derivatives_match_mpmath",
            "test_differential_algebra.TestMomentsOfTaylorPolynomials.test_second_order_expansion_gives_the_delta_method",
        ),
        origin="ADR-0560",
        meaning=(
            "a partial derivative carries alpha! squared, which is wrong for "
            "every index with an exponent above one"
        ),
    ),
    Mutant(
        name="structure_series_tensor_factorial_is_dropped",
        path="uncertis/numerics/differential_algebra/series.py",
        old="tensor[key] = value * math.prod(math.factorial(a) for a in alpha)",
        new="tensor[key] = value",
        tests=(
            "test_differential_algebra.TestMixedDerivatives.test_derivative_tensor_matches_the_oracle_and_hand_values",
        ),
        origin="ADR-0560",
        meaning=(
            "the derivative tensor holds Taylor coefficients where it says "
            "raw derivatives"
        ),
    ),
    Mutant(
        name="structure_series_directional_factorial_is_dropped",
        path="uncertis/numerics/differential_algebra/series.py",
        old="return total * math.factorial(order)",
        new="return total",
        tests=(
            "test_differential_algebra.TestMixedDerivatives.test_directional_derivatives",
        ),
        origin="ADR-0560",
        meaning=(
            "the directional derivative of order k is returned without its factor k!"
        ),
    ),
    Mutant(
        name="structure_series_product_skips_a_pair",
        path="uncertis/numerics/differential_algebra/series.py",
        old="cut = bisect_left(positions, len(row))\n            if boxed:",
        new="cut = bisect_left(positions, len(row)) - 1\n            if boxed:",
        tests=(
            "test_differential_algebra.TestExactRing.test_products",
            "test_differential_algebra.TestExactRing.test_powers_by_a_float_that_is_an_integer_or_a_fraction_without_denominator",
        ),
        origin="ADR-0560",
        meaning=(
            "the product leaves out the last pair of multi-indices that "
            "still lands inside the truncation"
        ),
    ),
    Mutant(
        name="structure_series_product_row_drops_the_top_degree",
        path="uncertis/numerics/differential_algebra/monomials.py",
        old="stop = self._offsets[self._order - self._degrees[position] + 1]",
        new="stop = self._offsets[self._order - self._degrees[position]]",
        tests=(
            "test_differential_algebra.TestMonomialBasis.test_product_rows_give_the_position_of_the_product",
        ),
        origin="ADR-0560",
        meaning=(
            "the table of products stops one degree early, so the terms of "
            "the highest retained degree of a product are missing"
        ),
    ),
    Mutant(
        name="structure_series_product_lands_on_another_monomial",
        path="uncertis/numerics/differential_algebra/monomials.py",
        old=(
            "lookup[tuple(map(int.__add__, alpha, exponents[j]))]\n"
            "                    for j in range(stop)"
        ),
        new=(
            "lookup[tuple(map(int.__add__, alpha, exponents[(j + 1) % stop]))]\n"
            "                    for j in range(stop)"
        ),
        tests=(
            "test_differential_algebra.TestMonomialBasis.test_product_rows_give_the_position_of_the_product",
            "test_differential_algebra.TestNormalisation.test_factorial_relation_against_the_oracle_for_every_index",
        ),
        origin="ADR-0560",
        meaning=(
            "the product of two monomials is stored at the position of "
            "another multi-index"
        ),
    ),
    Mutant(
        name="structure_series_quotient_skips_a_term",
        path="uncertis/numerics/differential_algebra/series.py",
        old=(
            "for t in range(1, cut):\n"
            "                k = row[positions[t]]\n"
            "                if k >= 0:\n"
            "                    remainder[k] -= q * values[t]"
        ),
        new=(
            "for t in range(1, cut - 1):\n"
            "                k = row[positions[t]]\n"
            "                if k >= 0:\n"
            "                    remainder[k] -= q * values[t]"
        ),
        tests=(
            "test_differential_algebra.TestExactRing.test_quotients",
            "test_differential_algebra.TestCalculus.test_integrate_equals_the_oracle_integral_and_keeps_the_order",
        ),
        origin="ADR-0560",
        meaning=(
            "the forward substitution of a quotient leaves one term of the "
            "divisor out of the remainder"
        ),
    ),
    Mutant(
        name="structure_series_derivative_keeps_the_order",
        path="uncertis/numerics/differential_algebra/series.py",
        old="target = monomial_basis(basis.dimension, basis.order - 1, caps)",
        new="target = monomial_basis(basis.dimension, basis.order, caps)",
        tests=(
            "test_differential_algebra.TestCalculus.test_mixed_partials_commute_and_match_the_oracle",
            "test_differential_algebra.TestCalculus.test_differentiate_equals_the_oracle_derivative_and_lowers_the_order",
        ),
        origin="ADR-0560",
        meaning=(
            "a derivative claims the order of the series it came from, so "
            "its top degree is reported as known and zero"
        ),
    ),
    Mutant(
        name="structure_series_truncation_keeps_one_degree_more",
        path="uncertis/numerics/differential_algebra/series.py",
        old="target = monomial_basis(self._basis.dimension, order, max_degrees)",
        new=(
            "target = monomial_basis(self._basis.dimension, order + 1, max_degrees)"
            " if order < self._basis.order"
            " else monomial_basis(self._basis.dimension, order, max_degrees)"
        ),
        tests=(
            "test_differential_algebra.TestTaylorMaps.test_truncation_of_a_map",
            "test_differential_algebra.TestEvaluationAndSubstitution.test_truncate_to_lower_orders_and_boxes",
        ),
        origin="ADR-0560",
        meaning="truncation to order q keeps the terms of degree q + 1",
    ),
    Mutant(
        name="structure_series_common_basis_takes_the_higher_order",
        path="uncertis/numerics/differential_algebra/monomials.py",
        old="order = min(self._order, other._order)",
        new="order = max(self._order, other._order)",
        tests=(
            "test_differential_algebra.TestEvaluationAndSubstitution.test_truncate_to_lower_orders_and_boxes",
            "test_differential_algebra.TestMonomialBasis.test_meet_lowered_equality_and_cache",
        ),
        origin="ADR-0560",
        meaning=(
            "two series of unequal order combine at the higher order, where "
            "one of them knows nothing"
        ),
    ),
    Mutant(
        name="structure_series_hessian_misses_the_mixed_term",
        path="uncertis/numerics/differential_algebra/series.py",
        old=("                alpha[i] += 1\n                alpha[j] += 1\n"),
        new="                alpha[i] += 2\n",
        tests=(
            "test_differential_algebra.TestMixedDerivatives.test_hessian_equals_hand_derivatives_and_is_symmetric",
            "test_differential_algebra.TestMixedDerivatives.test_mixed_derivatives_of_a_float_series_match_forward_autodiff",
        ),
        origin="ADR-0560",
        meaning=(
            "an off-diagonal entry of the Hessian reads a pure second "
            "derivative: the mixed derivatives are missing"
        ),
    ),
    Mutant(
        name="structure_series_derivative_factor_is_dropped",
        path="uncertis/numerics/differential_algebra/series.py",
        old="values.append(value * alpha[i])",
        new="values.append(value)",
        tests=(
            "test_differential_algebra.TestCalculus.test_mixed_partials_commute_and_match_the_oracle",
            "test_differential_algebra.TestCalculus.test_derivatives_of_a_polynomial_by_hand",
        ),
        origin="ADR-0560",
        meaning=(
            "termwise differentiation shifts the multi-index without "
            "multiplying by the exponent"
        ),
    ),
    Mutant(
        name="structure_map_composition_keeps_the_inner_constant",
        path="uncertis/numerics/differential_algebra/maps.py",
        old="arguments = [part._nilpotent() for part in inner.components]",
        new="arguments = [part for part in inner.components]",
        tests=(
            "test_differential_algebra.TestTaylorMaps.test_composition_of_plane_maps_equals_the_oracle",
        ),
        origin="ADR-0560",
        meaning=(
            "the outer map is evaluated at the inner map with its constant "
            "term, although it is already expanded around that point"
        ),
    ),
    Mutant(
        name="structure_map_composition_reverses_the_arguments",
        path="uncertis/numerics/differential_algebra/maps.py",
        old="arguments = [part._nilpotent() for part in inner.components]",
        new=("arguments = [part._nilpotent() for part in reversed(inner.components)]"),
        tests=(
            "test_differential_algebra.TestTaylorMaps.test_composition_is_associative",
            "test_differential_algebra.TestTaylorMaps.test_composition_through_space_equals_the_oracle",
        ),
        origin="ADR-0560",
        meaning=(
            "the components of the inner map are substituted for the "
            "variables of the outer map in reverse order"
        ),
    ),
    Mutant(
        name="structure_map_composition_takes_the_higher_order",
        path="uncertis/numerics/differential_algebra/maps.py",
        old="order = min(self.order, inner.order)",
        new="order = max(self.order, inner.order)",
        tests=(
            "test_differential_algebra.TestTaylorMaps.test_composition_order_is_the_lower_of_the_two",
        ),
        origin="ADR-0560",
        meaning=(
            "a composition claims the higher of the two orders, beyond what "
            "the lower-order map determines"
        ),
    ),
    Mutant(
        name="structure_map_jacobian_is_transposed",
        path="uncertis/numerics/differential_algebra/maps.py",
        old="return tuple(part.gradient() for part in self._components)",
        new=(
            "return tuple(\n"
            "            zip(*(part.gradient() for part in self._components), "
            "strict=True)\n"
            "        )"
        ),
        tests=(
            "test_differential_algebra.TestTaylorMaps.test_jacobian_and_derivative_tensors_are_raw_derivatives",
            "test_differential_algebra.TestTaylorMaps.test_float_jacobian_and_hessian_match_forward_autodiff",
        ),
        origin="ADR-0560",
        meaning="the Jacobian of a map is returned with rows and columns exchanged",
    ),
    # --- structure-exploiting computation, stage B: flow maps and moments ---
    Mutant(
        name="structure_flow_heun_weight",
        path="uncertis/numerics/differential_algebra/flow.py",
        old="y = [a + half * (k + q) for a, k, q in zip(y, k1, k2, strict=True)]",
        new="y = [a + h * (k + q) for a, k, q in zip(y, k1, k2, strict=True)]",
        tests=(
            "test_differential_algebra_flow.FlowOracleEqualityTests",
            "test_differential_algebra_flow.FlowConvergenceTests",
        ),
        origin="ADR-0561",
        meaning="Heun's step adds the full step times the sum of the two slopes",
    ),
    Mutant(
        name="structure_flow_rk4_weights",
        path="uncertis/numerics/differential_algebra/flow.py",
        old="a + sixth * (k + two * q + two * r + s)",
        new="a + sixth * (k + q + two * r + s)",
        tests=(
            "test_differential_algebra_flow.FlowOracleEqualityTests",
            "test_differential_algebra_flow.FlowConvergenceTests",
        ),
        origin="ADR-0561",
        meaning=(
            "the second stage of the Runge-Kutta step has weight 1/6 instead of "
            "1/3"
        ),
    ),
    Mutant(
        name="structure_flow_rk4_midpoint_time",
        path="uncertis/numerics/differential_algebra/flow.py",
        old="            middle = t + half\n",
        new="            middle = t\n",
        tests=(
            "test_differential_algebra_flow.FlowOracleEqualityTests",
            "test_differential_algebra_flow.FlowLinearClosedFormTests",
        ),
        origin="ADR-0561",
        meaning=(
            "the middle stages evaluate the right-hand side at the start of the "
            "step"
        ),
    ),
    Mutant(
        name="structure_flow_richardson_divisor",
        path="uncertis/numerics/differential_algebra/flow.py",
        old="    scale = float(2**q - 1)\n",
        new="    scale = float(2**q)\n",
        tests=(
            "test_differential_algebra_flow.FlowStepHalvingTests",
        ),
        origin="ADR-0561",
        meaning="the step-halving estimate divides by 2^q instead of 2^q - 1",
    ),
    Mutant(
        name="structure_flow_step_error_is_not_named",
        path="uncertis/numerics/differential_algebra/flow.py",
        old="raise _named_step(error, index, mesh[index - 1], mesh[index]) from error",
        new="raise",
        tests=(
            "test_differential_algebra_flow.FlowValidationTests",
        ),
        origin="ADR-0561",
        meaning="an arithmetic failure inside a step is raised without the step",
    ),
    Mutant(
        name="structure_flow_tensor_keeps_parameter_indices",
        path="uncertis/numerics/differential_algebra/flow.py",
        old="                if all(index < n for index in indices)\n",
        new="",
        tests=(
            "test_differential_algebra_flow.FlowDerivativeReadoutTests",
        ),
        origin="ADR-0561",
        meaning=(
            "the state transition tensor also returns the derivatives in the "
            "parameters"
        ),
    ),
    Mutant(
        name="structure_moments_stein_factor",
        path="uncertis/numerics/differential_algebra/moments.py",
        old="terms.append(matrix[first][j] * power * moments[inner])",
        new="terms.append(matrix[first][j] * moments[inner])",
        tests=(
            "test_differential_algebra_flow.GaussianMonomialMomentTests",
        ),
        origin="ADR-0561",
        meaning=(
            "the recursion of the Gaussian moments omits the exponent of the "
            "lowered variable"
        ),
    ),
    Mutant(
        name="structure_moments_covariance_keeps_the_mean",
        path="uncertis/numerics/differential_algebra/moments.py",
        old="entry = product - mean_k[i] * mean_k[j]",
        new="entry = product",
        tests=(
            "test_differential_algebra_flow.GaussianMomentsOfMapTests",
        ),
        origin="ADR-0561",
        meaning="the covariance of a polynomial map is its second moment",
    ),
    Mutant(
        name="structure_moments_asymmetric_covariance_accepted",
        path="uncertis/numerics/differential_algebra/moments.py",
        old="            if matrix[i][j] != matrix[j][i]:\n",
        new="            if False:\n",
        tests=(
            "test_differential_algebra_flow.GaussianMonomialMomentTests",
            "test_differential_algebra_flow.GaussianMomentsOfMapTests",
        ),
        origin="ADR-0561",
        meaning="a covariance that is not symmetric is used as given",
    ),
    # --- structure-exploiting computation, stage B: semiseparable, state-space GP ---
    Mutant(
        name="structure_semisep_matvec_skips_the_transition",
        path="uncertis/numerics/linalg/semiseparable.py",
        old="carry = _apply(self._transitions[index], carry, exact)",
        new="pass",
        tests=(
            "test_semiseparable.TestSemiseparableEntries",
        ),
        origin="ADR-0562",
        meaning="the forward sweep of the product does not apply the transition",
    ),
    Mutant(
        name="structure_semisep_weight_forgets_the_schur_term",
        path="uncertis/numerics/linalg/semiseparable.py",
        old="(v - s) / pivot for v, s in zip(self._right[index], image, strict=True)",
        new="v / pivot for v, s in zip(self._right[index], image, strict=True)",
        tests=(
            "test_semiseparable.TestSemiseparableFactorization",
        ),
        origin="ADR-0562",
        meaning="the generator of the factor is v / D instead of (v - S u) / D",
    ),
    Mutant(
        name="structure_semisep_update_drops_the_pivot",
        path="uncertis/numerics/linalg/semiseparable.py",
        old="[schur[p][q] + pivot * weight[p] * weight[q] for q in range(rank)]",
        new="[schur[p][q] + weight[p] * weight[q] for q in range(rank)]",
        tests=(
            "test_semiseparable.TestSemiseparableFactorization",
        ),
        origin="ADR-0562",
        meaning="the recursion matrix gains w w' instead of D w w'",
    ),
    Mutant(
        name="structure_semisep_rounding_residue_is_a_pivot",
        path="uncertis/numerics/linalg/semiseparable.py",
        old="                if abs(cast(float, pivot)) <= level:\n",
        new="                if False:\n",
        tests=(
            "test_semiseparable.TestSemiseparableNumericalSingularity",
        ),
        origin="ADR-0562",
        meaning=(
            "a pivot of rounding size is divided by, so a singular matrix is "
            "factored"
        ),
    ),
    Mutant(
        name="structure_semisep_forward_solve_skips_the_transition",
        path="uncertis/numerics/linalg/semiseparable.py",
        old="carry = _apply(self.transitions[index], carry, exact)",
        new="pass",
        tests=(
            "test_semiseparable.TestSemiseparableFactorization",
        ),
        origin="ADR-0562",
        meaning="the forward substitution does not apply the transition",
    ),
    Mutant(
        name="structure_semisep_condition_bound_inverted",
        path="uncertis/numerics/linalg/semiseparable.py",
        old="return float(max(self.pivots) / min(self.pivots))",
        new="return float(min(self.pivots) / max(self.pivots))",
        tests=(
            "test_semiseparable.TestSemiseparableFactorization",
            "test_semiseparable.TestSemiseparableConditioning",
        ),
        origin="ADR-0562",
        meaning="the lower bound of the condition number is its reciprocal",
    ),
    Mutant(
        name="structure_semisep_nonpositive_pivot_accepted",
        path="uncertis/numerics/linalg/semiseparable.py",
        old="            if require_positive_definite and not pivot > 0:\n",
        new="            if False:\n",
        tests=(
            "test_semiseparable.TestSemiseparableFactorization",
        ),
        origin="ADR-0562",
        meaning=(
            "an indefinite matrix is factored where positive definiteness is "
            "required"
        ),
    ),
    Mutant(
        name="structure_lti_noise_without_the_transpose",
        path="uncertis/numerics/linalg/lyapunov.py",
        old="product = _matmul(upper, transposed, use_exact)",
        new="product = _matmul(upper, transition, use_exact)",
        tests=(
            "test_semiseparable.TestDiscretization",
        ),
        origin="ADR-0562",
        meaning="the accumulated noise covariance is B A instead of B A'",
    ),
    Mutant(
        name="structure_lti_block_sign",
        path="uncertis/numerics/linalg/lyapunov.py",
        old="block[size + i][size + j] = -f[j][i] * h",
        new="block[size + i][size + j] = f[j][i] * h",
        tests=(
            "test_semiseparable.TestDiscretization",
        ),
        origin="ADR-0562",
        meaning="the lower block of the Van Loan matrix is F' instead of -F'",
    ),
    Mutant(
        name="structure_lti_one_squaring_short",
        path="uncertis/numerics/linalg/lyapunov.py",
        old="    for _ in range(squarings):\n",
        new="    for _ in range(max(0, squarings - 1)):\n",
        tests=(
            "test_semiseparable.TestMatrixExponential",
        ),
        origin="ADR-0562",
        meaning="the scaled exponential is squared one time too few",
    ),
    Mutant(
        name="structure_lti_indefinite_stationary_covariance_returned",
        path="uncertis/numerics/linalg/lyapunov.py",
        old="    if defect > 0:\n",
        new="    if False:\n",
        tests=(
            "test_semiseparable.TestLyapunov",
        ),
        origin="ADR-0562",
        meaning=(
            "a Lyapunov solution that is not positive semidefinite is returned "
            "as a covariance"
        ),
    ),
    Mutant(
        name="structure_ssgp_derivative_covariance_sign",
        path="uncertis/uq/surrogates/state_space_gp.py",
        old="sign = -1.0 if ((i - j) // 2) % 2 else 1.0",
        new="sign = 1.0",
        tests=(
            "test_state_space_gp.TestMaternKernel",
        ),
        origin="ADR-0562",
        meaning=(
            "the covariances of the derivatives of a Matern process all have "
            "one sign"
        ),
    ),
    Mutant(
        name="structure_ssgp_transition_without_decay",
        path="uncertis/uq/surrogates/state_space_gp.py",
        old="return [[decay * value for value in row] for row in result]",
        new="return [[value for value in row] for row in result]",
        tests=(
            "test_state_space_gp.TestMaternKernel",
        ),
        origin="ADR-0562",
        meaning="the Matern transition omits the factor exp(-lambda d)",
    ),
    Mutant(
        name="structure_ssgp_product_covariance_order",
        path="uncertis/uq/surrogates/state_space_gp.py",
        old="stationary = _kron(stationary, part[1])",
        new="stationary = _kron(part[1], stationary)",
        tests=(
            "test_state_space_gp.TestCombinedKernels",
        ),
        origin="ADR-0562",
        meaning=(
            "the stationary covariance of a product kernel has its Kronecker "
            "factors exchanged"
        ),
    ),
    Mutant(
        name="structure_ssgp_prediction_forgets_the_prior",
        path="uncertis/uq/surrogates/state_space_gp.py",
        old="[p + m for p, m in zip(base, row, strict=True)]",
        new="[m for p, m in zip(base, row, strict=True)]",
        tests=(
            "test_state_space_gp.TestLogLikelihood",
        ),
        origin="ADR-0562",
        meaning=(
            "the predicted covariance is A (C - P) A' without the stationary "
            "covariance"
        ),
    ),
    Mutant(
        name="structure_ssgp_noiseless_repetition_reaches_the_filter",
        path="uncertis/uq/surrogates/state_space_gp.py",
        old=(
            '    if noise != 0.0:\n'
            '        return\n'
            '    previous: float | None = None\n'
        ),
        new=(
            '    if True:\n'
            '        return\n'
            '    previous: float | None = None\n'
        ),
        tests=(
            "test_state_space_gp.TestRefusals",
        ),
        origin="ADR-0562",
        meaning=(
            "two noiseless observations at one time are not refused before the "
            "recursion"
        ),
    ),
    Mutant(
        name="structure_ssgp_innovation_residue_accepted",
        path="uncertis/uq/surrogates/state_space_gp.py",
        old="            if check and not innovation_variance > level:\n",
        new="            if check and not innovation_variance > 0.0:\n",
        tests=(
            "test_state_space_gp.TestRefusals",
        ),
        origin="ADR-0562",
        meaning="an innovation variance of rounding size is divided by",
    ),
    Mutant(
        name="structure_ssgp_gain_transposed",
        path="uncertis/uq/surrogates/state_space_gp.py",
        old="gain = [[columns[i][k] for k in range(size)] for i in range(size)]",
        new="gain = [[columns[k][i] for k in range(size)] for i in range(size)]",
        tests=(
            "test_state_space_gp.TestPosterior",
        ),
        origin="ADR-0562",
        meaning="the smoother gain is transposed",
    ),
    Mutant(
        name="structure_ssgp_likelihood_constant",
        path="uncertis/uq/surrogates/state_space_gp.py",
        old=(
            '                _LOG_TWO_PI\n'
            '                + admath.log(innovation_variance)\n'
        ),
        new=(
            '                0.0\n'
            '                + admath.log(innovation_variance)\n'
        ),
        tests=(
            "test_state_space_gp.TestLogLikelihood",
        ),
        origin="ADR-0562",
        meaning="the filter likelihood omits n/2 log(2 pi)",
    ),
    Mutant(
        name="structure_ssgp_semiseparable_generator",
        path="uncertis/uq/surrogates/state_space_gp.py",
        old="right = [float(v) for v in _matvec(stationary, measurement)]",
        new="right = [float(v) for v in measurement]",
        tests=(
            "test_state_space_gp.TestSemiseparableCovariance",
        ),
        origin="ADR-0562",
        meaning="the right generator of the covariance matrix is h instead of P h",
    ),
    Mutant(
        name="structure_ssgp_infinite_smoothness",
        path="uncertis/uq/surrogates/state_space_gp.py",
        old="    if not math.isfinite(nu):\n",
        new="    if False:\n",
        tests=(
            "test_state_space_gp.TestMaternKernel",
        ),
        origin="ADR-0562",
        meaning=(
            "an infinite smoothness raises an overflow error instead of a value "
            "error"
        ),
    ),
    # --- structure-exploiting computation, stage B: sparse derivatives in solvers ---
    Mutant(
        name="structure_spd_pattern_never_detected_again",
        path="uncertis/numerics/optimize/sparse_derivatives.py",
        old="if self._pattern is None or self._value_dependent:",
        new="if self._pattern is None:",
        tests=(
            "test_sparse_derivative_solvers.JacobianProviderTests",
            "test_sparse_derivative_solvers.HessianProviderTests",
            "test_sparse_derivative_solvers.WeightedHessianProviderTests",
        ),
        count=3,
        origin="ADR-0563",
        meaning="the pattern of one branch is reused at a point on another branch",
    ),
    Mutant(
        name="structure_spd_cache_ignores_the_point",
        path="uncertis/numerics/optimize/sparse_derivatives.py",
        old="if self._key == point and self._last is not None:",
        new="if self._last is not None:",
        tests=(
            "test_sparse_derivative_solvers.JacobianProviderTests",
            "test_sparse_derivative_solvers.HessianProviderTests",
        ),
        count=2,
        origin="ADR-0563",
        meaning="a new point returns the matrix of the previous point",
    ),
    Mutant(
        name="structure_spd_vjp_is_the_forward_product",
        path="uncertis/numerics/optimize/sparse_derivatives.py",
        old="return tuple(matrix.rmatvec(vector))",
        new="return tuple(matrix.matvec(vector))",
        tests=(
            "test_sparse_derivative_solvers.JacobianProviderTests",
        ),
        origin="ADR-0563",
        meaning="the adjoint product is J w instead of J' w",
    ),
    Mutant(
        name="structure_spd_sweeps_of_the_last_jacobian",
        path="uncertis/numerics/optimize/sparse_derivatives.py",
        old="derivative_sweeps=provider.derivative_sweeps,",
        new="derivative_sweeps=final.forward_directions + final.reverse_sweeps,",
        tests=(
            "test_sparse_derivative_solvers.LeastSquaresTests",
        ),
        origin="ADR-0563",
        meaning="the result reports the sweeps of the last Jacobian as the total",
    ),
    Mutant(
        name="structure_spd_equality_block_takes_the_inequality",
        path="uncertis/numerics/optimize/sparse_derivatives.py",
        old='"equality", equality, point, linear_equality, method, order',
        new='"equality", inequality or equality, point, linear_equality, method, order',
        tests=(
            "test_sparse_derivative_solvers.InteriorPointProblemTests",
        ),
        origin="ADR-0563",
        meaning="the equality block is built from the inequality function",
    ),
    Mutant(
        name="structure_spd_supplied_pattern_unchecked",
        path="uncertis/numerics/optimize/sparse_derivatives.py",
        old='check="detect",',
        new='check="none",',
        tests=(
            "test_sparse_derivative_solvers.JacobianProviderTests",
            "test_sparse_derivative_solvers.HessianProviderTests",
        ),
        count=2,
        origin="ADR-0563",
        meaning="a supplied pattern that lacks an entry is used without the check",
    ),
    Mutant(
        name="structure_spd_affine_rows_get_a_hessian",
        path="uncertis/numerics/optimize/sparse_derivatives.py",
        old=(
            '        None\n'
            '        if linear\n'
            '        else SparseWeightedHessianProvider'
        ),
        new=(
            '        None\n'
            '        if False\n'
            '        else SparseWeightedHessianProvider'
        ),
        tests=(
            "test_sparse_derivative_solvers.InteriorPointProblemTests",
        ),
        origin="ADR-0563",
        meaning="rows declared affine still get a weighted Hessian provider",
    ),
    Mutant(
        name="structure_spd_residual_is_called_function",
        path="uncertis/numerics/optimize/sparse_derivatives.py",
        old=(
            '    if not callable(residual):\n'
            '        raise TypeError("residual must be callable")\n'
        ),
        new="",
        tests=(
            "test_sparse_derivative_solvers.ValidationTests",
        ),
        origin="ADR-0563",
        meaning=(
            "a residual that is not callable is reported under another argument "
            "name"
        ),
    ),
    # --- end of the structure-exploiting computation block ---
    Mutant(
        name="adr0510_root_of_unity_sign",
        path="uncertis/numerics/transforms/_roots.py",
        old="    return complex(cosine + 0.0, 0.0 - sine)\n",
        new="    return complex(cosine + 0.0, 0.0 + sine)\n",
        tests=("test_numerics_transforms.UnitRootTests",),
        origin="ADR-0510: twiddle-factor sign",
        meaning="the roots of unity are exp(+2 pi i j / N), the inverse sign",
    ),
    Mutant(
        name="adr0510_root_of_unity_odd_octant",
        path="uncertis/numerics/transforms/_roots.py",
        old="            cosine, sine = math.sin(angle), math.cos(angle)\n",
        new="            cosine, sine = math.cos(angle), math.sin(angle)\n",
        tests=("test_numerics_transforms.UnitRootTests",),
        origin="ADR-0510: twiddle-factor accuracy",
        meaning="the reflection of an odd octant is not applied",
    ),
    Mutant(
        name="adr0510_root_of_unity_index_not_reduced",
        path="uncertis/numerics/transforms/_roots.py",
        old="    octant, rest = divmod(8 * (index % order), order)\n",
        new="    octant, rest = divmod(8 * index, order)\n",
        tests=("test_numerics_transforms.UnitRootTests",),
        origin="ADR-0510: exact index reduction",
        meaning="an index beyond one turn is not reduced modulo the order",
    ),
    Mutant(
        name="adr0510_root_of_unity_quarter_turn",
        path="uncertis/numerics/transforms/_roots.py",
        old="        cosine, sine = -sine, cosine\n",
        new="        cosine, sine = sine, -cosine\n",
        tests=("test_numerics_transforms.UnitRootTests",),
        origin="ADR-0510: twiddle-factor sign",
        meaning="the second quarter turn rotates the wrong way",
    ),
    Mutant(
        name="adr0510_direct_sum_index_shifted",
        path="uncertis/numerics/transforms/_kernels.py",
        old="            index = [i % n for i in range(0, k * n, k)]\n",
        new="            index = [i % n for i in range(k, k * n + k, k)]\n",
        tests=("test_numerics_transforms.KernelTests",),
        origin="ADR-0510: off-by-one frequency index",
        meaning="the direct sum pairs sample n with the root of n + 1",
    ),
    Mutant(
        name="adr0510_direct_sum_real_path_plain_sum",
        path="uncertis/numerics/transforms/_kernels.py",
        old="                        math.fsum(map(mul, real, cos_row)),\n",
        new=(
            '                        __import__("functools").reduce(\n'
            "                            float.__add__, map(mul, real, cos_row), 0.0\n"
            "                        ),\n"
        ),
        tests=("test_numerics_transforms.ScaleTests",),
        origin="ADR-0510: stable summation of the reference",
        meaning=(
            "the reference sums a real signal with a running sum (not the "
            "built-in sum, which is compensated since Python 3.12)"
        ),
    ),
    Mutant(
        name="adr0510_direct_sum_zero_bin_plain_sum",
        path="uncertis/numerics/transforms/_kernels.py",
        old="                out.append(complex(math.fsum(real), math.fsum(imag)))\n",
        new=(
            '                _run = __import__("functools").reduce\n'
            "                out.append(\n"
            "                    complex(\n"
            "                        _run(float.__add__, real, 0.0),\n"
            "                        _run(float.__add__, imag, 0.0),\n"
            "                    )\n"
            "                )\n"
        ),
        tests=("test_numerics_transforms.ScaleTests",),
        origin="ADR-0510: stable summation of the reference",
        meaning="bin 0 of the reference is a running sum and loses a cancellation",
    ),
    Mutant(
        name="adr0510_radix_four_rotation_sign",
        path="uncertis/numerics/transforms/_kernels.py",
        old=(
            "    odd_diff = [(b - d) * _MINUS_I for b, d in "
            "zip(second, fourth, strict=True)]\n"
        ),
        new=(
            "    odd_diff = [(d - b) * _MINUS_I for b, d in "
            "zip(second, fourth, strict=True)]\n"
        ),
        tests=("test_numerics_transforms.KernelTests",),
        origin="ADR-0510: twiddle-factor sign",
        meaning="the radix-4 butterfly multiplies by +i instead of -i",
    ),
    Mutant(
        name="adr0510_odd_butterfly_mirror_output",
        path="uncertis/numerics/transforms/_kernels.py",
        old=(
            "        out[radix - q] = [u - v for u, v in "
            "zip(even, odd, strict=True)]\n"
        ),
        new=(
            "        out[radix - q] = [u + v for u, v in "
            "zip(even, odd, strict=True)]\n"
        ),
        tests=("test_numerics_transforms.KernelTests",),
        origin="ADR-0510: missing conjugation",
        meaning="output p - q of an odd butterfly repeats output q",
    ),
    Mutant(
        name="adr0510_odd_butterfly_row_index",
        path="uncertis/numerics/transforms/_kernels.py",
        old=(
            "    picked = [roots[(output * j) % radix] "
            "for j in range(1, radix // 2 + 1)]\n"
        ),
        new=(
            "    picked = [roots[(output + j) % radix] "
            "for j in range(1, radix // 2 + 1)]\n"
        ),
        tests=("test_numerics_transforms.KernelTests",),
        origin="ADR-0510: off-by-one frequency index",
        meaning="the butterfly of an odd prime takes the root q + j for q j",
    ),
    Mutant(
        name="adr0510_stage_twiddle_step",
        path="uncertis/numerics/transforms/_kernels.py",
        old=(
            "        self.twiddles = [unit_roots(block, span, step=r) "
            "for r in range(1, radix)]\n"
        ),
        new=(
            "        self.twiddles = [unit_roots(block, span, step=r + 1) "
            "for r in range(1, radix)]\n"
        ),
        tests=("test_numerics_transforms.KernelTests",),
        origin="ADR-0510: off-by-one frequency index",
        meaning="sub-transform r is twisted by the roots of r + 1",
    ),
    Mutant(
        name="adr0510_bluestein_short_convolution_accepted",
        path="uncertis/numerics/transforms/_kernels.py",
        old="        if size < 2 * length - 1:\n",
        new="        if size < length:\n",
        tests=("test_numerics_transforms.KernelTests",),
        origin="ADR-0510: convolution padding",
        meaning="a cyclic convolution shorter than 2 N - 1 is accepted and aliases",
    ),
    Mutant(
        name="adr0510_bluestein_chirp_not_conjugated",
        path="uncertis/numerics/transforms/_kernels.py",
        old="            wrapped[j] = value.conjugate()\n",
        new="            wrapped[j] = value\n",
        tests=("test_numerics_transforms.KernelTests",),
        origin="ADR-0510: missing conjugation",
        meaning="the convolution kernel is the chirp instead of its conjugate",
    ),
    Mutant(
        name="adr0510_bluestein_negative_lags_dropped",
        path="uncertis/numerics/transforms/_kernels.py",
        old="            wrapped[(size - j) % size] = value.conjugate()\n",
        new="            wrapped[(size - j) % size] = wrapped[(size - j) % size]\n",
        tests=("test_numerics_transforms.KernelTests",),
        origin="ADR-0510: convolution padding",
        meaning="the kernel has no entries at negative lags",
    ),
    Mutant(
        name="adr0510_bluestein_inverse_not_reversed",
        path="uncertis/numerics/transforms/_kernels.py",
        old="        convolution = [back[0]] + back[: size - n : -1]\n",
        new="        convolution = back[:n]\n",
        tests=("test_numerics_transforms.KernelTests",),
        origin="ADR-0510: missing conjugation",
        meaning="the inner inverse transform is read as a forward one",
    ),
    Mutant(
        name="adr0510_bluestein_inner_scale",
        path="uncertis/numerics/transforms/_kernels.py",
        old="        self._kernel = [value / size for value in inner.run(wrapped)]\n",
        new="        self._kernel = list(inner.run(wrapped))\n",
        tests=("test_numerics_transforms.KernelTests",),
        origin="ADR-0510: normalization",
        meaning="the inner inverse transform is not divided by its length",
    ),
    Mutant(
        name="adr0510_real_transform_nyquist_bin",
        path="uncertis/numerics/transforms/_kernels.py",
        old="        out.append(complex(zero.real - zero.imag, 0.0))\n",
        new="        out.append(complex(zero.real + zero.imag, 0.0))\n",
        tests=("test_numerics_transforms.RealTransformTests",),
        origin="ADR-0510: Nyquist handling",
        meaning="the Nyquist bin of an even real transform repeats bin 0",
    ),
    Mutant(
        name="adr0510_real_transform_odd_part_sign",
        path="uncertis/numerics/transforms/_kernels.py",
        old="        self._post = [complex(0.0, -0.5) * root for root in roots]\n",
        new="        self._post = [complex(0.0, 0.5) * root for root in roots]\n",
        tests=("test_numerics_transforms.RealTransformTests",),
        origin="ADR-0510: twiddle-factor sign",
        meaning="the transform of the odd samples enters with the wrong sign",
    ),
    Mutant(
        name="adr0510_real_inverse_odd_samples_sign",
        path="uncertis/numerics/transforms/_kernels.py",
        old="        out[1::2] = [-value.imag for value in transformed]\n",
        new="        out[1::2] = [value.imag for value in transformed]\n",
        tests=("test_numerics_transforms.RealTransformTests",),
        origin="ADR-0510: missing conjugation",
        meaning="the odd samples of an inverse real transform change sign",
    ),
    Mutant(
        name="adr0510_real_inverse_spectrum_not_conjugated",
        path="uncertis/numerics/transforms/_kernels.py",
        old="        conjugated = [value.conjugate() for value in spectrum[:half]]\n",
        new="        conjugated = list(spectrum[:half])\n",
        tests=("test_numerics_transforms.RealTransformTests",),
        origin="ADR-0510: missing conjugation",
        meaning="the inverse real transform packs the spectrum unconjugated",
    ),
    Mutant(
        name="adr0510_convolution_length_too_short",
        path="uncertis/numerics/transforms/planning.py",
        old="    minimum = max(2 * n - 1, 1)\n",
        new="    minimum = max(2 * n - 2, 1)\n",
        tests=("test_numerics_transforms.PlanTests",),
        origin="ADR-0510: convolution padding",
        meaning="the planner asks for a convolution of 2 N - 2 points",
    ),
    Mutant(
        name="adr0510_norm_factor_on_the_wrong_direction",
        path="uncertis/numerics/transforms/planning.py",
        old='    if (norm == "backward") == inverse:\n',
        new='    if (norm == "backward") != inverse:\n',
        tests=("test_numerics_transforms.NormalisationTests",),
        origin="ADR-0510: normalization",
        meaning="the factor 1 / N is applied to the forward default transform",
    ),
    Mutant(
        name="adr0510_norm_ortho_divides_by_n",
        path="uncertis/numerics/transforms/planning.py",
        old="        return math.sqrt(n)\n",
        new="        return float(n)\n",
        tests=("test_numerics_transforms.NormalisationTests",),
        origin="ADR-0510: normalization",
        meaning="the orthonormal convention divides by N instead of sqrt(N)",
    ),
    Mutant(
        name="adr0510_inverse_input_not_conjugated",
        path="uncertis/numerics/transforms/planning.py",
        old=(
            "        summed = self._kernel.run("
            "[value.conjugate() for value in data])\n"
        ),
        new="        summed = self._kernel.run(list(data))\n",
        tests=(
            "test_numerics_transforms.CoefficientTests.test_lengths_one_to_sixty",
        ),
        origin="ADR-0510: missing conjugation",
        meaning="the inverse transform returns the conjugate of the forward one",
    ),
    Mutant(
        name="adr0510_irfft_imaginary_mean_dropped",
        path="uncertis/numerics/transforms/planning.py",
        old="        if data[0].imag != 0.0:\n",
        new="        if False:\n",
        tests=("test_numerics_transforms.RealTransformTests",),
        origin="ADR-0510: misleading result",
        meaning="an imaginary bin 0 of a real spectrum is dropped without a word",
    ),
    Mutant(
        name="adr0510_irfft_imaginary_nyquist_dropped",
        path="uncertis/numerics/transforms/planning.py",
        old="        if n % 2 == 0 and data[-1].imag != 0.0:\n",
        new="        if False:\n",
        tests=("test_numerics_transforms.RealTransformTests",),
        origin="ADR-0510: Nyquist handling",
        meaning="an imaginary Nyquist bin of a real spectrum is dropped",
    ),
    Mutant(
        name="adr0510_overflow_returned_as_infinity",
        path="uncertis/numerics/transforms/planning.py",
        old=(
            "        raise OverflowError(\n"
            '            "a value of the transform exceeds the largest '
            'binary64 number"\n'
            "        ) from None\n"
        ),
        new="        return math.inf\n",
        tests=("test_numerics_transforms.ScaleTests",),
        origin="ADR-0510: false success",
        meaning="a coefficient beyond binary64 is returned as inf",
    ),
    Mutant(
        name="adr0510_extreme_input_not_rescaled",
        path="uncertis/numerics/transforms/planning.py",
        old=(
            "    if peak > 0.0 and (exponent + 2 * n.bit_length() + 4 > 1024 "
            "or exponent < -900):\n"
        ),
        new="    if False:\n",
        tests=("test_numerics_transforms.ScaleTests",),
        origin="ADR-0510: false success",
        meaning="input near the ends of the range is transformed unscaled",
    ),
    Mutant(
        name="adr0510_plan_ignores_repeats",
        path="uncertis/numerics/transforms/planning.py",
        old='    if method == "auto" and mixed <= each + once / repeats:\n',
        new='    if method == "auto" and mixed <= each:\n',
        tests=("test_numerics_transforms.PlanTests",),
        origin="ADR-0510: planner",
        meaning="the one-off cost of the chirp kernel is not counted",
    ),
    Mutant(
        name="adr0510_plan_cache_never_evicts",
        path="uncertis/numerics/transforms/planning.py",
        old=(
            "                len(self._plans) > self._max_plans "
            "or self._entries > self._max_entries\n"
        ),
        new="                False\n",
        tests=("test_numerics_transforms.PlanTests",),
        origin="ADR-0510: bounded caching",
        meaning="the plan cache grows without limit",
    ),
    Mutant(
        name="adr0510_plan_cache_keeps_oversized_plan",
        path="uncertis/numerics/transforms/planning.py",
        old="        if plan.table_entries > self._max_entries:\n",
        new="        if False:\n",
        tests=("test_numerics_transforms.PlanTests",),
        origin="ADR-0510: bounded caching",
        meaning="a plan larger than the bound empties the cache instead of passing",
    ),
    Mutant(
        name="adr0510_signal_auto_selector_takes_radix_two",
        path="uncertis/measurement/signal/signal.py",
        old='    return "radix2" if pow2 else "auto"\n',
        new='    return "radix2"\n',
        tests=("test_assurance_fourier_scale.SelectorMeaningTests",),
        origin="ADR-0510: compatibility of the selectors",
        meaning='"auto" asks for the radix-2 transform at any length',
    ),
    Mutant(
        name="adr0510_signal_fft_selector_message",
        path="uncertis/measurement/signal/signal.py",
        old='    if method == "fft" and not pow2:\n',
        new="    if False:\n",
        tests=("test_assurance_fourier_scale.SelectorMeaningTests",),
        origin="ADR-0510: compatibility of the selectors",
        meaning='the refusal of "fft" at another length changes its wording',
    ),
    Mutant(
        name="adr0510_signal_idft_refusal_renamed",
        path="uncertis/measurement/signal/signal.py",
        old='    data = _complex_samples(spectrum, "x")\n',
        new='    data = _complex_samples(spectrum, "spectrum")\n',
        tests=("test_assurance_fourier_scale.SelectorMeaningTests",),
        origin="ADR-0510: compatibility of the selectors",
        meaning="a refusal of idft changes its wording",
    ),
    Mutant(
        name="adr0510_signal_idft_takes_the_forward_transform",
        path="uncertis/measurement/signal/signal.py",
        old="    return _transforms.ifft(data, method=chosen)\n",
        new="    return _transforms.fft(data, method=chosen)\n",
        tests=("test_assurance_fourier_scale.SelectorMeaningTests",),
        origin="ADR-0510: compatibility of the wrappers",
        meaning="idft returns the forward sums, unscaled",
    ),
    Mutant(
        name="adr0511_wrap_free_length_ignores_the_overlap",
        path="uncertis/numerics/transforms/convolution.py",
        old="    return max(m, n, stop, m + n - 1 - start)\n",
        new="    return max(m, n)\n",
        tests=("test_numerics_convolution.LinearConvolutionTests",),
        origin="ADR-0511: zero-padding of a linear convolution",
        meaning="the circular length holds the longer sequence only, so "
        "the tail of the product wraps onto its head",
    ),
    Mutant(
        name="adr0511_same_mode_starts_one_index_late",
        path="uncertis/numerics/transforms/convolution.py",
        old="        start = (n - 1) // 2\n",
        new="        start = n // 2\n",
        tests=("test_numerics_convolution.LinearConvolutionTests",),
        origin="ADR-0511: output modes",
        meaning='"same" is centred one sample late for an even second length',
    ),
    Mutant(
        name="adr0511_valid_mode_drops_its_first_output",
        path="uncertis/numerics/transforms/convolution.py",
        old="    return min(m, n) - 1, max(m, n)\n",
        new="    return min(m, n), max(m, n)\n",
        tests=("test_numerics_convolution.LinearConvolutionTests",),
        origin="ADR-0511: output modes",
        meaning='"valid" starts one output after the first complete overlap',
    ),
    Mutant(
        name="adr0511_overlap_add_drops_the_tails",
        path="uncertis/numerics/transforms/convolution.py",
        old="        length = len(block) + n - 1\n",
        new="        length = len(block)\n",
        tests=("test_numerics_convolution.LinearConvolutionTests",),
        origin="ADR-0511: block convolution",
        meaning="the tail of each block product is not added to the next block",
    ),
    Mutant(
        name="adr0511_overlap_save_history_one_sample_long",
        path="uncertis/numerics/transforms/convolution.py",
        old="    padded = _zeros(n - 1, real) + a\n",
        new="    padded = _zeros(n, real) + a\n",
        tests=("test_numerics_convolution.LinearConvolutionTests",),
        origin="ADR-0511: block convolution",
        meaning="overlap-save keeps one sample of history too many, "
        "which delays the output by one",
    ),
    Mutant(
        name="adr0511_direct_sum_is_a_running_sum",
        path="uncertis/numerics/transforms/convolution.py",
        old="        total = math.fsum(map(mul, left, right))\n",
        new="        total = 0.0\n"
        "        for term in map(mul, left, right):\n"
        "            total += term\n",
        tests=("test_numerics_convolution.DynamicRangeTests",),
        origin="ADR-0511: accuracy of the direct sum",
        meaning="the products of an output are added one after another, "
        "so a small term next to a cancelling pair is lost",
    ),
    Mutant(
        name="adr0511_scale_of_the_second_sequence_not_restored",
        path="uncertis/numerics/transforms/convolution.py",
        old="    return _restore_all(values, real, shift_a + shift_b)\n",
        new="    return _restore_all(values, real, shift_a)\n",
        tests=("test_numerics_convolution.ScaleTests",),
        origin="ADR-0511: rescaling by powers of two",
        meaning="the binary exponent removed from the second sequence is "
        "not put back",
    ),
    Mutant(
        name="adr0511_no_rescaling_before_a_transform",
        path="uncertis/numerics/transforms/convolution.py",
        old="_SAFE_EXPONENT = 256\n",
        new="_SAFE_EXPONENT = 4096\n",
        tests=("test_numerics_convolution.ScaleTests",),
        origin="ADR-0511: rescaling by powers of two",
        meaning="sequences near the edges of the range reach the transform "
        "unscaled and their products overflow or underflow inside it",
    ),
    Mutant(
        name="adr0511_circular_direct_sum_rotated",
        path="uncertis/numerics/transforms/convolution.py",
        old="        return [_dot(a, doubled[n - 1 - k : 2 * n - 1 - k]) "
        "for k in range(n)]\n",
        new="        return [_dot(a, doubled[n - k : 2 * n - k]) "
        "for k in range(n)]\n",
        tests=("test_numerics_convolution.CircularConvolutionTests",),
        origin="ADR-0511: circular convolution",
        meaning="the direct circular sum is rotated by one index",
    ),
    Mutant(
        name="adr0511_complex_product_keeps_the_sign_of_the_imaginary_parts",
        path="uncertis/numerics/transforms/convolution.py",
        old="    a_minus = [-value for value in a_imag]\n",
        new="    a_minus = list(a_imag)\n",
        count=2,
        tests=(
            "test_numerics_convolution.LinearConvolutionTests",
            "test_numerics_convolution.CircularConvolutionTests",
        ),
        origin="ADR-0511: complex sequences",
        meaning="the real part of a complex product adds the product of "
        "the imaginary parts where it must subtract it",
    ),
    Mutant(
        name="adr0511_correlation_lag_axis_reversed",
        path="uncertis/numerics/transforms/correlation.py",
        old="        return _direct_range(first, flipped, real, start, stop)\n",
        new="        return _direct_range(first, flipped, real, start, stop)[::-1]\n",
        tests=("test_numerics_correlation.CrossCorrelationTests",),
        origin="ADR-0511: lag convention",
        meaning="a positive lag is reported where the negative one belongs",
    ),
    Mutant(
        name="adr0511_correlation_second_record_not_conjugated",
        path="uncertis/numerics/transforms/correlation.py",
        old="[value.conjugate() for value in reversed(other)]",
        new="[value for value in reversed(other)]",
        tests=("test_numerics_correlation.CrossCorrelationTests",),
        origin="ADR-0511: complex records",
        meaning="the second record enters a correlation without its conjugate",
    ),
    Mutant(
        name="adr0511_correlation_padding_ignores_the_lags",
        path="uncertis/numerics/transforms/correlation.py",
        old="    size = _padded_length(_wrap_free_length(m, n, start, stop), real)\n",
        new="    size = _padded_length(max(m, n), real)\n",
        tests=("test_numerics_correlation.PaddingTests",),
        origin="ADR-0511: zero-padding of a correlation",
        meaning="the transform is as long as the record, so the largest "
        "lags receive the wrapped products of the smallest",
    ),
    Mutant(
        name="adr0511_biased_normalization_divides_by_n_minus_one",
        path="uncertis/numerics/transforms/correlation.py",
        old="        values = [value / m for value in values]\n",
        new="        values = [value / (m - 1) for value in values]\n",
        tests=(
            "test_numerics_correlation.NormalizationTests",
            "test_numerics_correlation.CovarianceTests",
        ),
        origin="ADR-0511: normalizations",
        meaning='"biased" divides by n - 1 instead of n',
    ),
    Mutant(
        name="adr0511_unbiased_normalization_ignores_the_lag",
        path="uncertis/numerics/transforms/correlation.py",
        old="value / (m - abs(k)) for value, k in",
        new="value / m for value, k in",
        tests=("test_numerics_correlation.NormalizationTests",),
        origin="ADR-0511: normalizations",
        meaning='"unbiased" divides by n at every lag',
    ),
    Mutant(
        name="adr0511_covariance_keeps_the_mean",
        path="uncertis/numerics/transforms/correlation.py",
        old="        scaled = [_centred(record, real) for record in scaled]\n",
        new="        scaled = list(scaled)\n",
        tests=("test_numerics_correlation.CovarianceTests",),
        origin="ADR-0511: covariance sequences",
        meaning="a covariance is computed without subtracting the sample means",
    ),
    Mutant(
        name="adr0511_missing_second_record_is_an_autocorrelation",
        path="uncertis/numerics/transforms/correlation.py",
        old="    if single:\n        second: _Samples | None = None\n",
        new="    if single or y is None:\n        second: _Samples | None = None\n",
        tests=("test_numerics_correlation.ValidationTests",),
        origin="ADR-0511: validation",
        meaning="a cross-correlation without its second record is answered "
        "on the lag axis of an autocorrelation instead of being refused",
    ),
    Mutant(
        name="adr0511_max_lag_one_beyond_the_record",
        path="uncertis/numerics/transforms/correlation.py",
        old="    if not 0 <= max_lag <= limit:\n",
        new="    if not 0 <= max_lag <= limit + 1:\n",
        tests=("test_numerics_correlation.ValidationTests",),
        origin="ADR-0511: validation",
        meaning="a lag with no overlapping samples is accepted",
    ),
    Mutant(
        name="adr0512_circulant_transpose_is_the_matrix",
        path="uncertis/numerics/transforms/circulant.py",
        old="        conjugated = [value.conjugate() for value in self._spectrum]\n",
        new="        conjugated = list(self._spectrum)\n",
        tests=("test_numerics_structured_operators.CirculantProductTests",),
        origin="ADR-0512: adjoint of a circulant operator",
        meaning="the transpose by transforms multiplies by the eigenvalues "
        "instead of their conjugates",
    ),
    Mutant(
        name="adr0512_circulant_direct_transpose_is_the_matrix",
        path="uncertis/numerics/transforms/circulant.py",
        old="        self._flipped = [column[0]] + column[:0:-1]\n",
        new="        self._flipped = list(column)\n",
        tests=("test_numerics_structured_operators.CirculantProductTests",),
        origin="ADR-0512: adjoint of a circulant operator",
        meaning="the direct transpose uses the first column unreversed",
    ),
    Mutant(
        name="adr0512_circulant_eigenvalue_tail_not_conjugated",
        path="uncertis/numerics/transforms/circulant.py",
        old="        tail = [value.conjugate() for value in "
        "half[(n - 1) // 2 : 0 : -1]]\n",
        new="        tail = list(half[(n - 1) // 2 : 0 : -1])\n",
        tests=("test_numerics_structured_operators.CirculantSpectrumTests",),
        origin="ADR-0512: eigenvalues of a circulant matrix",
        meaning="the upper half of the spectrum is mirrored without conjugation",
    ),
    Mutant(
        name="adr0512_singular_circulant_is_solved",
        path="uncertis/numerics/transforms/circulant.py",
        old="            if smallest <= margin:\n",
        new="            if smallest < 0.0:\n",
        tests=("test_numerics_structured_operators.CirculantSpectrumTests",),
        origin="ADR-0512: refusal of a singular system",
        meaning="an eigenvalue that is zero to working precision is inverted",
    ),
    Mutant(
        name="adr0512_tikhonov_parameter_not_squared",
        path="uncertis/numerics/transforms/circulant.py",
        old="        square = alpha * alpha\n",
        new="        square = alpha\n",
        tests=("test_numerics_structured_operators.CirculantSpectrumTests",),
        origin="ADR-0512: regularized solve",
        meaning="the filter divides by |lambda|^2 + alpha instead of "
        "|lambda|^2 + alpha^2",
    ),
    Mutant(
        name="adr0512_vanishing_regularization_is_accepted",
        path="uncertis/numerics/transforms/circulant.py",
        old="            if regularization > 0.0:\n",
        new="            if False:\n",
        tests=("test_numerics_structured_operators.CirculantSpectrumTests",),
        origin="ADR-0512: regularized solve",
        meaning="a regularization that underflows against the matrix is "
        "silently replaced by the exact solve",
    ),
    Mutant(
        name="adr0512_inverse_of_a_symmetric_circulant_not_symmetrized",
        path="uncertis/numerics/transforms/circulant.py",
        old="        if self.is_symmetric:\n"
        "            for j in range(1, (n + 1) // 2):\n",
        new="        if False:\n            for j in range(1, (n + 1) // 2):\n",
        tests=("test_numerics_structured_operators.CirculantSpectrumTests",),
        origin="ADR-0512: circulant preconditioners",
        meaning="the inverse of a symmetric circulant is symmetric up to "
        "rounding only",
    ),
    Mutant(
        name="adr0512_semidefinite_circulant_covariance_is_accepted",
        path="uncertis/numerics/transforms/circulant.py",
        old="        if not smallest > margin:\n",
        new="        if smallest < 0.0:\n",
        tests=("test_numerics_structured_operators.CirculantCovarianceTests",),
        origin="ADR-0512: positive definiteness",
        meaning="a covariance with a zero eigenvalue passes the check",
    ),
    Mutant(
        name="adr0512_asymmetric_circulant_covariance_is_accepted",
        path="uncertis/numerics/transforms/circulant.py",
        old="        if not _is_symmetric(column):\n",
        new="        if False:\n",
        tests=("test_numerics_structured_operators.CirculantCovarianceTests",),
        origin="ADR-0512: positive definiteness",
        meaning="a first column that is not symmetric is taken as a covariance",
    ),
    Mutant(
        name="adr0512_log_determinant_counts_paired_eigenvalues_once",
        path="uncertis/numerics/transforms/circulant.py",
        old="        total = math.fsum(logs) + math.fsum(doubled)\n",
        new="        total = math.fsum(logs)\n",
        tests=("test_numerics_structured_operators.CirculantCovarianceTests",),
        origin="ADR-0512: log-determinant",
        meaning="the eigenvalues that occur twice are counted once",
    ),
    Mutant(
        name="adr0512_log_determinant_scale_not_times_the_order",
        path="uncertis/numerics/transforms/circulant.py",
        old="        return total + n * self._shift * math.log(2.0)\n",
        new="        return total + self._shift * math.log(2.0)\n",
        tests=("test_numerics_structured_operators.CirculantCovarianceTests",),
        origin="ADR-0512: log-determinant",
        meaning="the binary exponent of the covariance enters the "
        "log-determinant once instead of n times",
    ),
    Mutant(
        name="adr0512_square_root_of_an_odd_exponent",
        path="uncertis/numerics/transforms/circulant.py",
        old="        return [value * root_two for value in self._root], "
        "(self._shift - 1) // 2\n",
        new="        return self._root, (self._shift - 1) // 2\n",
        tests=("test_numerics_structured_operators.CirculantCovarianceTests",),
        origin="ADR-0512: covariance factor",
        meaning="the factor of a covariance with an odd binary exponent "
        "loses a factor of the square root of two",
    ),
    Mutant(
        name="adr0512_toeplitz_product_one_row_late",
        path="uncertis/numerics/transforms/toeplitz.py",
        old="        return self._transformed(vector, False)"
        "[columns - 1 : rows + columns - 1]\n",
        new="        return self._transformed(vector, False)"
        "[columns : rows + columns]\n",
        tests=("test_numerics_structured_operators.ToeplitzProductTests",),
        origin="ADR-0512: Toeplitz product by embedding",
        meaning="the rows of the product are read one place late in the "
        "circular convolution",
    ),
    Mutant(
        name="adr0512_toeplitz_transpose_reads_the_head",
        path="uncertis/numerics/transforms/toeplitz.py",
        old="        return values[-(columns - 1) :] + values[:1]\n",
        new="        return values[:columns]\n",
        tests=("test_numerics_structured_operators.ToeplitzProductTests",),
        origin="ADR-0512: adjoint of a Toeplitz operator",
        meaning="the transpose reads the head of the circular correlation "
        "instead of its wrapped tail",
    ),
    Mutant(
        name="adr0512_toeplitz_transpose_not_conjugated",
        path="uncertis/numerics/transforms/toeplitz.py",
        old="        if conjugate:\n",
        new="        if False:\n",
        tests=("test_numerics_structured_operators.ToeplitzProductTests",),
        origin="ADR-0512: adjoint of a Toeplitz operator",
        meaning="the transpose multiplies by the spectrum of the generating "
        "sequence instead of its conjugate",
    ),
    Mutant(
        name="adr0512_toeplitz_embedding_too_short",
        path="uncertis/numerics/transforms/toeplitz.py",
        old="        size = _padded_length(rows + columns - 1, True)\n",
        new="        size = _padded_length(max(rows, columns), True)\n",
        tests=("test_numerics_structured_operators.ToeplitzProductTests",),
        origin="ADR-0512: Toeplitz product by embedding",
        meaning="the circulant embedding is as long as the matrix, so "
        "the two triangles alias",
    ),
    Mutant(
        name="adr0512_toeplitz_direct_transpose_is_the_matrix",
        path="uncertis/numerics/transforms/toeplitz.py",
        old="        self._reversed = generator[::-1]\n",
        new="        self._reversed = generator\n",
        tests=("test_numerics_structured_operators.ToeplitzProductTests",),
        origin="ADR-0512: adjoint of a Toeplitz operator",
        meaning="the direct transpose convolves with the generating "
        "sequence unreversed",
    ),
    Mutant(
        name="adr0512_strang_keeps_the_toeplitz_column",
        path="uncertis/numerics/transforms/toeplitz.py",
        old="[upper[n - j] for j in range(half + 1, n)]",
        new="[lower[j] for j in range(half + 1, n)]",
        tests=("test_numerics_structured_operators.CirculantApproximationTests",),
        origin="ADR-0512: circulant approximations",
        meaning="Strang's circulant takes the first column of the Toeplitz "
        "matrix whole, without wrapping the central diagonals",
    ),
    Mutant(
        name="adr0512_chan_weights_exchanged",
        path="uncertis/numerics/transforms/toeplitz.py",
        old="        ((n - j) / n) * lower[j] + (j / n) * upper[n - j] "
        "for j in range(1, n)\n",
        new="        (j / n) * lower[j] + ((n - j) / n) * upper[n - j] "
        "for j in range(1, n)\n",
        tests=("test_numerics_structured_operators.CirculantApproximationTests",),
        origin="ADR-0512: circulant approximations",
        meaning="T. Chan's weights of the two diagonals are exchanged",
    ),
    Mutant(
        name="adr0513_signal_auto_selector_stays_the_defining_sum",
        path="uncertis/measurement/signal/signal.py",
        old='    return "radix2" if pow2 else "auto"\n',
        new='    return "radix2" if pow2 else "direct"\n',
        tests=("test_assurance_fourier_consumers.AutoSelectorTests",),
        origin="ADR-0513: the signal selectors",
        meaning='"auto" is still the defining sum where the length is not '
        "a power of two",
    ),
    Mutant(
        name="adr0513_signal_power_of_two_leaves_the_radix_two_kernel",
        path="uncertis/measurement/signal/signal.py",
        old='    return "radix2" if pow2 else "auto"\n',
        new='    return "auto"\n',
        tests=("test_assurance_fourier_consumers.AutoSelectorTests",),
        origin="ADR-0513: the signal selectors",
        meaning="a power-of-two length no longer returns the bits of the "
        "radix-2 kernel",
    ),
    Mutant(
        name="adr0513_real_record_takes_the_complex_kernel",
        path="uncertis/measurement/signal/signal.py",
        old='    if chosen == "auto" and all(value.imag == 0.0 for value in data):\n',
        new="    if False:\n",
        tests=("test_assurance_fourier_consumers.AutoSelectorTests",),
        origin="ADR-0513: Hermitian symmetry of a real record",
        meaning="the spectrum of a real record is Hermitian to rounding only",
    ),
    Mutant(
        name="adr0513_mirrored_half_not_conjugated",
        path="uncertis/measurement/signal/signal.py",
        old="        return half + tuple(value.conjugate() for value in mirror)\n",
        new="        return half + tuple(mirror)\n",
        tests=("test_assurance_fourier_consumers.AutoSelectorTests",),
        origin="ADR-0513: Hermitian symmetry of a real record",
        meaning="the negative frequencies repeat the positive ones "
        "without conjugation",
    ),
    Mutant(
        name="adr0513_mirrored_half_repeats_the_nyquist_bin",
        path="uncertis/measurement/signal/signal.py",
        old="        mirror = half[(len(data) - 1) // 2 : 0 : -1]\n",
        new="        mirror = half[len(data) // 2 : 0 : -1]\n",
        tests=("test_assurance_fourier_consumers.AutoSelectorTests",),
        origin="ADR-0513: Hermitian symmetry of a real record",
        meaning="an even length gets its Nyquist bin twice",
    ),
    Mutant(
        name="adr0513_inverse_takes_equal_real_parts_as_hermitian",
        path="uncertis/measurement/signal/signal.py",
        old="        if spectrum[k] != spectrum[n - k].conjugate():\n",
        new="        if spectrum[k].real != spectrum[n - k].real:\n",
        tests=("test_assurance_fourier_consumers.AutoSelectorTests",),
        origin="ADR-0513: Hermitian symmetry of a real record",
        meaning="a spectrum that is not Hermitian is inverted by the real "
        "kernel, which drops its antisymmetric part",
    ),
    Mutant(
        name="adr0513_toeplitz_covariance_product_stays_the_direct_sum",
        path="uncertis/measurement/inference/structured_covariance.py",
        old="            self._operator = ToeplitzOperator(self._t)\n",
        new='            self._operator = ToeplitzOperator(self._t, method="direct")\n',
        tests=("test_assurance_fourier_consumers.ToeplitzProductTests",),
        origin="ADR-0513: product of a symmetric Toeplitz covariance",
        meaning="the product keeps its quadratic cost at every order",
    ),
    Mutant(
        name="cert_upper_forgets_tails",
        path="uncertis/uq/propagation/certified.py",
        old="upper=min(_up(math.fsum([*highs, certifier.outside])), 1.0)",
        new="upper=min(_up(math.fsum(highs)), 1.0)",
        tests=("test_certified_propagation",),
        origin="negative control of ADR-0627",
        meaning="the probability of the tails is missing in the upper bound",
    ),
    Mutant(
        name="cert_remainder_side",
        path="uncertis/uq/propagation/certified.py",
        old="        less = part.rest[1] + rise + slack\n",
        new="        less = part.rest[0] + rise + slack\n",
        tests=("test_certified_propagation",),
        origin="negative control of ADR-0627",
        meaning="the sure part uses the lower end of the interval of the model",
    ),
    Mutant(
        name="cert_interval_inputs_swapped",
        path="uncertis/uq/propagation/certified.py",
        old="part.lower, part.upper = worst[0], best[1]",
        new="part.lower, part.upper = best[0], worst[1]",
        tests=("test_certified_propagation",),
        origin="negative control of ADR-0627",
        meaning="interval inputs shrink the bounds instead of widening them",
    ),
    Mutant(
        name="cert_share_sign",
        path="uncertis/uq/propagation/certified.py",
        old="        sign = -1 if count % 2 else 1\n",
        new="        sign = 1\n",
        tests=("test_certified_propagation",),
        origin="negative control of ADR-0627",
        meaning="the corners of the cube are added without inclusion and exclusion",
    ),
    Mutant(
        name="cert_half_binomial_sign",
        path="uncertis/uq/propagation/certified.py",
        old="factor = math.comb(k, j) * e ** (k - j) * 2.0**-k",
        new="factor = math.comb(k, j) * 2.0**-k",
        tests=("test_certified_propagation",),
        origin="negative control of ADR-0627",
        meaning="the polynomial of the lower half is that of the upper half",
    ),
    Mutant(
        name="cert_density_bounds_swapped",
        path="uncertis/uq/propagation/certified.py",
        old="_down(light * sure), _down(mass_low",
        new="_down(heavy * sure), _down(mass_low",
        tests=("test_certified_propagation",),
        origin="negative control of ADR-0627",
        meaning="the lower bound uses the largest density",
    ),
    Mutant(
        name="cert_quantile_upper_side",
        path="uncertis/uq/propagation/certified.py",
        old="if (here.lower >= p) if upper else (here.upper >= p):",
        new="if (here.upper >= p) if upper else (here.upper >= p):",
        tests=("test_certified_propagation",),
        origin="negative control of ADR-0627",
        meaning="the upper quantile is accepted when it is only possible",
    ),
    Mutant(
        name="cert_mean_even_power",
        path="uncertis/uq/propagation/certified.py",
        old="term = term * Interval(0.0 if even else -1.0, 1.0)",
        new="term = term * Interval(0.0, 1.0)",
        tests=("test_certified_propagation",),
        origin="negative control of ADR-0627",
        meaning="an odd power of an interval input is taken for an even one",
    ),
    Mutant(
        name="dwr_estimate_sign",
        path="uncertis/numerics/pde/goal.py",
        old="shares[corner] -= at.weight * total\n    for label",
        new="shares[corner] += at.weight * total\n    for label",
        tests=("test_pde",),
        origin="negative control of ADR-0626",
        meaning="the estimate of the error has the wrong sign",
    ),
    Mutant(
        name="dwr_forgets_fixed_values",
        path="uncertis/numerics/pde/goal.py",
        old="                shares[a] += 0.5 * left[m * k + i] * missing\n",
        new="",
        tests=("test_pde",),
        origin="negative control of ADR-0626",
        meaning="half of the error of interpolated boundary values is missing",
    ),
    Mutant(
        name="pde_corner_flow_counted",
        path="uncertis/numerics/pde/goal.py",
        old="            weight = -at.weight * sum(map(mul, shares, line))\n",
        new="            weight = 0.0 * at.weight * sum(map(mul, shares, line))\n",
        tests=("test_pde",),
        origin="defect of the first version of ADR-0626",
        meaning="the flow through a side contains a part of the next one",
    ),
    Mutant(
        name="pde_gradient_forgets_fixed_values",
        path="uncertis/numerics/pde/goal.py",
        old="            turned[r] += left[i] * line[r]\n",
        new="            pass\n",
        tests=("test_pde",),
        origin="negative control of ADR-0626",
        meaning="fixed values that depend on a parameter have no derivative",
    ),
    Mutant(
        name="pde_inflow_sign",
        path="uncertis/numerics/pde/weak_form.py",
        old='return tuple(-v for v in self._listed(value, m, "boundary"))',
        new='return tuple(self._listed(value, m, "boundary"))',
        tests=("test_pde",),
        origin="negative control of ADR-0626",
        meaning="what enters through the boundary leaves",
    ),
    Mutant(
        name="mesh_closure_missing",
        path="uncertis/numerics/pde/mesh.py",
        old="            cut = self._closed(cut)\n",
        new="            pass\n",
        tests=("test_pde",),
        origin="negative control of ADR-0626",
        meaning="hanging points remain after a refinement",
    ),
    Mutant(
        name="cheb_derivative_factor",
        path="uncertis/numerics/approximation/chebyshev.py",
        old="found[k - 1] = found[k + 1] + 2.0 * k * self.coefficients[k]",
        new="found[k - 1] = found[k + 1] + k * self.coefficients[k]",
        tests=("test_approximation",),
        origin="negative control of ADR-0626",
        meaning="the recurrence of the derivative lacks a factor of two",
    ),
    Mutant(
        name="cheb_exclusion_reversed",
        path="uncertis/numerics/approximation/chebyshev.py",
        old="            if abs(c[0]) > rest + noise:\n",
        new="            if abs(c[0]) > 0.5 * rest + noise:\n",
        tests=("test_approximation",),
        origin="negative control of ADR-0626",
        meaning="parts are excluded without a proof that they have no root",
    ),
    Mutant(
        name="bvp_parameter_derivative",
        path="uncertis/numerics/approximation/boundary_value.py",
        old="line[n * points + j] = -part[n + j]",
        new="line[n * points + j] = part[n + j]",
        tests=("test_approximation",),
        origin="negative control of ADR-0626",
        meaning="the derivative by an unknown parameter has the wrong sign",
    ),
    Mutant(
        name="sde_stratonovich_factor",
        path="uncertis/dynamics/stochastic/process.py",
        old="given = _shifted(given, n, m, 0.5)",
        new="given = _shifted(given, n, m, 1.0)",
        tests=("test_stochastic_dynamics",),
        origin="negative control of ADR-0625",
        meaning="the correction between the two calculi is doubled",
    ),
    Mutant(
        name="sde_weak_second_curvature",
        path="uncertis/dynamics/stochastic/process.py",
        old="total = total + 0.5 * columns[j][k] * columns[j][r] * entry",
        new="total = total + columns[j][k] * columns[j][r] * entry",
        tests=("test_stochastic_dynamics",),
        origin="negative control of ADR-0625",
        meaning="the generator counts the curvature twice",
    ),
    Mutant(
        name="grid_drift_correction",
        path="uncertis/dynamics/stochastic/grid.py",
        old="return drift - float(slope.evaluate(x)[0]), float(spread.evaluate(x)[0])",
        new="return drift, float(spread.evaluate(x)[0])",
        tests=("test_stochastic_dynamics",),
        origin="negative control of ADR-0625",
        meaning="the drift that a varying diffusion causes is missing",
    ),
    Mutant(
        name="grid_absorbing_distance",
        path="uncertis/dynamics/stochastic/grid.py",
        old="center, k, to * h / 2, h)",
        new="center, k, to * h, h)",
        tests=("test_stochastic_dynamics",),
        origin="negative control of ADR-0625",
        meaning="an absorbing edge lies half a cell too far outside",
    ),
    Mutant(
        name="angle_growth_sign",
        path="uncertis/dynamics/stochastic/stability.py",
        old="float(seen(b, v, u)) ** 2 - float(seen(b, u, u)) ** 2",
        new="float(seen(b, v, u)) ** 2 + float(seen(b, u, u)) ** 2",
        tests=("test_stochastic_dynamics",),
        origin="negative control of ADR-0625",
        meaning="noise along the state makes a typical path grow",
    ),
    Mutant(
        name="jko_transport_weight",
        path="uncertis/dynamics/stochastic/gradient_flow.py",
        old="return total + moved / (2.0 * h), terms",
        new="return total + moved / h, terms",
        tests=("test_stochastic_dynamics",),
        origin="negative control of ADR-0625",
        meaning="the line search weighs the transport cost twice",
    ),
    Mutant(
        name="verified_sum_not_lowered",
        path="uncertis/numerics/verified/interval.py",
        old=(
            "    if a - a == 0.0 and b - b == 0.0:\n        return nextafter(s, "
            "-_INF)\n"
        ),
        new="    if a - a == 0.0 and b - b == 0.0:\n        return s\n",
        tests=("test_verified_interval.Arithmetic",),
        origin="negative control of ADR-0619",
        meaning="a sum is rounded to the nearest double instead of outward",
    ),
    Mutant(
        name="verified_affine_square_lost",
        path="uncertis/numerics/verified/affine.py",
        old="            + max(spread - 0.5 * shared, 0.0)\n",
        new="",
        tests=("test_verified_affine_taylor.AffineForms",),
        origin="negative control of ADR-0619",
        meaning="the quadratic part of an affine product has no error",
    ),
    Mutant(
        name="verified_model_tail_lost",
        path="uncertis/numerics/verified/taylor_model.py",
        old="        if len(far) > order + 1:\n",
        new="        if len(far) > order + 1 and order < 0:\n",
        tests=("test_verified_affine_taylor.TaylorModels",),
        origin="negative control of ADR-0619",
        meaning="the Taylor remainder of a function is missing",
    ),
    Mutant(
        name="verified_model_product_lost",
        path="uncertis/numerics/verified/taylor_model.py",
        old="                    beyond += u * sum(right[max(top - i + 1, 0) :])\n",
        new="                    beyond += 0.0 * sum(right)\n",
        tests=("test_verified_affine_taylor.TaylorModels",),
        origin="negative control of ADR-0619",
        meaning="products above the order are dropped without a bound",
    ),
    Mutant(
        name="verified_step_without_proof",
        path="uncertis/numerics/verified/ode.py",
        old=(
            "                if all(b < 0.999 * m for b, m in zip(bounds, margin, "
            "strict=True)):\n"
        ),
        new="                if bounds:\n",
        tests=("test_verified_ode.ValidatedFlow",),
        origin="negative control of ADR-0619",
        meaning="a step is taken although its box was not proved",
    ),
    Mutant(
        name="verified_steps_without_end",
        path="uncertis/numerics/verified/ode.py",
        old="        hopeless = proposed <= 1e-12 * float(self.elapsed)\n",
        new="        hopeless = False\n",
        tests=("test_verified_ode.ValidatedCrossing",),
        origin="defect of the first version of ADR-0619",
        meaning="steps shrink without end where the solutions become infinite",
    ),
    Mutant(
        name="verified_map_remainder_lost",
        path="uncertis/numerics/verified/ode.py",
        old="                model.remainder + power * last\n",
        new="                model.remainder\n",
        tests=("test_verified_ode.FlowMaps",),
        origin="negative control of ADR-0619",
        meaning="the remainder in time of a flow map is missing",
    ),
    Mutant(
        name="verified_durations_lost",
        path="uncertis/numerics/verified/ode.py",
        old="        elif length >= early.hi:\n",
        new="        elif early.hi < 0.0:\n",
        tests=("test_verified_ode.ValidatedFlow",),
        origin="negative control of ADR-0619",
        meaning="a step passes the first of an interval of durations",
    ),
    Mutant(
        name="verified_zero_without_proof",
        path="uncertis/numerics/verified/roots.py",
        old=(
            "        if all(a.interior_contains(b) for a, b in zip(larger, box, "
            "strict=True)):\n"
        ),
        new="        if box:\n",
        tests=("test_verified_systems.Zeros",),
        origin="negative control of ADR-0619",
        meaning="a zero is certified without the contraction",
    ),
    Mutant(
        name="verified_eigenvalue_radius_lost",
        path="uncertis/numerics/verified/matrix.py",
        old="        return (Interval(shift) - gamma * trace - radius).lo\n",
        new="        return (Interval(shift) - gamma * trace).lo\n",
        tests=("test_verified_systems.Eigenvalues",),
        origin="negative control of ADR-0619",
        meaning="the bound holds for the midpoints of the entries only",
    ),
    Mutant(
        name="verified_integral_remainder_lost",
        path="uncertis/numerics/verified/quadrature.py",
        old="    for k, c in enumerate([*inner[:order], *outer[order:]]):\n",
        new="    for k, c in enumerate(inner[:order]):\n",
        tests=("test_verified_systems.Integrals",),
        origin="negative control of ADR-0619",
        meaning="the remainder of the quadrature is missing",
    ),
    Mutant(
        name="verified_tube_without_disturbance",
        path="uncertis/numerics/verified/affine.py",
        old="        slack = _upward(curvature * extent + speed, 3)\n",
        new="        slack = _upward(curvature * extent, 3)\n",
        tests=("test_verified_affine_taylor.Zonotopes",),
        origin="negative control of ADR-0619",
        meaning="the disturbance during a step is missing in the tube",
    ),
    Mutant(
        name="dynamics_hopf_quadratic_factor",
        path="uncertis/dynamics/equilibria.py",
        old="        - 2.0 * _product(p, family.second(u, q, middle, units))\n",
        new="        - _product(p, family.second(u, q, middle, units))\n",
        tests=("test_dynamics_bifurcations.Equilibria",),
        origin="negative control of ADR-0620",
        meaning="the first Lyapunov coefficient has half of a quadratic term",
    ),
    Mutant(
        name="dynamics_other_curve_accepted",
        path="uncertis/dynamics/continuation.py",
        old="        if max(beside) > 1e-5 * size:\n",
        new="        if False:\n",
        tests=("test_dynamics_bifurcations.Curves",),
        origin="defect of the first version of ADR-0620",
        meaning="a step to another curve is taken for a branch point",
    ),
    Mutant(
        name="dynamics_close_events_lost",
        path="uncertis/dynamics/continuation.py",
        old=(
            "    if not 0.0 < sign * best.value <= min(sign * left.value, "
            "sign * right.value):\n"
        ),
        new="    if best.value:\n",
        tests=("test_dynamics_bifurcations.Curves",),
        origin="defect of the first version of ADR-0620",
        meaning="two events within one step cancel",
    ),
    Mutant(
        name="dynamics_branch_place_not_interpolated",
        path="uncertis/dynamics/continuation.py",
        old="    share = low.value / (low.value - high.value)\n",
        new="    share = 0.5\n",
        tests=("test_dynamics_bifurcations.Curves",),
        origin="negative control of ADR-0620",
        meaning="a branch point is only as accurate as the last interval",
    ),
    Mutant(
        name="dynamics_phase_condition_dropped",
        path="uncertis/dynamics/orbits.py",
        old=(
            "            v * (a - b) for v, a, b in zip(velocity, u, anchor, "
            "strict=False)\n"
        ),
        new=(
            "            v * (a + b) for v, a, b in zip(velocity, u, anchor, "
            "strict=False)\n"
        ),
        tests=("test_dynamics_orbits.Bifurcations",),
        origin="negative control of ADR-0620",
        meaning="the phase condition of a family has the wrong sign",
    ),
    Mutant(
        name="geometric_suzuki_exponent",
        path="uncertis/dynamics/geometric/hamiltonian.py",
        old="_SUZUKI: Final = 1.0 / (4.0 - 4.0 ** (1.0 / 3.0))",
        new="_SUZUKI: Final = 1.0 / (4.0 - 4.0 ** (1.0 / 5.0))",
        tests=("test_geometric_integration.SymplecticTests",),
        origin="negative control of ADR-0621",
        meaning="the composition of order four has the weights of order six",
    ),
    Mutant(
        name="geometric_magnus_commutator_sign",
        path="uncertis/dynamics/geometric/lie_groups.py",
        old="                (-math.sqrt(3.0) / 12.0 * h * h, _commutator(a, b)),\n",
        new="                (math.sqrt(3.0) / 12.0 * h * h, _commutator(a, b)),\n",
        tests=("test_geometric_integration.GroupTests",),
        origin="negative control of ADR-0621",
        meaning="the commutator of the Magnus step has the wrong sign",
    ),
    Mutant(
        name="geometric_group_correction_sign",
        path="uncertis/dynamics/geometric/lie_groups.py",
        old="            (-0.5 * sixth, _commutator(k1, k4)),\n",
        new="            (0.5 * sixth, _commutator(k1, k4)),\n",
        tests=("test_geometric_integration.GroupTests",),
        origin="negative control of ADR-0621",
        meaning="the correction of a Runge-Kutta step on a group has the wrong sign",
    ),
    Mutant(
        name="control_riccati_growth_sign",
        path="uncertis/dynamics/control/riccati.py",
        old="        g = even(plus(g, times(a, right)))\n",
        new="        g = even(plus(g, times(a, right), -1.0))\n",
        tests=("test_optimal_control.RiccatiTests",),
        origin="negative control of ADR-0622",
        meaning="one half of the doubling step is subtracted",
    ),
    Mutant(
        name="control_midpoint_slope_sign",
        path="uncertis/dynamics/control/direct.py",
        old="            0.5 * (a + b) + 0.125 * h * (c - d)\n",
        new="            0.5 * (a + b) - 0.125 * h * (c - d)\n",
        tests=("test_optimal_control.CollocationTests",),
        origin="negative control of ADR-0622",
        meaning="the midpoint of a collocation interval bends the wrong way",
    ),
    Mutant(
        name="control_short_steps_hidden",
        path="uncertis/dynamics/control/trajectory.py",
        old="            if (hidden and trial[2] - cost <= 1e-14 * size) or (\n",
        new=(
            "            if (expected <= 1e-13 * size and trial[2] - cost <= "
            "1e-14 * size) or (\n"
        ),
        tests=("test_optimal_control.TrajectoryTests",),
        origin="defect of the first version of ADR-0622",
        meaning="a step is accepted because it was cut until it does nothing",
    ),
    Mutant(
        name="moments_higher_ones_known",
        path="uncertis/numerics/optimize/polynomial/probability_bounds.py",
        old="        if sum(key) > 2 * order:\n",
        new="        if sum(key) > 2 * order + 1:\n",
        tests=("test_polynomial_optimization.ProbabilityTests",),
        origin="negative control of ADR-0623",
        meaning="a moment that nobody gave is used in the bound",
    ),
    Mutant(
        name="control_limit_not_moved",
        path="uncertis/dynamics/control/stochastic.py",
        old="    for _ in range(4):\n        outcome = solve_conic(",
        new="    for _ in range(1):\n        outcome = solve_conic(",
        tests=("test_optimal_control.DistributionTests",),
        origin="defect of the first version of ADR-0622",
        meaning="rounding errors refuse a plan whose control has no spread",
    ),
    Mutant(
        name="control_cost_error_ignored",
        path="uncertis/dynamics/control/direct.py",
        old="                    abs(running - parts_of_cost[k]) / spent,\n",
        new="                    0.0 * abs(running - parts_of_cost[k]) / spent,\n",
        tests=("test_optimal_control.CollocationTests",),
        origin="negative control of ADR-0622",
        meaning="the grid is not refined where only the cost is inaccurate",
    ),
    Mutant(
        name="control_upwind_swapped",
        path="uncertis/dynamics/control/dynamic_programming.py",
        old="    return half + max(drift, 0.0) / h, half + max(-drift, 0.0) / h\n",
        new="    return half + max(-drift, 0.0) / h, half + max(drift, 0.0) / h\n",
        tests=("test_optimal_control.DynamicProgrammingTests",),
        origin="negative control of ADR-0622",
        meaning="the drift carries the probability against its direction",
    ),
    Mutant(
        name="control_risk_doubled",
        path="uncertis/dynamics/control/stochastic.py",
        old="    return -NormalDist().inv_cdf(part)\n",
        new="    return -NormalDist().inv_cdf(2.0 * part)\n",
        tests=("test_optimal_control.DistributionTests",),
        origin="negative control of ADR-0622",
        meaning="every chance constraint may be violated twice as often",
    ),
    Mutant(
        name="conic_certificate_sign",
        path="uncertis/numerics/optimize/convex/conic.py",
        old="    scale = -1.0 / amount\n",
        new="    scale = 1.0 / amount\n",
        tests=("test_conic_programs.ConicProgramTests",),
        origin="negative control of ADR-0623",
        meaning="the certificate of an infeasible problem has the wrong sign",
    ),
    Mutant(
        name="sos_identity_not_checked",
        path="uncertis/numerics/optimize/polynomial/sums_of_squares.py",
        old="        return self.polynomial - self.bound == total and all(\n",
        new="        return total is not None and all(\n",
        tests=("test_polynomial_optimization.CertificateTests",),
        origin="negative control of ADR-0623",
        meaning="a certificate is accepted without its identity",
    ),
    Mutant(
        name="tensor_rounding_error_not_shared",
        path="uncertis/numerics/tensor/_sweeps.py",
        old=(
            "            left = max(0.0, left - loss)\n            "
            "spectra.append(scaled)\n"
        ),
        new="            left = 100.0 * left\n            spectra.append(scaled)\n",
        tests=("test_tensor_operators.TruncationTests",),
        origin="negative control of ADR-0624 and ADR-0629",
        meaning="the rounding of a train exceeds its tolerance",
    ),
    Mutant(
        name="tensor_rank_limit_is_silent",
        path="uncertis/numerics/tensor/train.py",
        old=(
            "        return self.tolerance is None or self.relative_error <= "
            "self.tolerance\n"
        ),
        new="        return True\n",
        tests=("test_tensor_operators.TruncationTests",),
        origin="negative control of ADR-0629",
        meaning="a rank limit breaks the tolerance without a word",
    ),
    Mutant(
        name="tensor_exchange_error_is_lost",
        path="uncertis/numerics/tensor/train.py",
        old="                error += math.sqrt(loss)\n",
        new="                error = math.sqrt(loss)\n",
        tests=("test_tensor_operators.TruncationTests",),
        origin="negative control of ADR-0629",
        meaning="only the last exchange of two indices counts in the error",
    ),
    Mutant(
        name="tensor_bound_of_the_norm_misses_a_term",
        path="uncertis/numerics/tensor/_norms.py",
        old=(
            "            math.fsum(s * line[b] for s, line in zip(state, sizes, "
            "strict=True))\n"
        ),
        new=(
            "            max(s * line[b] for s, line in zip(state, sizes, "
            "strict=True))\n"
        ),
        tests=("test_tensor_operators.MatrixTests",),
        origin="negative control of ADR-0629",
        meaning="the bound of the spectral norm takes one term of a sum",
    ),
    Mutant(
        name="tensor_convergence_is_assumed",
        path="uncertis/numerics/tensor/systems.py",
        old="        converged=rest <= tolerance,\n        iterations=len(history),\n",
        new="        converged=True,\n        iterations=len(history),\n",
        tests=("test_tensor_solvers.AlternatingTests",),
        origin="negative control of ADR-0629",
        meaning="a solution with too small ranks counts as converged",
    ),
    Mutant(
        name="tensor_exponential_sum_forgets_aliasing",
        path="uncertis/numerics/tensor/separable.py",
        old="        total += term\n",
        new="        total += 0.1 * term\n",
        tests=("test_tensor_solvers.SeparableTests",),
        origin="negative control of ADR-0629",
        meaning="the proved error of the reciprocal is too small",
    ),
    Mutant(
        name="tensor_certificate_rounds_down",
        path="uncertis/numerics/tensor/certified.py",
        old=(
            "    return _root(*_distance_squared(_Exact.of(first), _Exact.of(second)), "
            "True)\n"
        ),
        new=(
            "    return _root(*_distance_squared(_Exact.of(first), _Exact.of(second)), "
            "False)\n"
        ),
        tests=("test_tensor_solvers.CertificateTests",),
        origin="negative control of ADR-0629",
        meaning="a proved bound lies below the exact value",
    ),
    Mutant(
        name="tensor_sketch_error_is_not_measured",
        path="uncertis/numerics/tensor/_sweeps.py",
        old=(
            "    return kernels.product(basis, u), carry, values, wanted, loss + "
            "missing\n"
        ),
        new="    return kernels.product(basis, u), carry, values, wanted, loss\n",
        tests=("test_tensor_decompositions.CompleteTableTests",),
        origin="negative control of ADR-0630",
        meaning="what random vectors have missed is not part of the error",
    ),
    Mutant(
        name="tensor_completion_trusts_a_few_entries",
        path="uncertis/numerics/tensor/completion.py",
        old=(
            "        return len(self.values) >= 2 * self.unknowns() and not "
            "self.undetermined()\n"
        ),
        new="        return True\n",
        tests=("test_tensor_decompositions.CompletionTests",),
        origin="negative control of ADR-0630",
        meaning="a table with an unknown slice counts as found",
    ),
    Mutant(
        name="tensor_shift_carries_wrongly",
        path="uncertis/numerics/tensor/quantics.py",
        old="    middle: Blocks = [[unit, up], [None, down]]\n",
        new="    middle: Blocks = [[unit, up], [None, up]]\n",
        tests=("test_tensor_decompositions.QuanticsTests",),
        origin="negative control of ADR-0630",
        meaning="adding one to a binary number does not clear the ones",
    ),
    Mutant(
        name="tensor_tree_error_forgets_the_leaves",
        path="uncertis/numerics/tensor/hierarchical.py",
        old=(
            "        lost += loss\n        left = max(0.0, left - loss)\n        table "
            "="
        ),
        new=(
            "        lost = loss\n        left = max(0.0, left - loss)\n        table ="
        ),
        tests=("test_tensor_decompositions.CompleteTableTests",),
        origin="negative control of ADR-0630",
        meaning="the error of a tree is that of its last node",
    ),
    Mutant(
        name="tensor_nonnegative_factor_is_clipped",
        path="uncertis/numerics/tensor/decompositions.py",
        old="                fresh = max(0.0, row[j] + slope / gram[j][j])\n",
        new=(
            "                fresh = max(0.0, row[j] + 0.5 * slope / gram[j][j] - "
            "1e-3)\n"
        ),
        tests=("test_tensor_decompositions.CanonicalTests",),
        origin="negative control of ADR-0630",
        meaning="the nonnegative factor does not meet the conditions of the optimum",
    ),
    Mutant(
        name="tensor_defect_ignores_the_growth",
        path="uncertis/numerics/tensor/dynamics.py",
        old="            error = math.exp((growth or 0.0) * h) * error\n",
        new="            error = 0.0 * error\n",
        tests=("test_tensor_dynamics.LinearEvolutionTests",),
        origin="negative control of ADR-0631",
        meaning="errors of earlier steps are forgotten",
    ),
    Mutant(
        name="tensor_defect_without_weights",
        path="uncertis/numerics/tensor/dynamics.py",
        old="            self.values.append([root * p / total for p in parts])\n",
        new="            self.values.append([p / total for p in parts])\n",
        tests=("test_tensor_dynamics.LinearEvolutionTests",),
        origin="negative control of ADR-0631",
        meaning="the defect is integrated without the weights",
    ),
    Mutant(
        name="tensor_splitting_goes_forward_only",
        path="uncertis/numerics/tensor/dynamics.py",
        old="        sign = -h if bond else h\n",
        new="        sign = h\n",
        tests=("test_tensor_dynamics.ProjectedEvolutionTests",),
        origin="negative control of ADR-0631",
        meaning="the matrix between two cores is moved forward in time",
    ),
    Mutant(
        name="tensor_tangent_keeps_a_double_part",
        path="uncertis/numerics/tensor/tangent.py",
        old="                for _ in range(2):\n",
        new="                for _ in range(0):\n",
        tests=("test_tensor_dynamics.TangentTests",),
        origin="negative control of ADR-0631",
        meaning="the parts of a direction are not orthogonal",
    ),
    Mutant(
        name="tensor_truncation_moves_the_mass",
        path="uncertis/numerics/tensor/dynamics.py",
        old="    kept = cut.train + _shortest_way(cut.train, functionals, goals)\n",
        new="    kept = cut.train\n",
        tests=("test_tensor_dynamics.ExplicitEvolutionTests",),
        origin="negative control of ADR-0631",
        meaning="a conserved quantity changes with every truncation",
    ),
    Mutant(
        name="tensor_adjoint_forgets_the_matrix",
        path="uncertis/numerics/tensor/derivatives.py",
        old="            found -= change.matrix.bilinear(self.adjoint, self.primal)\n",
        new="            found += change.matrix.bilinear(self.adjoint, self.primal)\n",
        tests=("test_tensor_derivatives.SolutionTests",),
        origin="negative control of ADR-0631",
        meaning="the sign of the derivative of the matrix is wrong",
    ),
    Mutant(
        name="tensor_truncation_derivative_without_rotation",
        path="uncertis/numerics/tensor/derivatives.py",
        old=(
            "            pair = kept[i] * middle[j * count + i] + kept[j] * middle[i * "
            "count + j]\n"
        ),
        new="            pair = kept[i] * middle[j * count + i]\n",
        tests=("test_tensor_derivatives.TruncationTests",),
        origin="negative control of ADR-0631",
        meaning="the rotation of the singular vectors is incomplete",
    ),
    Mutant(
        name="fixed_rank_hessian_without_curvature",
        path="uncertis/numerics/optimize/manifold/fixed_rank.py",
        old=(
            "                    found[i][j] += (first[i] * q[j] + p[i] * second[j]) / "
            "s\n"
        ),
        new=(
            "                    found[i][j] += 0.0 * (first[i] * q[j] + p[i] * "
            "second[j]) / s\n"
        ),
        tests=("test_tensor_derivatives.FixedRankTests",),
        origin="negative control of ADR-0631",
        meaning="the curvature of the surface is missing in the Hessian",
    ),
    Mutant(
        name="tensor_density_ignores_its_floor",
        path="uncertis/numerics/tensor/densities.py",
        old="            found.floor = self.floor / whole\n",
        new="            found.floor = self.floor\n",
        tests=("test_tensor_densities.ExactOperationTests",),
        origin="negative control of ADR-0632",
        meaning="a conditional density keeps the constant part of the joint one",
    ),
    Mutant(
        name="tensor_density_margin_without_weights",
        path="uncertis/numerics/tensor/densities.py",
        old=(
            "        roots = [r for w in self.grids[k].weights for r in [math.sqrt(w)] "
            "* width]\n"
        ),
        new="        roots = [r for w in self.grids[k].weights for r in [w] * width]\n",
        tests=("test_tensor_densities.ExactOperationTests",),
        origin="negative control of ADR-0632",
        meaning="the sum over a variable uses wrong weights",
    ),
    Mutant(
        name="tensor_density_distance_is_optimistic",
        path="uncertis/numerics/tensor/density_fitting.py",
        old="        distance=math.sqrt(spread / mean),\n",
        new="        distance=spread / mean,\n",
        tests=(
            "test_tensor_densities.ApproximationTests",
            "test_tensor_densities.PosteriorTests",
        ),
        origin="negative control of ADR-0632",
        meaning="the square of the distance is reported",
    ),
    Mutant(
        name="tensor_density_forgets_given_peaks",
        path="uncertis/numerics/tensor/density_fitting.py",
        old="                starts=starts,\n                batch=values,\n",
        new="                batch=values,\n",
        tests=("test_tensor_densities.ApproximationTests",),
        origin="negative control of ADR-0632",
        meaning="known peaks are not given to the interpolation",
    ),
    Mutant(
        name="tensor_copula_without_margins",
        path="uncertis/uq/modeling/tensor_inputs.py",
        old="        return self.joint.log_density(x) - own\n",
        new="        return self.joint.log_density(x)\n",
        tests=("test_tensor_densities.JointInputTests",),
        origin="negative control of ADR-0632",
        meaning="the copula density contains the margins",
    ),
    Mutant(
        name="tensor_chain_accepts_everything",
        path="uncertis/inverse/sampling/tensor_posterior.py",
        old=(
            "            if weight >= present or rng.random() < math.exp(weight - "
            "present):\n"
        ),
        new="            if True:\n",
        tests=("test_tensor_densities.PosteriorTests",),
        origin="negative control of ADR-0632",
        meaning="the chain does not correct the approximation",
    ),
    Mutant(
        name="tensor_weights_without_the_density",
        path="uncertis/inverse/sampling/tensor_posterior.py",
        old=(
            "            self._log_target(x) - v for x, v in zip(points, logs, "
            "strict=True)\n"
        ),
        new=(
            "            self._log_target(x) + 0.0 * v for x, v in zip(points, logs, "
            "strict=True)\n"
        ),
        tests=("test_tensor_densities.PosteriorTests",),
        origin="negative control of ADR-0632",
        meaning="the weights ignore the density of the samples",
    ),
    Mutant(
        name="tensor_box_bound_without_friedrichs",
        path="uncertis/numerics/pde/separable.py",
        old="    constant = problem.friedrichs / math.sqrt(problem.smallest)\n",
        new="    constant = 0.01 * problem.friedrichs / math.sqrt(problem.smallest)\n",
        tests=(
            "test_separable_equations.ClosedFormTests",
            "test_separable_equations.UncertainCoefficientTests",
        ),
        origin="negative control of ADR-0633",
        meaning="the bound of the energy error is too small",
    ),
    Mutant(
        name="tensor_box_leftover_without_slope_of_coefficient",
        path="uncertis/numerics/pde/separable.py",
        old=(
            "            first = _blocks(unit, axis.slopes, _differentiated(core, "
            "axis))\n"
        ),
        new="            first = _blocks(unit, axis.second, core)\n",
        tests=("test_separable_equations.UncertainCoefficientTests",),
        origin="negative control of ADR-0633",
        meaning="the derivative of the coefficient is missing in the residual",
    ),
    Mutant(
        name="tensor_box_goal_radius_uses_one_residual",
        path="uncertis/numerics/pde/separable.py",
        old="            radius=constant * first.norm * second.norm,\n",
        new="            radius=constant * first.norm * second.norm * 1e-3,\n",
        tests=("test_separable_equations",),
        origin="negative control of ADR-0633",
        meaning="the enclosure of a goal is too narrow",
    ),
    Mutant(
        name="tensor_grid_growth_is_halved_twice",
        path="uncertis/dynamics/stochastic/tensor_grid.py",
        old="            self.growth += 0.5 * largest + 2.0 * changed\n",
        new="            self.growth += -0.5 * abs(largest)\n",
        tests=("test_tensor_diffusions.GeneratorTests",),
        origin="negative control of ADR-0633",
        meaning="the growth of a density is underestimated",
    ),
    Mutant(
        name="tensor_grid_loses_probability",
        path="uncertis/dynamics/stochastic/tensor_grid.py",
        old=(
            "                entries.append((i, i, [[-v for v in row] for row in "
            "block]))\n"
        ),
        new=(
            "                entries.append((i, i, [[-1.001 * v for v in row] for row "
            "in block]))\n"
        ),
        tests=("test_tensor_diffusions.GeneratorTests",),
        origin="negative control of ADR-0633",
        meaning="the rows of the generator do not add to zero",
    ),
    Mutant(
        name="tensor_feedback_without_control_cost",
        path="uncertis/dynamics/control/tensor_feedback.py",
        old=(
            "            total = total + control.product(control, "
            "tolerance=1e-13).scaled(weight)\n"
        ),
        new=(
            "            total = total + control.product(control).scaled(0.0 * "
            "weight)\n"
        ),
        tests=("test_tensor_diffusions.FeedbackTests",),
        origin="negative control of ADR-0633",
        meaning="the price of the controls is left out in the policy iteration",
    ),
    Mutant(
        name="tensor_splitting_uses_whole_steps",
        path="uncertis/numerics/tensor/dynamics.py",
        old="            half = _exact_part(matrices, 0.5 * h)\n",
        new="            half = _exact_part(matrices, h)\n",
        tests=("test_tensor_diffusions.ReactionTests",),
        origin="negative control of ADR-0633",
        meaning="diffusion runs twice as fast as the reaction",
    ),
    Mutant(
        name="tensor_sparse_core_drops_a_column",
        path="uncertis/numerics/tensor/_kernels.py",
        old="        width = max(1, int(needed.sum(axis=1).max()))\n",
        new="        width = max(1, int(needed.sum(axis=1).max()) - 1)\n",
        tests=("test_tensor_solvers.AlternatingTests.test_large_cores_that_are_almost_empty",),
        origin="negative control of ADR-0633",
        meaning="a column that is needed is left out of a sparse core",
    ),
    Mutant(
        name="train_model_forgets_what_it_drops",
        path="uncertis/numerics/tensor/_bounded.py",
        old="        truncation += min(cut, lost) * reach\n",
        new="        truncation += 0.0 * min(cut, lost) * reach\n",
        tests=("test_train_models.ErrorTests",),
        origin="negative control of ADR-0634",
        meaning="singular values are dropped without a trace in the error",
    ),
    Mutant(
        name="train_model_bound_without_weights",
        path="uncertis/numerics/tensor/_bounded.py",
        old="    largest *= math.ldexp(math.prod(heights), exponent)\n",
        new="    largest *= math.ldexp(1.0, exponent)\n",
        tests=("test_train_models",),
        origin="negative control of ADR-0634",
        meaning="the largest value is bounded by a Euclidean norm without its factor",
    ),
    Mutant(
        name="train_model_forgets_errors_of_the_recurrence",
        path="uncertis/numerics/tensor/enclosures.py",
        old=(
            "            fresh, slip = compressed(plan, joined(plan, parts), "
            "absolute)\n            error = error + slip\n"
        ),
        new=(
            "            fresh, slip = compressed(plan, joined(plan, parts), "
            "absolute)\n"
        ),
        tests=("test_train_models.ErrorTests",),
        origin="negative control of ADR-0634",
        meaning="the truncations in the recurrence of Clenshaw are not counted",
    ),
    Mutant(
        name="train_model_forgets_the_series",
        path="uncertis/numerics/tensor/enclosures.py",
        old="            series=series.error\n",
        new="            series=0.001 * series.error\n",
        tests=("test_train_models.ErrorTests",),
        origin="negative control of ADR-0634",
        meaning="what a series leaves out is not counted",
    ),
    Mutant(
        name="train_model_product_with_one_error",
        path="uncertis/numerics/tensor/enclosures.py",
        old=(
            "            self.error.times(its)\n            + "
            "operand.error.times(own)\n"
        ),
        new=(
            "            self.error.times(0.0 * its)\n            + "
            "operand.error.times(0.0 * own)\n"
        ),
        tests=("test_train_models.ErrorTests",),
        origin="negative control of ADR-0634",
        meaning="a product does not inherit the errors of its factors",
    ),
    Mutant(
        name="train_model_logarithm_without_residual",
        path="uncertis/numerics/tensor/enclosures.py",
        old="            error, slope = residual / (1.0 - residual) * up, up / low\n",
        new="            error, slope = 1e-6 * residual, up / low\n",
        tests=("test_train_models.ErrorTests",),
        origin="negative control of ADR-0634",
        meaning="the residual of the inverse function is ignored",
    ),
    Mutant(
        name="train_model_interactions_are_lost",
        path="uncertis/numerics/tensor/_bounded.py",
        old=(
            "            masses[2] * (first + others) + masses[1] * others,\n        "
            "]\n        block = kernels.times_columns"
        ),
        new=(
            "            masses[2] * (first + others) + 0.01 * masses[1] * others,\n   "
            "     ]\n        block = kernels.times_columns"
        ),
        tests=("test_train_models.RangeTests",),
        origin="negative control of ADR-0634",
        meaning="the bound of the terms with two variables is too small",
    ),
    Mutant(
        name="train_model_moments_without_errors",
        path="uncertis/numerics/tensor/enclosures.py",
        old=(
            "        error = math.fsum((k - i + 1.0) * v for i, v in enumerate(drops)) "
            "* SAFE\n"
        ),
        new=(
            "        error = 0.0 * math.fsum((k - i + 1.0) * v for i, v in "
            "enumerate(drops))\n"
        ),
        tests=("test_train_models.MeanTests", "test_tensor_certified.ProbabilityTests"),
        origin="negative control of ADR-0634",
        meaning="moments of the values are given without the error of the recurrence",
    ),
    Mutant(
        name="train_model_square_with_half_of_the_error",
        path="uncertis/numerics/tensor/enclosures.py",
        old="            slack = 2.0 * first * size + first * first\n",
        new="            slack = first * size + first * first\n",
        tests=("test_train_models.MeanTests",),
        origin="negative control of ADR-0634",
        meaning="the mean square changes by twice the error, not once",
    ),
    Mutant(
        name="verified_series_with_half_of_the_error",
        path="uncertis/numerics/verified/chebyshev.py",
        old="        error = max(error, (_peak(excess) + doubt) * (1.0 + 1e-12))\n",
        new="        error = max(error, 0.5 * (_peak(excess) + doubt))\n",
        tests=("test_verified_chebyshev.SeriesTests",),
        origin="negative control of ADR-0634",
        meaning="the bound of a series is half of its error",
    ),
    Mutant(
        name="smallest_value_ignores_the_vertex",
        path="uncertis/numerics/verified/chebyshev.py",
        old="        if c > 0.0 and abs(b) < 2.0 * c:\n",
        new="        if c > 1e300 and abs(b) < 2.0 * c:\n",
        tests=("test_verified_chebyshev.SmallestValueTests",),
        origin="negative control of ADR-0634",
        meaning="the minimum of a parabola between the ends of a piece is not seen",
    ),
    Mutant(
        name="exceedance_without_the_missing_part",
        path="uncertis/numerics/optimize/polynomial/probability_bounds.py",
        old="    value = (mean + missing * total + 1e-15 * size) * (1.0 + 1e-15)\n",
        new="    value = mean\n",
        tests=("test_polynomial_optimization.ExceedanceTests",),
        origin="negative control of ADR-0634",
        meaning=(
            "the polynomial is below the indicator between the points and this is not "
            "repaired"
        ),
    ),
    Mutant(
        name="certified_event_moves_the_wrong_way",
        path="uncertis/uq/propagation/tensor_certified.py",
        old="            scaled = (Interval(level) - distance - middle) / radius\n",
        new="            scaled = (Interval(level) + distance - middle) / radius\n",
        tests=("test_tensor_certified.ProbabilityTests",),
        origin="negative control of ADR-0634",
        meaning="the error of the train makes the upper bound smaller",
    ),
    Mutant(
        name="certified_mean_square_as_a_bound",
        path="uncertis/uq/propagation/tensor_certified.py",
        old="        shift = scatter.size / math.sqrt(chance) * (1.0 + 1e-12)\n",
        new="        shift = scatter.size * (1.0 + 1e-12)\n",
        tests=("test_tensor_certified.ProbabilityTests",),
        origin="negative control of ADR-0634",
        meaning="an error in the mean square is used like an error at every point",
    ),
    Mutant(
        name="certified_fourth_moment_error_too_small",
        path="uncertis/uq/propagation/tensor_certified.py",
        old="                8.0 * e * cubic\n",
        new="                1.0 * e * cubic\n",
        tests=("test_tensor_certified.StatisticsTests",),
        origin="negative control of ADR-0634",
        meaning="the error of the fourth moment has a wrong factor",
    ),
    Mutant(
        name="certified_indices_without_errors",
        path="uncertis/uq/propagation/tensor_certified.py",
        old=(
            "            first = centred.product_integral(centred, rows, alone=others) "
            "- shift\n"
        ),
        new=(
            "            first = centred.product_integral(centred, rows, "
            "alone=others[:-1]) - shift\n"
        ),
        tests=("test_tensor_certified.StatisticsTests",),
        origin="negative control of ADR-0634",
        meaning="the first index contains a second input",
    ),
    Mutant(
        name="kernel_drops_more_than_rounding_errors",
        path="uncertis/numerics/tensor/_kernels.py",
        old="        limit = 2.0**-51 * math.hypot(*a.data)\n",
        new="        limit = 2.0**-30 * math.hypot(*a.data)\n",
        tests=("test_tensor_operators.KernelTests",),
        origin="negative control of ADR-0634",
        meaning="the factorization before the Jacobi method stops too early",
    ),
    Mutant(
        name="geometry_lower_index_changes_like_an_upper_one",
        path="uncertis/numerics/geometry/tensors.py",
        old=(
            "            [forward if kind == UP else lower for kind in self.indices],\n"
        ),
        new="            [forward for kind in self.indices],\n",
        tests=("test_geometry_fields.TensorTests",),
        origin="negative control of ADR-0635",
        meaning="covectors are transformed like vectors",
    ),
    Mutant(
        name="geometry_contraction_of_equal_kinds",
        path="uncertis/numerics/geometry/tensors.py",
        old="    if indices[first] == indices[second]:\n",
        new="    if indices[first] == indices[second] == \"never\":\n",
        tests=("test_geometry_fields.TensorTests",),
        origin="negative control of ADR-0635",
        meaning="two lower indices are contracted without a metric",
    ),
    Mutant(
        name="geometry_lie_derivative_without_index_terms",
        path="uncertis/numerics/geometry/fields.py",
        old="                        terms.append(times(other, slopes[k][i]))\n",
        new="                        terms.append(times(0, slopes[k][i]))\n",
        tests=(
            "test_geometry_fields.FormTests",
            "test_geometry_metrics.CurvatureTests",
        ),
        origin="negative control of ADR-0635",
        meaning=(
            "the terms of the lower indices are missing in the Lie derivative"
        ),
    ),
    Mutant(
        name="geometry_exterior_derivative_without_signs",
        path="uncertis/numerics/geometry/forms.py",
        old="                        -1 if j % 2 else 1,\n",
        new="                        1,\n",
        tests=("test_geometry_fields.FormTests",),
        origin="negative control of ADR-0635",
        meaning="the derivative of a form is not alternating",
    ),
    Mutant(
        name="geometry_christoffel_without_one_term",
        path="uncertis/numerics/geometry/metrics.py",
        old="                                times(-1, slopes[i][j][m]),\n",
        new="                                times(0, slopes[i][j][m]),\n",
        tests=("test_geometry_metrics.ConnectionTests",),
        origin="negative control of ADR-0635",
        meaning="a term of the connection is missing",
    ),
    Mutant(
        name="geometry_curvature_without_products",
        path="uncertis/numerics/geometry/metrics.py",
        old=(
            "                        *(times(symbol(i, k, p), symbol(p, m, j)) for p "
            "in range(n)),\n"
        ),
        new="                        *(times(0, symbol(p, m, j)) for p in range(n)),\n",
        tests=("test_geometry_metrics.CurvatureTests",),
        origin="negative control of ADR-0635",
        meaning="the products of the connection are missing in the curvature",
    ),
    Mutant(
        name="geometry_symbols_change_like_a_tensor",
        path="uncertis/numerics/geometry/metrics.py",
        old="                            -entries.number(slope(first[c][i], j)),\n",
        new="                            0 * entries.number(slope(first[c][i], j)),\n",
        tests=("test_geometry_metrics.ConnectionTests",),
        origin="negative control of ADR-0635",
        meaning=(
            "the second derivatives are missing in the rule for Christoffel symbols"
        ),
    ),
    Mutant(
        name="geometry_codifferential_with_a_wrong_sign",
        path="uncertis/numerics/geometry/metrics.py",
        old="        plain = -1 if (n * (k + 1) + 1) % 2 else 1\n",
        new="        plain = 1 if (n * (k + 1) + 1) % 2 else -1\n",
        tests=("test_geometry_metrics.ConnectionTests",),
        origin="negative control of ADR-0635",
        meaning="the codifferential is the divergence, not its negative",
    ),
    Mutant(
        name="geodesic_with_a_wrong_factor",
        path="uncertis/numerics/geometry/geodesics.py",
        old="            right.append(-0.5 * admath.fsum(terms))\n",
        new="            right.append(-0.45 * admath.fsum(terms))\n",
        tests=("test_geometry_geodesics.CurveTests",),
        origin="negative control of ADR-0635",
        meaning="geodesics are bent too little",
    ),
    Mutant(
        name="geodesic_success_without_a_look_at_the_end",
        path="uncertis/numerics/geometry/geodesics.py",
        old=(
            "        return GeodesicSegment(curve.start, curve, best[0], best[0] <= "
            "tolerance, used)\n"
        ),
        new="        return GeodesicSegment(curve.start, curve, best[0], True, used)\n",
        tests=("test_geometry_geodesics.DistanceTests",),
        origin="negative control of ADR-0635",
        meaning="success is reported whatever the residual is",
    ),
    Mutant(
        name="transport_of_covectors_like_vectors",
        path="uncertis/numerics/geometry/geodesics.py",
        old="            [rows if kind == UP else lower for kind in value.indices],\n",
        new="            [rows for kind in value.indices],\n",
        tests=("test_geometry_geodesics.TransportTests",),
        origin="negative control of ADR-0635",
        meaning="lower indices are carried along with the wrong matrix",
    ),
    Mutant(
        name="tensor_completion_without_a_second_fit",
        path="uncertis/numerics/tensor/completion.py",
        old="        return change <= 10.0 * tolerance or fit.unseen()\n",
        new="        change = 0.0\n        return True\n",
        tests=("test_tensor_decompositions.CompletionTests",),
        origin="negative control of ADR-0630",
        meaning="a part of the table that no known entry shows is reported as found",
    ),
    Mutant(
        name="parametric_forgets_high_degrees",
        path="uncertis/numerics/tensor/parametric.py",
        old=(
            "            found.append(_slope(len(slices[m])) * math.sqrt(max(0.0, "
            "square)))\n"
        ),
        new=(
            "            found.append(1e-3 * _slope(len(slices[m])) * "
            "math.sqrt(max(0.0, square)))\n"
        ),
        tests=("test_parametric_systems.SolutionTests",),
        origin="negative control of ADR-0636",
        meaning="the part of the residual outside of the polynomials is not counted",
    ),
    Mutant(
        name="parametric_bound_of_the_middle",
        path="uncertis/numerics/tensor/parametric.py",
        old=(
            "                rows[i][j] += middle * matrix[i][j] - half * above[a][b]\n"
        ),
        new="                rows[i][j] += middle * matrix[i][j]\n",
        tests=("test_parametric_systems.SolutionTests",),
        origin="negative control of ADR-0636",
        meaning="the lower bound of the matrix holds for the middle of the ranges only",
    ),
    Mutant(
        name="parametric_signs_of_eigenvalues",
        path="uncertis/numerics/tensor/parametric.py",
        old="        kernels.times_columns(vectors, [abs(v) for v in values]),\n",
        new="        kernels.times_columns(vectors, values),\n",
        tests=("test_parametric_systems.SolutionTests",),
        origin="negative control of ADR-0636",
        meaning="a matrix with negative eigenvalues is not replaced by one above it",
    ),
    Mutant(
        name="parametric_mean_without_correction",
        path="uncertis/numerics/tensor/parametric.py",
        old="        mean = found.contracted(units) + correction\n",
        new="        mean = found.contracted(units)\n",
        tests=("test_parametric_systems.SolutionTests",),
        origin="negative control of ADR-0636",
        meaning="the mean value keeps an error of first order, but not its bound",
    ),
    Mutant(
        name="parametric_error_in_the_other_direction",
        path="uncertis/numerics/tensor/parametric.py",
        old="            mean += size\n",
        new="            mean -= size\n",
        tests=("test_parametric_systems.SolutionTests",),
        origin="negative control of ADR-0636",
        meaning="the sign of the error of the energy is wrong",
    ),
    Mutant(
        name="train_model_shortening_is_not_counted",
        path="uncertis/numerics/tensor/enclosures.py",
        old="            lost = drop * radius * (1.0 + 1e-12)\n",
        new="            lost = 0.5 * drop * radius\n",
        tests=("test_train_models.MeanTests",),
        origin="negative control of ADR-0634",
        meaning="half of what the first shortening of a train drops is not reported",
    ),
    Mutant(
        name="train_model_moments_of_the_mixture",
        path="uncertis/numerics/tensor/_bounded.py",
        old=(
            "        0.5 * (row[i + j] + row[abs(i - j)]) for i in range(size) for j "
            "in range(size)\n"
        ),
        new=(
            "        0.5 * (mixed[i + j] + mixed[abs(i - j)]) for i in range(size) for "
            "j in range(size)\n"
        ),
        tests=("test_train_models.MeanTests",),
        origin="negative control of ADR-0634",
        meaning="mean values belong to the law with the share of the uniform one",
    ),
    Mutant(
        name="certified_shortening_is_not_counted",
        path="uncertis/uq/propagation/tensor_certified.py",
        old="            law.scatter + (known.size if known is not None else 0.0),\n",
        new=(
            "            0.0 * law.scatter + (known.size if known is not None else "
            "0.0),\n"
        ),
        tests=("test_tensor_certified.ProbabilityTests",),
        origin="negative control of ADR-0634",
        meaning="a train is shortened before the moments and the event does not move",
    ),
    Mutant(
        name="tensor_solver_direct_solution_is_not_checked",
        path="uncertis/numerics/tensor/systems.py",
        old="                if absolute <= tolerance * size:\n",
        new="                if absolute <= 1e300:\n",
        tests=("test_tensor_solvers.AlternatingTests",),
        origin="negative control of ADR-0629",
        meaning="a solution that was cut to a small rank is called converged",
    ),
    Mutant(
        name="tensor_product_of_tables_without_the_second_factor",
        path="uncertis/numerics/tensor/train.py",
        old="                [a * b for a, b in entries],\n",
        new="                [a * a for a, b in entries],\n",
        tests=("test_tensor_operators.TruncatedProductTests",),
        origin="negative control of ADR-0629",
        meaning="the table of a product has the squares of the first factor",
    ),
    Mutant(
        name="certified_given_coefficients_are_cut",
        path="uncertis/uq/propagation/tensor_certified.py",
        old="        max_rank = max((_usual_ranks()[0], *coefficients.ranks))\n",
        new="        max_rank = 32\n",
        tests=("test_tensor_certified.ProbabilityTests",),
        origin="negative control of ADR-0634",
        meaning="a train with more than 32 ranks is cut before it is used",
    ),
    Mutant(
        name="certified_cut_coefficients_have_converged",
        path="uncertis/uq/propagation/tensor_certified.py",
        old="        converged=model.error.total <= 1e-6 * coefficients.norm,\n",
        new="        converged=True,\n",
        tests=("test_tensor_certified.ProbabilityTests",),
        origin="negative control of ADR-0634",
        meaning="a train that was cut by a rank limit is called converged",
    ),
    Mutant(
        name="certified_best_train_is_the_last_one",
        path="uncertis/uq/propagation/tensor_certified.py",
        old=(
            "        if best is not None and found.error.total >= best.error.total:\n  "
            "          break\n        best = found\n"
        ),
        new="        best = found\n",
        tests=("test_tensor_certified.StatisticsTests",),
        origin="negative control of ADR-0634",
        meaning="larger steps replace a train with a smaller error",
    ),
    Mutant(
        name="train_model_shares_of_the_long_train",
        path="uncertis/numerics/tensor/enclosures.py",
        old=(
            "            raw = replace(as_raw(plan, short, radius), shares=guess)\n    "
            "        form, slip = compressed(replace(plan, tolerance=1e-15), raw)\n"
        ),
        new=(
            "            raw = as_raw(plan, short, radius)\n            form, slip = "
            "compressed(plan, raw, 0.0)\n"
        ),
        tests=("test_train_models.MeanTests.test_many_variables_after_the_first_shortening",),
        origin="negative control of ADR-0634",
        meaning=(
            "the shorter train keeps equal shares of the degrees, and its largest "
            "value is bounded far too high"
        ),
    ),
    Mutant(
        name="certified_moment_without_the_mean_square_part",
        path="uncertis/uq/propagation/tensor_certified.py",
        old="        rough = s * reach * (2.0 * deviation + s)\n",
        new="        rough = 0.0 * s * reach * (2.0 * deviation + s)\n",
        tests=("test_tensor_certified.StatisticsTests.test_moments_of_a_function_with_many_ranks",),
        origin="negative control of ADR-0634",
        meaning=(
            "a third or fourth moment does not count what the shortening of the train "
            "has changed"
        ),
    ),
    Mutant(
        name="train_model_scale_of_a_flat_function",
        path="uncertis/numerics/tensor/enclosures.py",
        old="_FLAT: Final = 2.0**-22\n",
        new="_FLAT: Final = 0.0\n",
        tests=("test_tensor_certified.StatisticsTests.test_functions_that_hardly_vary",),
        origin="negative control of ADR-0634",
        meaning=(
            "a function that hardly varies is scaled with its tiny range, and its "
            "rounding errors stop the calculation"
        ),
    ),
    Mutant(
        name="certified_simple_moment_too_narrow",
        path="uncertis/uq/propagation/tensor_certified.py",
        old="            high = (Interval(reach).square() * square).hi\n",
        new="            high = (0.01 * Interval(reach).square() * square).hi\n",
        tests=("test_tensor_certified.StatisticsTests.test_moments_of_a_function_that_is_too_steep",),
        origin="negative control of ADR-0634",
        meaning=(
            "the bound of a fourth moment from range and deviation is a hundred times "
            "too small"
        ),
    ),
    Mutant(
        name="lie_jacobi_is_not_checked",
        path="uncertis/numerics/lie/algebra.py",
        old="            if any(total.values()):\n",
        new="            if False and any(total.values()):\n",
        tests=("test_lie_algebras.StructureTests.test_wrong_input_is_refused",),
        origin="negative control of ADR-0637",
        meaning="a table of brackets that is no Lie algebra is accepted",
    ),
    Mutant(
        name="lie_levi_factor_without_correction",
        path="uncertis/numerics/lie/algebra.py",
        old="            factor = _lifted(self, factor, constants, larger, smaller)\n",
        new="            _lifted(self, factor, constants, larger, smaller)\n",
        tests=("test_lie_algebras.StructureTests",),
        origin="negative control of ADR-0637",
        meaning="the complement of the radical is not made to a subalgebra",
    ),
    Mutant(
        name="lie_nilradical_is_the_radical",
        path="uncertis/numerics/lie/algebra.py",
        old="        weights = exact.null_space(rows, len(radical))\n",
        new="        weights = exact.null_space([], len(radical))\n",
        tests=("test_lie_algebras.StructureTests.test_named_algebras",),
        origin="negative control of ADR-0637",
        meaning="every element of the radical counts as nilpotent",
    ),
    Mutant(
        name="lie_series_remainder_without_tail",
        path="uncertis/numerics/lie/series.py",
        old="    return head + best\n",
        new="    return head * 0 + best\n",
        tests=("test_lie_algebras.SeriesTests",),
        origin="negative control of ADR-0637",
        meaning="only the far terms of the series are bounded",
    ),
    Mutant(
        name="lie_series_leaves_the_order_of_the_halves",
        path="uncertis/numerics/lie/series.py",
        old="                known[word] = bracket(element(left), element(right))\n",
        new="                known[word] = bracket(element(right), element(left))\n",
        tests=("test_lie_algebras.SeriesTests",),
        origin="negative control of ADR-0637",
        meaning="every bracket has the wrong sign",
    ),
    Mutant(
        name="lie_group_logarithm_takes_the_long_way",
        path="uncertis/numerics/lie/groups.py",
        old=(
            "            w, q = -w, tuple(-c for c in q)\n        return "
            "self._from_half(tuple(a), w, q, square)\n"
        ),
        new=(
            "            pass\n        return self._from_half(tuple(a), w, q, square)\n"
        ),
        tests=("test_lie_groups.CutLocusTests",),
        origin="negative control of ADR-0638",
        meaning="the sign of a quaternion changes the logarithm",
    ),
    Mutant(
        name="lie_group_half_turn_in_silence",
        path="uncertis/numerics/lie/groups.py",
        old="_CUT = 4.0 * 2.0**-52\n",
        new="_CUT = -1.0\n",
        tests=("test_lie_groups.CutLocusTests.test_half_turns_are_reported",),
        origin="negative control of ADR-0638",
        meaning="one of two logarithms is returned without a word",
    ),
    Mutant(
        name="lie_jacobian_slope_without_the_angle",
        path="uncertis/numerics/lie/groups.py",
        old="    second = inner * (3.0 * family[5] - family[4])\n",
        new="    second = 0.0 * inner * (3.0 * family[5] - family[4])\n",
        tests=("test_lie_groups.ClosedFormTests.test_maps_with_difficult_angles",),
        origin="negative control of ADR-0638",
        meaning="the lower block of the Jacobian of a pose misses one of five terms",
    ),
    Mutant(
        name="lie_quaternion_length_drifts",
        path="uncertis/numerics/lie/groups.py",
        old=(
            "    scale = 0.5 * (3.0 - (w * w + x * x + y * y + z * z))\n    return "
            "scale * w"
        ),
        new="    scale = 1.0\n    return scale * w",
        tests=("test_lie_groups.ClosedFormTests.test_length_of_the_quaternion_after_many_products",),
        origin="negative control of ADR-0638",
        meaning="rounding errors pile up in the length of the quaternion",
    ),
    Mutant(
        name="lie_curve_without_the_square",
        path="uncertis/numerics/lie/curves.py",
        old="                bend, turn = p.bent(here)\n",
        new="                bend, turn = p.bent((0.0,) * n)\n",
        tests=("test_lie_groups.CurveTests.test_spline_through_elements",),
        origin="negative control of ADR-0638",
        meaning="the acceleration of an interpolating curve jumps",
    ),
    Mutant(
        name="lie_mean_called_unique_beyond_ninety_degrees",
        path="uncertis/numerics/lie/means.py",
        old="        if found >= _HALF * (1.0 - 1e-12):\n",
        new="        if found >= 2.0 * _HALF:\n",
        tests=("test_lie_groups.MeanTests",),
        origin="negative control of ADR-0638",
        meaning="means of widely spread data are called unique without a reason",
    ),
    Mutant(
        name="lie_mean_search_bound_too_high",
        path="uncertis/numerics/lie/means.py",
        old=(
            "        return value, max(plain, smooth - 2.0 * reach * _norm(pull) + "
            "rough)\n"
        ),
        new="        return value, value\n",
        tests=("test_lie_groups.MeanTests.test_search_finds_the_best_mean",),
        origin="negative control of ADR-0638",
        meaning="cells are excluded by their center instead of a bound",
    ),
    Mutant(
        name="lie_harmonic_product_in_the_wrong_order",
        path="uncertis/numerics/lie/harmonic.py",
        old="                matmul(h, f)\n",
        new="                matmul(f, h)\n",
        tests=("test_lie_harmonic.TransformTests.test_product_of_two_rotations",),
        origin="negative control of ADR-0638",
        meaning="the law of g h is computed as that of h g",
    ),
    Mutant(
        name="lie_harmonic_drift_backwards",
        path="uncertis/numerics/lie/harmonic.py",
        old="                _add(total, -w * duration, u)\n",
        new="                _add(total, w * duration, u)\n",
        tests=("test_lie_harmonic.DiffusionTests.test_moments_against_linear_equations",),
        origin="negative control of ADR-0638",
        meaning="the density drifts against the angular velocity",
    ),
    Mutant(
        name="directional_bessel_expansion_cut",
        path="uncertis/stats/directional/_bessel.py",
        old="            part = part * square + c\n",
        new="            part = part * square\n",
        tests=("test_directional_laws.BesselTests",),
        origin="negative control of ADR-0639",
        meaning=(
            "the uniform expansion of the Bessel function keeps its first term only"
        ),
    ),
    Mutant(
        name="bingham_constant_with_few_points",
        path="uncertis/stats/directional/sphere.py",
        old="    count = 12 + 2 * d + d // 2\n",
        new="    count = 4 + d // 2\n",
        tests=("test_directional_laws.DirectionTests.test_constants_of_bingham",),
        origin="negative control of ADR-0639",
        meaning="the integral along the parabola uses too few points",
    ),
    Mutant(
        name="bingham_samples_without_rejection",
        path="uncertis/stats/directional/sphere.py",
        old=(
            "                if -flat + 0.5 * d * math.log(wide) - top >= "
            "math.log(u):\n"
        ),
        new=(
            "                if -flat + 0.5 * d * math.log(wide) - top >= math.log(u) "
            "- 50.0:\n"
        ),
        tests=("test_directional_laws.DirectionTests.test_samples_of_bingham",),
        origin="negative control of ADR-0639",
        meaning=(
            "directions of the angular Gaussian law pass as directions of the Bingham "
            "law"
        ),
    ),
    Mutant(
        name="matrix_fisher_evidence_without_the_constant",
        path="uncertis/stats/directional/rotations.py",
        old="        return law, law.log_constant - self.log_constant - lost\n",
        new="        return law, law.log_constant - self.log_constant\n",
        tests=("test_directional_laws.RotationTests.test_measured_direction",),
        origin="negative control of ADR-0639",
        meaning="the density of the measured direction is not normalized",
    ),
    Mutant(
        name="matrix_fisher_directions_swapped",
        path="uncertis/stats/directional/rotations.py",
        old="        b, r = (_direction(v) for v in (body, reference))\n",
        new="        r, b = (_direction(v) for v in (body, reference))\n",
        tests=("test_directional_laws.RotationTests.test_measured_direction",),
        origin="negative control of ADR-0639",
        meaning="the attitude is mixed up with its inverse",
    ),
    Mutant(
        name="diffused_rotation_adds_deviations",
        path="uncertis/stats/directional/rotations.py",
        old=(
            "        return DiffusedRotation(self.mean @ other.mean, self.variance + "
            "other.variance)\n"
        ),
        new=(
            "        return DiffusedRotation(\n            self.mean @ other.mean,\n   "
            "         (math.sqrt(self.variance) + math.sqrt(other.variance)) ** 2,\n   "
            "     )\n"
        ),
        tests=("test_directional_laws.RotationTests.test_diffused_rotation",),
        origin="negative control of ADR-0639",
        meaning="standard deviations are added instead of variances",
    ),
    Mutant(
        name="group_normal_density_without_volume",
        path="uncertis/stats/directional/group_normal.py",
        old="                parts.append(-0.5 * square - math.log(volume))\n",
        new="                parts.append(-0.5 * square)\n",
        tests=("test_directional_laws.NormalTests.test_density_integrates_to_one",),
        origin="negative control of ADR-0639",
        meaning="the volume of the exponential map is forgotten in the density",
    ),
    Mutant(
        name="group_normal_product_without_shift",
        path="uncertis/stats/directional/group_normal.py",
        old="        shift[k] -= v * moved[j][i] / 24.0\n",
        new="        shift[k] -= 0.0 * v * moved[j][i] / 24.0\n",
        tests=("test_directional_laws.NormalTests.test_products_against_exact_convolutions",),
        origin="negative control of ADR-0639",
        meaning="the mean of a product is taken as the product of the means",
    ),
    Mutant(
        name="group_normal_product_in_the_wrong_frame",
        path="uncertis/stats/directional/group_normal.py",
        old=(
            "        first = _turned(other.mean.inverse().adjoint(), self.covariance)\n"
        ),
        new="        first = _turned(other.mean.adjoint(), self.covariance)\n",
        tests=("test_directional_laws.NormalTests.test_products_against_exact_convolutions",),
        origin="negative control of ADR-0639",
        meaning="the first covariance is carried into the wrong frame",
    ),
    Mutant(
        name="group_normal_product_without_square_of_the_bracket",
        path="uncertis/stats/directional/group_normal.py",
        old="            0.25 * square[i][j]\n",
        new="            0.0 * square[i][j]\n",
        tests=("test_directional_laws.NormalTests.test_fourth_order_in_other_groups",),
        origin="negative control of ADR-0639",
        meaning="the formula of the fourth order misses the square of the bracket",
    ),
    Mutant(
        name="fusion_without_the_jacobian",
        path="uncertis/stats/directional/group_normal.py",
        old=(
            "            jacobian = group.inverse_right_jacobian(rest)\n            "
            "weighted"
        ),
        new=(
            "            jacobian = group.inverse_right_jacobian((0.0,) * n)\n         "
            "   weighted"
        ),
        tests=("test_directional_laws.NormalTests.test_the_fused_pose_has_the_smallest_sum_of_squares",),
        origin="negative control of ADR-0639",
        meaning="the fused pose is not the most likely one",
    ),
    Mutant(
        name="group_filter_turns_the_covariance",
        path="uncertis/inverse/filtering/on_groups.py",
        old="    place = _moved(mean, motion, frame)\n    if frame == \"base\":\n",
        new=(
            "    place = _moved(mean, motion, frame)\n    turn = "
            "mean.group.left_jacobian if frame == \"base\" else "
            "mean.group.right_jacobian\n    covariance = _turned(turn(motion), "
            "covariance)\n    if frame == \"base\":\n"
        ),
        tests=(
            "test_filters_on_groups.MappingTests",
            "test_filters_on_groups.CorrectionTests.test_missing_direction_stays_unknown",
        ),
        origin="negative control of ADR-0640",
        meaning="the filter invents information about directions that no sensor sees",
    ),
    Mutant(
        name="group_filter_noise_before_the_step",
        path="uncertis/inverse/filtering/on_groups.py",
        old=(
            "        return GroupNormal(mean, add(_turned(slope, law.covariance), "
            "noise)), slope\n"
        ),
        new=(
            "        return GroupNormal(mean, _turned(slope, add(law.covariance, "
            "noise))), slope\n"
        ),
        tests=("test_filters_on_groups.LinearTests",),
        origin="negative control of ADR-0640",
        meaning="the noise of a step is carried by the step",
    ),
    Mutant(
        name="group_filter_iteration_forgets_the_prior_law",
        path="uncertis/inverse/filtering/on_groups.py",
        old=(
            "        whole = tuple(g + s for g, s in zip(gap, matvec(slope, move), "
            "strict=True))\n"
        ),
        new="        whole = gap\n",
        tests=("test_filters_on_groups.CorrectionTests",),
        origin="negative control of ADR-0640",
        meaning="repeated linearization does not find the most likely state",
    ),
    Mutant(
        name="group_smoother_without_the_predicted_covariance",
        path="uncertis/inverse/filtering/on_groups.py",
        old="        change = add(after, scale_matrix(before, -1.0))\n",
        new="        change = after\n",
        tests=(
            "test_filters_on_groups.LinearTests",
            "test_filters_on_groups.SmootherTests",
        ),
        origin="negative control of ADR-0640",
        meaning="the smoothed covariance is too large",
    ),
    Mutant(
        name="group_sigma_points_without_the_center",
        path="uncertis/inverse/filtering/on_groups.py",
        old=(
            "        object.__setattr__(self, \"center\", 4.0 - 1.0 / self.spread**2 - "
            "self.spread**2)\n"
        ),
        new="        object.__setattr__(self, \"center\", 1.0)\n",
        tests=("test_filters_on_groups.LinearTests",),
        origin="negative control of ADR-0640",
        meaning="the weight of the center in the covariance is wrong",
    ),
    Mutant(
        name="inertial_position_with_two_terms",
        path="uncertis/inverse/filtering/inertial.py",
        old="        0.5 * p + third * a + fourth * b\n",
        new="        0.5 * p + third * a\n",
        tests=("test_inertial_navigation.StepTests",),
        origin="negative control of ADR-0640",
        meaning="the position misses the last term of the rotation",
    ),
    Mutant(
        name="inertial_flow_without_velocity",
        path="uncertis/inverse/filtering/inertial.py",
        old="        rows[6 + i][3 + i] = duration\n",
        new="        rows[6 + i][3 + i] = 0.0 * duration\n",
        tests=("test_inertial_navigation.IncrementTests",),
        origin="negative control of ADR-0640",
        meaning="errors of the velocity do not reach the position",
    ),
    Mutant(
        name="inertial_bias_has_the_wrong_sign",
        path="uncertis/inverse/filtering/inertial.py",
        old=(
            "            add(matmul(carry, self.bias_slope), scale_matrix(slope, "
            "-1.0)),\n"
        ),
        new="            add(matmul(carry, self.bias_slope), slope),\n",
        tests=("test_inertial_navigation.IncrementTests",),
        origin="negative control of ADR-0640",
        meaning="a correction of the biases moves the increment the wrong way",
    ),
    Mutant(
        name="pose_bound_without_the_slack",
        path="uncertis/inverse/pose_graphs/certified.py",
        old="                bound = trace - 3.0 * Interval(slack) * self.count\n",
        new="                bound = trace - 0.0 * Interval(slack) * self.count\n",
        tests=("test_pose_graphs.SynchronizationTests",),
        origin="negative control of ADR-0641",
        meaning="poses are called the best ones without a proof",
    ),
    Mutant(
        name="pose_relative_law_without_correlation",
        path="uncertis/inverse/pose_graphs/least_squares.py",
        old=(
            "            (*(-v for v in back[i]), *(1.0 if i == j else 0.0 for j in "
            "range(n)))\n"
        ),
        new=(
            "            (*(0.0 * v for v in back[i]), *(1.0 if i == j else 0.0 for j "
            "in range(n)))\n"
        ),
        tests=("test_pose_graphs.AdjustmentTests",),
        origin="negative control of ADR-0641",
        meaning="the law of a relative pose is that of a single one",
    ),
    Mutant(
        name="pose_outliers_keep_their_weight",
        path="uncertis/inverse/pose_graphs/least_squares.py",
        old=(
            "                weight = scale_matrix(weight, 1.0 / (1.0 + square / "
            "self.outliers**2))\n"
        ),
        new="                weight = scale_matrix(weight, 1.0)\n",
        tests=("test_pose_graphs.AdjustmentTests.test_wrong_links",),
        origin="negative control of ADR-0641",
        meaning="wrong links pull the poses with full weight",
    ),
    Mutant(
        name="control_bracket_with_the_wrong_sign",
        path="uncertis/dynamics/control/structure.py",
        old=(
            "            self._along(a, q) - self._along(b, p) for p, q in zip(a, b, "
            "strict=True)\n"
        ),
        new=(
            "            self._along(a, q) + self._along(b, p) for p, q in zip(a, b, "
            "strict=True)\n"
        ),
        tests=("test_control_structure.SpanTests",),
        origin="negative control of ADR-0642",
        meaning="the sum of two derivatives is taken for a bracket",
    ),
    Mutant(
        name="control_bad_brackets_without_exchanges",
        path="uncertis/dynamics/control/structure.py",
        old="            for order in permutations(range(1, inputs + 1)):\n",
        new="            for order in [tuple(range(1, inputs + 1))]:\n",
        tests=("test_control_structure.ShortTimeTests.test_exchanges_of_inputs",),
        origin="negative control of ADR-0642",
        meaning="brackets that cancel after an exchange of inputs count as obstacles",
    ),
    Mutant(
        name="control_bad_brackets_with_the_wrong_parity",
        path="uncertis/dynamics/control/structure.py",
        old="            if counts[0] % 2 == 0 or any(c % 2 for c in counts[1:]):\n",
        new="            if counts[0] % 2 or any(c % 2 for c in counts[1:]):\n",
        tests=("test_control_structure.ShortTimeTests",),
        origin="negative control of ADR-0642",
        meaning="one-sided brackets pass as harmless",
    ),
    Mutant(
        name="control_observability_without_inputs",
        path="uncertis/dynamics/control/structure.py",
        old=(
            "            for k in fields.letters\n        ]\n    return "
            "Observability(\n"
        ),
        new=(
            "            for k in fields.letters[:1]\n        ]\n    return "
            "Observability(\n"
        ),
        tests=("test_control_structure.ObservabilityTests",),
        origin="negative control of ADR-0642",
        meaning="only one field is used for the derivatives of the outputs",
    ),
    Mutant(
        name="control_degree_defined_by_a_zero",
        path="uncertis/dynamics/control/structure.py",
        old="            if any(fields.has_terms(v, n + 1 - r) for v in factors):\n",
        new=(
            "            if False and any(fields.has_terms(v, n + 1 - r) for v in "
            "factors):\n"
        ),
        tests=("test_control_structure.LinearizationTests.test_relative_degrees",),
        origin="negative control of ADR-0642",
        meaning="a factor that vanishes at one point only counts as absent",
    ),
    Mutant(
        name="control_feedback_forgets_the_drift",
        path="uncertis/dynamics/control/structure.py",
        old=(
            "        rows = [[*row, v - b] for row, v, b in zip(matrix, wanted, rest, "
            "strict=True)]\n"
        ),
        new=(
            "        rows = [[*row, v - 0.0 * b] for row, v, b in zip(matrix, wanted, "
            "rest, strict=True)]\n"
        ),
        tests=(
            "test_control_structure.LinearizationTests.test_feedback_makes_the_output_linear",
        ),
        origin="negative control of ADR-0642",
        meaning="the feedback does not cancel the drift",
    ),
    Mutant(
        name="exact_series_rounds_a_root",
        path="uncertis/numerics/differential_algebra/series.py",
        old=(
            "    if upper**2 != value.numerator or lower**2 != value.denominator:\n    "
            "    return None\n"
        ),
        new="",
        tests=("test_differential_algebra.TestDomainsAndKinks",),
        origin="negative control of ADR-0642",
        meaning="the root of two is taken as a rational number",
    ),
    Mutant(
        name="spectral_one_choice_of_blocks",
        path="uncertis/numerics/spectral/functions.py",
        old="        if error < least or best is None:\n",
        new="        if best is None:\n",
        tests=("test_matrix_functions.FunctionTests.test_matrices_far_from_normal",),
        origin="negative control of ADR-0643",
        meaning="the first grouping of eigenvalues is used whatever its errors are",
    ),
    Mutant(
        name="spectral_function_without_derivatives",
        path="uncertis/numerics/spectral/functions.py",
        old="        total = m.combined(total, power, terms[k])\n",
        new="        total = m.combined(total, power, terms[k] if k > 1 else 0.0)\n",
        tests=("test_matrix_functions.FunctionTests.test_blocks_of_jordan",),
        origin="negative control of ADR-0643",
        meaning="the first derivative is missing in a block",
    ),
    Mutant(
        name="spectral_logarithm_on_the_cut",
        path="uncertis/numerics/spectral/functions.py",
        old="        if v.real <= 0.0 and abs(v.imag) <= small:\n",
        new="        if False and v.real <= 0.0 and abs(v.imag) <= small:\n",
        tests=("test_matrix_functions.FunctionTests.test_branch_cuts_are_reported",),
        origin="negative control of ADR-0643",
        meaning="a logarithm that does not exist is returned",
    ),
    Mutant(
        name="spectral_condition_with_the_wrong_adjoint",
        path="uncertis/numerics/spectral/functions.py",
        old=(
            "            function, x.coefficients[0].conjugate(), len(x.coefficients) "
            "- 1\n"
        ),
        new="            function, x.coefficients[0], len(x.coefficients) - 1\n",
        tests=("test_matrix_functions.ChangeTests",),
        origin="negative control of ADR-0643",
        meaning="the power method does not climb to the largest effect",
    ),
    Mutant(
        name="spectral_projector_without_coupling",
        path="uncertis/numerics/spectral/schur.py",
        old=(
            "    middle = [\n        [*(1.0 if i == j else 0.0 for j in range(k)), "
            "*x[i]] for i in range(k)\n    ]"
        ),
        new=(
            "    middle = [\n        [*(1.0 if i == j else 0.0 for j in range(k)), "
            "*(0.0 * v for v in x[i])]\n        for i in range(k)\n    ]"
        ),
        tests=("test_matrix_functions.TriangularFormTests.test_projections",),
        origin="negative control of ADR-0643",
        meaning="the projection is orthogonal and does not commute with the matrix",
    ),
    Mutant(
        name="exponential_bound_without_growth",
        path="uncertis/numerics/spectral/actions.py",
        old="            grown = math.exp(rate * max(later, 0.0))\n",
        new="            grown = 1.0\n",
        tests=("test_exponential_action.ActionTests.test_random_matrices",),
        origin="negative control of ADR-0644",
        meaning="errors are assumed not to grow",
    ),
    Mutant(
        name="exponential_bound_forgets_earlier_steps",
        path="uncertis/numerics/spectral/actions.py",
        old="        bound = math.exp(rate * step) * bound + rest + noise\n",
        new="        bound = rest + noise\n",
        tests=("test_exponential_action.ActionTests.test_many_steps",),
        origin="negative control of ADR-0644",
        meaning="only the last step counts in the bound",
    ),
    Mutant(
        name="exponential_integrator_of_order_three",
        path="uncertis/numerics/spectral/actions.py",
        old=(
            "    cubic = [(16.0 * a - 2.0 * b) / step**2 for a, b in zip(first, "
            "second, strict=True)]\n"
        ),
        new=(
            "    cubic = [(16.0 * a - 1.0 * b) / step**2 for a, b in zip(first, "
            "second, strict=True)]\n"
        ),
        tests=("test_exponential_action.IntegratorTests.test_order_four",),
        origin="negative control of ADR-0644",
        meaning="a weight of the integrator is wrong",
    ),
    Mutant(
        name="pseudospectra_discs_too_large",
        path="uncertis/numerics/spectral/pseudospectra.py",
        old="        total = math.fsum(d**k * r for k, r in enumerate(sizes))\n",
        new="        total = math.fsum(d**k * r for k, r in enumerate(sizes[:1]))\n",
        tests=("test_pseudospectra",),
        origin="negative control of ADR-0645",
        meaning="the norm is assumed constant on a disc",
    ),
    Mutant(
        name="transient_growth_from_samples",
        path="uncertis/numerics/spectral/pseudospectra.py",
        old="            bound = p * math.exp(rate * min(h, cross))\n",
        new="            bound = p\n",
        tests=("test_pseudospectra.GrowthTests",),
        origin="negative control of ADR-0645",
        meaning="the norm between two times is taken from the first one",
    ),
    Mutant(
        name="abscissa_without_vertical_search",
        path="uncertis/numerics/spectral/pseudospectra.py",
        old="        } or {best.imag}\n",
        new="        } and {best.imag}\n",
        tests=("test_pseudospectra",),
        origin="negative control of ADR-0645",
        meaning="the search stays on the height of the eigenvalues",
    ),
    Mutant(
        name="koopman_residual_without_the_leaving_part",
        path="uncertis/dynamics/operators/compression.py",
        old="        return math.hypot(length(stay), length(image(self.leaving, v)))\n",
        new=(
            "        return math.hypot(length(stay), 0.0 * length(image(self.leaving, "
            "v)))\n"
        ),
        tests=(
            "test_koopman_operators.ResidualTests.test_rotation_with_a_foreign_function",
        ),
        origin="negative control of ADR-0646",
        meaning="every eigenvalue of the matrix looks exact",
    ),
    Mutant(
        name="koopman_forecast_without_errors",
        path="uncertis/dynamics/operators/compression.py",
        old="                error += length(image(self.leaving, v))\n",
        new="                error = length(image(self.leaving, v))\n",
        tests=("test_koopman_operators.ForecastTests.test_doubling_map",),
        origin="negative control of ADR-0646",
        meaning="only the last step enters the bound",
    ),
    Mutant(
        name="spectral_density_adjoint_without_conjugate",
        path="uncertis/dynamics/operators/compression.py",
        old="        turned = z.conjugate()\n",
        new="        turned = z\n",
        tests=("test_koopman_operators.DensityTests",),
        origin="negative control of ADR-0646",
        meaning="the adjoint equation belongs to another angle",
    ),
    Mutant(
        name="known_rate_bound_with_the_wrong_position",
        path="uncertis/dynamics/operators/rates.py",
        old="            found[position - i] = number + 1.0 / value\n",
        new="            found[position - i + 1] = number + 1.0 / value\n",
        tests=("test_koopman_operators.RateTests.test_normal_law",),
        origin="negative control of ADR-0646",
        meaning="lower bounds are given to the next rate",
    ),
    Mutant(
        name="relaxation_rate_with_jumps_up",
        path="uncertis/dynamics/operators/relaxation.py",
        old="<= (right[1] * left[2]).lo\n",
        new="<= math.inf * (1.0 + abs((right[1] * left[2]).lo))\n",
        tests=(
            "test_relaxation_rate.InterfaceTests.test_no_proof_above_the_rate",
        ),
        origin="negative control of ADR-0647",
        meaning="the two parts of the proof need not fit",
    ),
    Mutant(
        name="relaxation_rate_from_inside_only",
        path="uncertis/dynamics/operators/relaxation.py",
        old="            lowest = min(lowest, low)\n",
        new="            lowest = max(lowest, low)\n",
        tests=("test_relaxation_rate.InterfaceTests.test_short_interval",),
        origin="negative control of ADR-0647",
        meaning="the part outside of the interval is not checked",
    ),
    Mutant(
        name="variation_without_open_ends",
        path="uncertis/dynamics/operators/expanding.py",
        old="            factor = 2.0 if open_ends else 1.0\n",
        new="            factor = 1.0\n",
        tests=("test_invariant_densities.MapTests.test_variation",),
        origin="negative control of ADR-0648",
        meaning="jumps at the ends of images are forgotten",
    ),
    Mutant(
        name="memory_without_the_coarse_grid",
        path="uncertis/dynamics/operators/_transfer.py",
        old="            half * weight + self.shrink[steps],\n",
        new="            self.shrink[steps],\n",
        tests=("test_invariant_densities",),
        origin="negative control of ADR-0648",
        meaning="the matrix is taken for the operator",
    ),
    Mutant(
        name="density_error_without_waiting_steps",
        path="uncertis/dynamics/operators/_transfer.py",
        old="                size, change = found[0] + wait * mass, found[1]\n",
        new="                size, change = found[0], found[1]\n",
        tests=("test_invariant_densities.MemoryTests",),
        origin="negative control of ADR-0648",
        meaning="the first steps do not add to the error",
    ),
    Mutant(
        name="time_average_without_later_steps",
        path="uncertis/dynamics/operators/invariant.py",
        old="        found = 2.0 * total - square\n",
        new="        found = square\n",
        tests=("test_invariant_densities.TimeAverageTests.test_known_variances",),
        origin="negative control of ADR-0648",
        meaning="successive points are taken as independent",
    ),
    Mutant(
        name="density_mean_with_the_whole_spread_halved_twice",
        path="uncertis/dynamics/operators/invariant.py",
        old=(
            "            Interval(self.error) * 0.5 * (Interval(values.hi) - "
            "values.lo) + slack\n"
        ),
        new=(
            "            Interval(self.error) * 0.0 * (Interval(values.hi) - "
            "values.lo) + slack\n"
        ),
        tests=("test_invariant_densities",),
        origin="negative control of ADR-0648",
        meaning="means have no error from the density",
    ),
    Mutant(
        name="metastable_bound_without_symmetric_part",
        path="uncertis/dynamics/operators/partitions.py",
        old=(
            "            0.5 * (roots[i] * rows[i][j] / roots[j] + roots[j] * "
            "rows[j][i] / roots[i])\n"
        ),
        new="            0.5 * (rows[i][j] + rows[j][i])\n",
        tests=(
            "test_dynamical_partitions.MetastableTests.test_bound_is_reached_without_memory",
        ),
        origin="negative control of ADR-0646",
        meaning="the stationary law is forgotten in the bound",
    ),
    Mutant(
        name="carleman_bound_with_half_of_the_squares",
        path="uncertis/dynamics/operators/carleman.py",
        old="        q = self.sizes[2] * radius * share\n",
        new="        q = 0.5 * self.sizes[2] * radius * share\n",
        tests=("test_carleman.BoundTests.test_scalar_equation",),
        origin="negative control of ADR-0649",
        meaning="the nonlinear part counts half",
    ),
    Mutant(
        name="carleman_cut_without_the_outside",
        path="uncertis/dynamics/operators/carleman.py",
        old="                    if m != 1 and j + m - 1 > n\n",
        new="                    if m != 1 and j + m - 1 > n + 1\n",
        tests=("test_carleman",),
        origin="negative control of ADR-0649",
        meaning="terms just beyond the order are ignored",
    ),
    Mutant(
        name="lyapunov_factor_without_the_update",
        path="uncertis/numerics/matrix_equations/dense.py",
        old="            w[i][width - 1] += rate * v[i]\n",
        new="            w[i][width - 1] += 0.0 * v[i]\n",
        tests=("test_matrix_equations.FactorTests.test_against_exact_solutions",),
        origin="negative control of ADR-0650",
        meaning="the remainder of the right-hand side is not reduced",
    ),
    Mutant(
        name="decay_rate_without_the_guard_of_the_turning_part",
        path="uncertis/numerics/matrix_equations/coercivity.py",
        old="    return sparse_add(state, turned, alpha=-0.5, beta=-0.5)\n",
        new="    return sparse_add(state, turned, alpha=-1.0, beta=0.0)\n",
        tests=("test_matrix_equations.DecayTests",),
        origin="negative control of ADR-0650",
        meaning="the matrix is taken for its even part",
    ),
    Mutant(
        name="decay_rate_that_is_only_an_estimate",
        path="uncertis/numerics/matrix_equations/_definite.py",
        old=(
            "        if _positive(matrix, weights, bound, factor):\n            return "
            "bound\n"
        ),
        new="        if bound > 0.0:\n            return estimate * (1.0 + loss)\n",
        tests=("test_matrix_equations.DecayTests.test_rod",),
        origin="negative control of ADR-0650",
        meaning="the rate is not proved",
    ),
    Mutant(
        name="low_rank_residual_without_the_gaps",
        path="uncertis/numerics/matrix_equations/low_rank.py",
        old="        self.doubt += 2.0 * lost * added\n",
        new="        self.doubt += 0.0 * lost * added\n",
        tests=("test_matrix_equations.LowRankTests",),
        origin="negative control of ADR-0650",
        meaning="inexact linear solutions are believed",
    ),
    Mutant(
        name="low_rank_weight_without_the_control",
        path="uncertis/numerics/matrix_equations/low_rank.py",
        old=(
            "            [math.fsum(row[i] * row[j] for row in through) for j in "
            "range(width)]\n"
        ),
        new=(
            "            [0.0 * math.fsum(row[i] * row[j] for row in through) for j in "
            "range(width)]\n"
        ),
        tests=("test_matrix_equations.RiccatiTests.test_against_full_solver",),
        origin="negative control of ADR-0650",
        meaning="the quadratic term is missing",
    ),
    Mutant(
        name="low_rank_error_with_twice_the_rate",
        path="uncertis/numerics/matrix_equations/low_rank.py",
        old="            return (1.0 + 1e-9) / (2.0 * rate)\n",
        new="            return (1.0 + 1e-9) / (4.0 * rate)\n",
        tests=("test_matrix_equations.LowRankTests",),
        origin="negative control of ADR-0650",
        meaning="the bound of the error is half of the right one",
    ),
    Mutant(
        name="riccati_error_of_the_open_system",
        path="uncertis/numerics/matrix_equations/low_rank.py",
        old="        return (1.0 + strength * height / rate) / left * (1.0 + 1e-9)\n",
        new="        return 0.5 / rate * 1e-3\n",
        tests=("test_matrix_equations.RiccatiTests",),
        origin="negative control of ADR-0650",
        meaning="the cost of the computed feedback is not bounded",
    ),
    Mutant(
        name="shifts_at_the_arithmetic_mean",
        path="uncertis/numerics/matrix_equations/shifted.py",
        old="    found = [math.sqrt(pairs[-1][0] * pairs[-1][1])]\n",
        new="    found = [0.5 * (pairs[-1][0] + pairs[0][1])]\n",
        tests=("test_matrix_equations.ShiftTests.test_best_numbers_for_an_interval",),
        origin="negative control of ADR-0650",
        meaning="the shifts are not the best ones",
    ),
    Mutant(
        name="static_factor_transposed_like_the_matrix",
        path="uncertis/numerics/matrix_equations/_static.py",
        old=(
            "        first, second = (self.up, self.low) if turned else (self.low, "
            "self.up)\n"
        ),
        new="        first, second = (self.low, self.up)\n",
        tests=("test_matrix_equations.ShiftTests.test_factors_without_exchanges",),
        origin="negative control of ADR-0650",
        meaning="the transposed system is solved with the matrix itself",
    ),
    Mutant(
        name="projection_error_without_the_outputs",
        path="uncertis/dynamics/reduction/projection.py",
        old="    gain = gain_in * gain_out + state_out * inside + blurred * state_in\n",
        new=(
            "    gain = gain_in * gain_out * 1e-3 + state_out * inside + blurred * "
            "state_in\n"
        ),
        tests=("test_model_reduction.SparseTests.test_projection_on_given_functions",),
        origin="negative control of ADR-0652",
        meaning="the bound is a thousandth of the product",
    ),
    Mutant(
        name="balanced_bound_without_the_factor_two",
        path="uncertis/dynamics/reduction/balancing.py",
        old=(
            "    tails = [2.0 * math.fsum(values[k:]) for k in range(len(values) + "
            "1)]\n"
        ),
        new=(
            "    tails = [1.0 * math.fsum(values[k:]) for k in range(len(values) + "
            "1)]\n"
        ),
        tests=("test_model_reduction.BalancedTests",),
        origin="negative control of ADR-0652",
        meaning="the sum of the singular values is taken for the bound",
    ),
    Mutant(
        name="balanced_steady_without_the_direct_part",
        path="uncertis/dynamics/reduction/balancing.py",
        old="        [row[keep:] for row in lower],\n",
        new="        [[0.0 * v for v in row[keep:]] for row in lower],\n",
        tests=("test_model_reduction.BalancedTests",),
        origin="negative control of ADR-0652",
        meaning="the response to constant inputs is not kept",
    ),
    Mutant(
        name="noise_of_the_difference_without_the_small_model",
        path="uncertis/dynamics/reduction/balancing.py",
        old="        row = [*p, *(-v for v in q)]\n",
        new="        row = [*p, *(0.0 * v for v in q)]\n",
        tests=("test_model_reduction.SparseTests.test_noise_of_the_difference",),
        origin="negative control of ADR-0652",
        meaning="the deviation of the full output is given",
    ),
    Mutant(
        name="integral_equation_that_ignores_the_rest_of_the_kernel",
        path="uncertis/numerics/integral_equations/kernels.py",
        old="        total = Interval(rest) + spread * s.height(series)\n",
        new="        total = Interval(rest) + 0.0 * spread * s.height(series)\n",
        tests=("test_integral_equations.SmoothKernelTests",),
        origin="negative control of ADR-0653",
        meaning="the bound only knows the error of the right-hand side",
    ),
    Mutant(
        name="fredholm_determinant_without_the_rest_of_the_kernel",
        path="uncertis/numerics/integral_equations/kernels.py",
        old="        moved = small * (1.0 + abs(c) * resolvent)\n",
        new="        moved = 0.0 * small * (1.0 + abs(c) * resolvent)\n",
        tests=(
            "test_integral_equations.SmoothKernelTests.test_error_covers_a_coarse_expansion",
        ),
        origin="negative control of ADR-0653",
        meaning="the interval is that of the short sum",
    ),
    Mutant(
        name="kernel_eigenvalues_without_the_rest_of_the_kernel",
        path="uncertis/numerics/integral_equations/kernels.py",
        old=(
            "        radius = _sqrt(blur) + _spectral_error(middle, values, vectors) + "
            "room\n"
        ),
        new=(
            "        radius = _sqrt(blur) + _spectral_error(middle, values, vectors) + "
            "0.0 * room\n"
        ),
        tests=(
            "test_integral_equations.SmoothKernelTests.test_error_covers_a_coarse_expansion",
        ),
        origin="negative control of ADR-0653",
        meaning="the interval is that of the short sum",
    ),
    Mutant(
        name="volterra_residual_taken_for_the_error",
        path="uncertis/numerics/integral_equations/memory.py",
        old="            self.interval, (total * self._growth(c)).hi, tuple(series)\n",
        new="            self.interval, (total * 0.1).hi, tuple(series)\n",
        tests=(
            "test_integral_equations.MemoryKernelTests.test_bound_does_not_trust_the_solver",
        ),
        origin="negative control of ADR-0653",
        meaning="the error does not grow with the memory",
    ),
    Mutant(
        name="split_kernel_determinant_without_the_second_trace",
        path="uncertis/numerics/integral_equations/sampled.py",
        old=(
            "        rest = -c * (self.traces[0] - first) - 0.5 * c * c * "
            "(self.traces[1] - second)\n"
        ),
        new="        rest = -c * (self.traces[0] - first) * 1.01 + 0.0 * second\n",
        tests=("test_integral_equations.SampledKernelTests.test_brownian_motion",),
        origin="negative control of ADR-0653",
        meaning="the correction for the rest is off by one percent",
    ),
    Mutant(
        name="volterra_weight_without_the_grading",
        path="uncertis/numerics/integral_equations/volterra.py",
        old=(
            "        w / (1.0 + p) * q * r ** (q - 1) * math.fsum(r**k for k in "
            "range(q)) ** p\n"
        ),
        new=(
            "        w / (1.0 + p) * q * r ** (q - 1) * math.fsum(r**k for k in "
            "range(1)) ** p\n"
        ),
        tests=("test_integral_equations.VolterraTests.test_equation_of_abel",),
        origin="negative control of ADR-0654",
        meaning="the change of variables lacks a factor",
    ),
    Mutant(
        name="gauss_rule_with_a_shifted_diagonal",
        path="uncertis/numerics/quadrature/gauss.py",
        old=(
            "        -p * p / ((2.0 * k + p) * (2.0 * k + p + 2.0)) for k in range(1, "
            "count)\n"
        ),
        new=(
            "        p * p / ((2.0 * k + p) * (2.0 * k + p + 2.0)) for k in range(1, "
            "count)\n"
        ),
        tests=("test_integral_equations.GaussRuleTests",),
        origin="negative control of ADR-0653",
        meaning="the sign of the recurrence is wrong",
    ),
    Mutant(
        name="tracy_widom_density_without_the_trace",
        path="uncertis/stats/multivariate/tracy_widom.py",
        old="    return minus, _airy(x) + first, both, second\n",
        new="    return minus, first, both, second\n",
        tests=(
            "test_largest_eigenvalue_laws.TracyWidomTests.test_density_is_the_slope",
        ),
        origin="negative control of ADR-0655",
        meaning="the slope lacks the kernel at its lower end",
    ),
    Mutant(
        name="tracy_widom_tail_as_a_difference",
        path="uncertis/stats/multivariate/tracy_widom.py",
        old=(
            "            return math.exp(minus), -math.expm1(minus), 0.5 * first * "
            "math.exp(minus)\n"
        ),
        new=(
            "            return math.exp(minus), 1.0 - math.exp(minus), 0.5 * first * "
            "math.exp(minus)\n"
        ),
        tests=("test_largest_eigenvalue_laws.TracyWidomTests.test_reference_values",),
        origin="negative control of ADR-0655",
        meaning="small probabilities lose their digits",
    ),
    Mutant(
        name="largest_eigenvalue_test_with_the_other_tail",
        path="uncertis/stats/multivariate/tracy_widom.py",
        old="    return LargestEigenvalueTest(statistic, law.sf(statistic), limit)\n",
        new="    return LargestEigenvalueTest(statistic, law.cdf(statistic), limit)\n",
        tests=("test_largest_eigenvalue_laws.LargestEigenvalueTests",),
        origin="negative control of ADR-0655",
        meaning="large eigenvalues look like noise",
    ),
    Mutant(
        name="energy_of_a_process_without_the_rest",
        path="uncertis/stats/processes/quadratic_functionals.py",
        old=(
            "        self._terms += _rest(max(one, 0.0), max(two, 0.0), "
            "len(self.weights))\n"
        ),
        new="        self._terms += _rest(0.0, max(two, 0.0), len(self.weights))\n",
        tests=("test_path_laws.SquaredPathLawTests",),
        origin="negative control of ADR-0655",
        meaning="the sum of the weights is too small",
    ),
    Mutant(
        name="first_passage_with_a_double_drift_term",
        path="uncertis/stats/processes/first_passage.py",
        old="            factor = 0.5 * (rate - (level - y) / lag)\n",
        new="            factor = 0.5 * (2.0 * rate - (level - y) / lag)\n",
        tests=("test_path_laws.FirstPassageTests",),
        origin="negative control of ADR-0654",
        meaning="the limit moves twice as fast in the kernel",
    ),
    Mutant(
        name="first_passage_without_its_error",
        path="uncertis/stats/processes/first_passage.py",
        old=(
            "    found = FirstPassage(end, solution.error * top, 0.0, solution, "
            "envelope)\n"
        ),
        new=(
            "    found = FirstPassage(end, 1e-3 * solution.error * top, 0.0, solution, "
            "envelope)\n"
        ),
        tests=(
            "test_path_laws.FirstPassageTests.test_coarse_solution_reports_its_error",
        ),
        origin="negative control of ADR-0654",
        meaning="a coarse density looks exact",
    ),
    Mutant(
        name="memory_without_the_rest_of_the_kernel",
        path="uncertis/numerics/integral_equations/memory.py",
        old="        total = total + abs(c) * self._length * self.error * size\n",
        new="        total = total + 0.0 * abs(c) * self._length * self.error * size\n",
        tests=(
            "test_integral_equations.MemoryKernelTests.test_error_covers_the_part_outside_of_the_sum",
        ),
        origin="negative control of ADR-0653",
        meaning="the bound is that of the short sum",
    ),
    Mutant(
        name="memory_integral_without_the_halved_constant",
        path="uncertis/numerics/integral_equations/memory.py",
        old=(
            "            found[j] += share * math.comb(2 * m, m - j) * (2 if j else "
            "1)\n"
        ),
        new="            found[j] += share * math.comb(2 * m, m - j) * 2\n",
        tests=(
            "test_integral_equations.MemoryKernelTests.test_solution_is_inside_the_enclosure",
        ),
        origin="negative control of ADR-0653",
        meaning="the powers have a wrong constant term",
    ),
    Mutant(
        name="range_from_one_corner",
        path="uncertis/numerics/tensor/enclosures.py",
        old="        for signs in product((-1.0, 1.0), repeat=len(moving)):\n",
        new="        for signs in product((1.0,), repeat=len(moving)):\n",
        tests=("test_train_models.RangeTests",),
        origin="negative control of ADR-0653",
        meaning="only one corner of the box is used",
    ),
    Mutant(
        name="support_without_the_slack_of_the_conditions",
        path="uncertis/numerics/sets/constrained.py",
        old=(
            "            s * abs(v) * (1.0 + 4.0 * _UNIT) for s, v in zip(self.slack, "
            "y, strict=True)\n"
        ),
        new=(
            "            0.0 * s * abs(v) for s, v in zip(self.slack, y, strict=True)\n"
        ),
        tests=("test_convex_sets.ConstrainedZonotopeTests",),
        origin="negative control of ADR-0656",
        meaning="a half-space cuts too much away",
    ),
    Mutant(
        name="intersection_with_the_wrong_offset",
        path="uncertis/numerics/sets/constrained.py",
        old="            levels.append(b - a)\n",
        new="            levels.append(a - b)\n",
        tests=("test_convex_sets.ConstrainedZonotopeTests",),
        origin="negative control of ADR-0656",
        meaning="the second set is mirrored",
    ),
    Mutant(
        name="reduced_set_called_exact",
        path="uncertis/numerics/sets/constrained.py",
        old="        return replace(found, relation=self.relation & Relation.OUTER)\n",
        new="        return replace(found, relation=self.relation)\n",
        tests=("test_convex_sets.ConstrainedZonotopeTests.test_reductions_are_larger",),
        origin="negative control of ADR-0656",
        meaning="a larger set is presented as the exact one",
    ),
    Mutant(
        name="dropped_generators_leave_half_of_their_box",
        path="uncertis/numerics/sets/constrained.py",
        old=(
            "                _total((p, *(abs(self.generators[k][i]) for k in gone)))\n"
        ),
        new=(
            "                _total((p, *(0.5 * abs(self.generators[k][i]) for k in "
            "gone)))\n"
        ),
        tests=("test_convex_sets.ConstrainedZonotopeTests.test_reductions_are_larger",),
        origin="negative control of ADR-0656",
        meaning="the simpler set does not contain the old one",
    ),
    Mutant(
        name="solved_condition_without_its_slack",
        path="uncertis/numerics/sets/constrained.py",
        old="                fresh = [r * self.slack[i] for r in ratio]\n",
        new="                fresh = [0.0 * r * self.slack[i] for r in ratio]\n",
        tests=("test_convex_sets.ConstrainedZonotopeTests.test_reductions_are_larger",),
        origin="negative control of ADR-0656",
        meaning="an inequality is used as an equation",
    ),
    Mutant(
        name="box_that_grows_under_turns",
        path="uncertis/numerics/sets/constrained.py",
        old="        if max(self.padding) > 1e-10 * size:\n",
        new="        if max(self.padding) > 1e10 * size:\n",
        tests=("test_convex_sets.ConstrainedZonotopeTests.test_rounding_goes_outward",),
        origin="negative control of ADR-0656",
        meaning="rounding errors are enclosed in a new box after every turn",
    ),
    Mutant(
        name="points_accepted_without_a_proof",
        path="uncertis/numerics/sets/constrained.py",
        old="        if chosen is None:\n            return False\n",
        new="        if chosen is None:\n            return True\n",
        tests=("test_convex_sets.ConstrainedZonotopeTests",),
        origin="negative control of ADR-0656",
        meaning="a point outside of a flat set is taken for one inside",
    ),
    Mutant(
        name="sum_of_ellipsoids_without_the_factor",
        path="uncertis/numerics/sets/ellipsoid.py",
        old=(
            "            [_sum(total / w * e.shape[i][j] for w, e in used) for j in "
            "range(n)]\n"
        ),
        new=(
            "            [_sum(Interval(1.0) * e.shape[i][j] for _, e in used) for j "
            "in range(n)]\n"
        ),
        tests=("test_convex_sets.EllipsoidTests.test_sums_are_covered",),
        origin="negative control of ADR-0656",
        meaning="the matrices are added as if the sets were independent errors",
    ),
    Mutant(
        name="common_points_of_ellipsoids_scaled_twice",
        path="uncertis/numerics/sets/ellipsoid.py",
        old="        rest = 1.0 - s * (1.0 - s) * inner\n",
        new="        rest = 1.0 - 2.0 * s * (1.0 - s) * inner\n",
        tests=("test_convex_sets.EllipsoidTests.test_common_points_are_covered",),
        origin="negative control of ADR-0656",
        meaning="common points are cut off",
    ),
    Mutant(
        name="controllable_sets_without_the_input",
        path="uncertis/dynamics/reachability/linear.py",
        old="    joined = [[*a, *b] for a, b in zip(rows, columns, strict=True)]\n",
        new=(
            "    joined = [[*a, *(0.0 * v for v in b)] for a, b in zip(rows, columns, "
            "strict=True)]\n"
        ),
        tests=("test_reachability.LinearSetTests",),
        origin="negative control of ADR-0657",
        meaning="the target has to be reached without thrust",
    ),
    Mutant(
        name="largest_region_without_the_disturbance",
        path="uncertis/dynamics/reachability/invariant.py",
        old="            level = k - loss - blur - 1e-12 * (abs(k) + abs(loss))\n",
        new=(
            "            level = k - 0.0 * loss - blur - 1e-12 * (abs(k) + abs(loss))\n"
        ),
        tests=("test_reachability.InvariantTests.test_largest_region",),
        origin="negative control of ADR-0658",
        meaning="limits hold without disturbances only",
    ),
    Mutant(
        name="smallest_set_without_the_past",
        path="uncertis/dynamics/reachability/invariant.py",
        old="    region = SumOfImages((*parts, (None, ball)))\n",
        new="    region = SumOfImages((*parts[:2], (None, ball)))\n",
        tests=(
            "test_reachability.InvariantTests.test_smallest_set_against_the_series",
        ),
        origin="negative control of ADR-0658",
        meaning="only the last two disturbances count",
    ),
    Mutant(
        name="excess_of_half_a_ball",
        path="uncertis/dynamics/reachability/invariant.py",
        old="        return 2.0 * self.region.parts[-1][1].support(direction)\n",
        new="        return 0.5 * self.region.parts[-1][1].support(direction)\n",
        tests=(
            "test_reachability.InvariantTests.test_smallest_set_against_the_series",
        ),
        origin="negative control of ADR-0658",
        meaning="the set is said to be closer to the smallest one than it is",
    ),
    Mutant(
        name="safety_from_the_final_time_only",
        path="uncertis/dynamics/reachability/nonlinear.py",
        old=(
            "    return tuple((s.start, s.end, tuple(s.enclosure)) for s in "
            "flow.segments)\n"
        ),
        new=(
            "    return tuple((s.start, s.end, tuple(s.enclosure)) for s in "
            "flow.segments[-1:])\n"
        ),
        tests=("test_reachability.NonlinearTests",),
        origin="negative control of ADR-0657",
        meaning="a region that is crossed on the way is not seen",
    ),
    Mutant(
        name="witness_that_meets_one_condition",
        path="uncertis/dynamics/reachability/nonlinear.py",
        old=(
            "        return all(v.lo >= 0.0 for v in found), [v.midpoint for v in "
            "found]\n"
        ),
        new=(
            "        return any(v.lo >= 0.0 for v in found), [v.midpoint for v in "
            "found]\n"
        ),
        tests=("test_reachability.NonlinearTests",),
        origin="negative control of ADR-0657",
        meaning="a state outside of the region is reported as unsafe",
    ),
    Mutant(
        name="tube_that_ignores_how_solutions_separate",
        path="uncertis/dynamics/reachability/nonlinear.py",
        old="            rate = norm.growth(matrix)\n",
        new="            rate = min(norm.growth(matrix), -1.0)\n",
        tests=("test_reachability.NonlinearTests",),
        origin="negative control of ADR-0657",
        meaning="forces are forgotten too fast",
    ),
    Mutant(
        name="barrier_that_need_not_be_about_the_system",
        path="uncertis/dynamics/barriers.py",
        old="            and _proves(self.falling, -rate, self.region)\n",
        new="            and self.falling.verify()\n",
        tests=("test_barriers.BarrierTests.test_wrong_proofs_are_rejected",),
        origin="negative control of ADR-0659",
        meaning="a proof for another system is accepted",
    ),
    Mutant(
        name="barrier_without_borders_holds_forever",
        path="uncertis/dynamics/barriers.py",
        old=(
            "        return len(self.border) == len(_of_states(self.region, "
            "len(self.rates)))\n"
        ),
        new=(
            "        return len(self.border) <= len(_of_states(self.region, "
            "len(self.rates)))\n"
        ),
        tests=("test_barriers.BarrierTests",),
        origin="negative control of ADR-0659",
        meaning="the end of the examined region is forgotten",
    ),
    Mutant(
        name="mean_rate_without_the_noise",
        path="uncertis/dynamics/barriers.py",
        old="            total = total + slope.derivative(j) * v * Fraction(1, 2)\n",
        new="            total = total + slope.derivative(j) * v * Fraction(0)\n",
        tests=("test_barriers.ReachProbabilityTests",),
        origin="negative control of ADR-0659",
        meaning="the bound is that of a system without noise",
    ),
    Mutant(
        name="probability_bound_without_the_time",
        path="uncertis/dynamics/barriers.py",
        old="        limit = min(at_start + growth * self.span, Fraction(1))\n",
        new="        limit = min(at_start + growth * 0, Fraction(1))\n",
        tests=("test_barriers.ReachProbabilityTests",),
        origin="negative control of ADR-0659",
        meaning="the bound does not grow with the duration",
    ),
    Mutant(
        name="filter_that_sees_unknown_speeds_too_late",
        path="uncertis/dynamics/control/safety_filter.py",
        old="            return change - self._loss(slope)\n",
        new="            return change - 0.0 * self._loss(slope)\n",
        tests=(
            "test_barriers.SafetyFilterTests.test_unknown_speed_with_an_acceleration_as_the_input",
        ),
        origin="negative control of ADR-0659",
        meaning="an unknown vector counts in the last derivative only",
    ),
    Mutant(
        name="filter_with_the_wrong_side_of_the_limit",
        path="uncertis/dynamics/control/safety_filter.py",
        old=(
            "                    levels.append(room + self.rate * value - "
            "self._loss(slope))\n"
        ),
        new=(
            "                    levels.append(room - self.rate * value - "
            "self._loss(slope))\n"
        ),
        tests=("test_barriers.SafetyFilterTests",),
        origin="negative control of ADR-0659",
        meaning="the limit is approached only from outside",
    ),
    Mutant(
        name="worst_force_that_never_changes_its_sign",
        path="uncertis/dynamics/reachability/worst_case.py",
        old="        if abs(local[0]) >= others:\n",
        new="        if abs(local[0]) >= 0.0 * others:\n",
        tests=("test_reachability.WorstCaseTests.test_closed_forms",),
        origin="negative control of ADR-0657",
        meaning="the force pushes in one direction during a step",
    ),
    Mutant(
        name="time_without_end_cut_off",
        path="uncertis/dynamics/reachability/worst_case.py",
        old="        final = state.gathered + state.drifted + state.blur + rest[0]\n",
        new=(
            "        final = state.gathered + state.drifted + state.blur + 0.0 * "
            "rest[0]\n"
        ),
        tests=("test_reachability.WorstCaseTests.test_closed_forms",),
        origin="negative control of ADR-0657",
        meaning="what happens after the last step is not counted",
    ),
    Mutant(
        name="peak_at_the_ends_of_the_steps",
        path="uncertis/dynamics/reachability/worst_case.py",
        old="        peak = _peak(system, steps, tolerance)\n",
        new="        peak = max(largest)\n",
        tests=("test_reachability.WorstCaseTests.test_peak_between_the_ends",),
        origin="negative control of ADR-0657",
        meaning="the largest value between two steps is missed",
    ),
    Mutant(
        name="omitted_waves_without_a_bound",
        path="uncertis/dynamics/stochastic/fields.py",
        old="        return min(self._beyond(modes, r) for r in powers if r >= 0.0)\n",
        new=(
            "        return 0.0 * min(self._beyond(modes, r) for r in powers if r >= "
            "0.0)\n"
        ),
        tests=("test_fields_with_noise.LawTests",),
        origin="negative control of ADR-0660",
        meaning="a short sum is presented as the variance",
    ),
    Mutant(
        name="omitted_waves_in_one_direction",
        path="uncertis/dynamics/stochastic/fields.py",
        old="        sides = range(len(self.lengths))\n",
        new="        sides = range(1)\n",
        tests=("test_fields_with_noise.LawTests.test_bound_of_the_omitted_functions",),
        origin="negative control of ADR-0660",
        meaning="only waves along the first side are counted",
    ),
    Mutant(
        name="noise_taken_for_a_constant_force",
        path="uncertis/dynamics/stochastic/fields.py",
        old="        return noise / (2.0 * rate)\n",
        new="        return noise / (rate * rate)\n",
        tests=("test_fields_with_noise.LawTests.test_covariance_of_a_rod",),
        origin="negative control of ADR-0660",
        meaning="the variance is that of a force that does not change",
    ),
    Mutant(
        name="white_noise_on_a_plate_accepted",
        path="uncertis/dynamics/stochastic/fields.py",
        old="        return self._room > 0.0\n",
        new="        return self._room > -1.0\n",
        tests=("test_fields_with_noise.LawTests.test_fields_without_values",),
        origin="negative control of ADR-0660",
        meaning="an infinite variance is reported as a number",
    ),
    Mutant(
        name="sensors_without_the_noise_between_readings",
        path="uncertis/dynamics/stochastic/fields.py",
        old="                    cover[i][i] += _variance(*spectrum[i], gap)\n",
        new="                    cover[i][i] += 0.0 * _variance(*spectrum[i], gap)\n",
        tests=("test_fields_with_noise.LikelihoodTests",),
        origin="negative control of ADR-0660",
        meaning="the field is thought to be known after the first readings",
    ),
    Mutant(
        name="sensors_that_ignore_the_omitted_waves",
        path="uncertis/dynamics/stochastic/fields.py",
        old="                whole = noise + more\n",
        new="                whole = noise + 0.0 * more\n",
        tests=(
            "test_fields_with_noise.LikelihoodTests.test_omitted_functions_count_as_errors",
        ),
        origin="negative control of ADR-0660",
        meaning="fine waves are taken for an effect of the parameters",
    ),
    Mutant(
        name="reaction_that_is_not_damped",
        path="uncertis/dynamics/stochastic/fields.py",
        old=(
            "            [-math.expm1(-a * h) / a if a * h > 1e-300 else h for a, _ in "
            "spectrum]\n"
        ),
        new="            [h if a * h > 1e-300 else h for a, _ in spectrum]\n",
        tests=(
            "test_fields_with_noise.PathTests.test_constant_source_has_no_error_in_time",
        ),
        origin="negative control of ADR-0660",
        meaning="the source acts as if nothing decayed during the step",
    ),
    Mutant(
        name="coarse_paths_with_other_noise",
        path="uncertis/dynamics/stochastic/fields.py",
        old=(
            "        both = first * (small.fade if intensity is None else 1.0) + "
            "second\n"
        ),
        new="        both = second * 1.4142135623730951\n",
        tests=("test_fields_with_noise.PathTests.test_order_of_the_time_step",),
        origin="negative control of ADR-0660",
        meaning="the pairs of paths have nothing in common",
    ),
    Mutant(
        name="system_without_the_second_derivative",
        path="uncertis/dynamics/symmetry/systems.py",
        old="                        total = total + entry * second * Fraction(1, 2)\n",
        new="                        total = total + entry * second * Fraction(0)\n",
        tests=(
            "test_symmetry_of_systems.ClosedObservablesTests.test_square_root_diffusion",
        ),
        origin="negative control of ADR-0661",
        meaning="noise does not change mean values of curved functions",
    ),
    Mutant(
        name="root_with_the_derivative_of_a_square",
        path="uncertis/dynamics/symmetry/systems.py",
        old=(
            "            outer = own ** (item.degree + 1) * Fraction(-1, item.degree)\n"
        ),
        new="            outer = own**item.degree * Fraction(-1, item.degree)\n",
        tests=(
            "test_symmetry_of_systems.PolynomialFormTests.test_rates_of_all_functions",
            "test_symmetry_of_systems.ConservedQuantityTests.test_kepler",
        ),
        origin="negative control of ADR-0661",
        meaning="the variable for a root moves with a wrong rate",
    ),
    Mutant(
        name="root_of_a_square_taken_for_the_variable",
        path="uncertis/dynamics/symmetry/_lifting.py",
        old="            odd = e.denominator > 1 or e.numerator % 2 == 1\n",
        new="            odd = True\n",
        tests=(
            "test_symmetry_of_systems.PolynomialFormTests.test_root_of_a_square_is_not_the_variable",
        ),
        origin="negative control of ADR-0661",
        meaning="the root of an even power loses its sign",
    ),
    Mutant(
        name="sine_of_a_sum_without_the_second_term",
        path="uncertis/dynamics/symmetry/_lifting.py",
        old="                    _plus(_times(sine, c), _times(cosine, s)),\n",
        new="                    _plus(_times(sine, c), s),\n",
        tests=("test_symmetry_of_systems.PolynomialFormTests",),
        origin="negative control of ADR-0661",
        meaning="the addition theorem is used for small angles only",
    ),
    Mutant(
        name="closed_set_after_one_step",
        path="uncertis/dynamics/symmetry/observables.py",
        old=(
            "        if len(kept) == len(pivots):\n            break\n        smaller "
            "= Echelon(size)\n"
        ),
        new=(
            "        if len(kept) == len(pivots) or len(pivots) < size:\n            "
            "break\n        smaller = Echelon(size)\n"
        ),
        tests=("test_symmetry_of_systems.ClosedObservablesTests",),
        origin="negative control of ADR-0661",
        meaning="functions whose rate leaves the set later are kept",
    ),
    Mutant(
        name="mean_values_without_the_start_error",
        path="uncertis/dynamics/symmetry/observables.py",
        old=(
            "                sum((abs(w) * r for w, (_, r) in zip(row, values, "
            "strict=True)), _ZERO)\n                + slip * most,\n"
        ),
        new="                slip * 0 * most,\n",
        tests=(
            "test_symmetry_of_systems.ClosedObservablesTests.test_start_with_an_enclosure",
        ),
        origin="negative control of ADR-0661",
        meaning="the error of the start is not reported",
    ),
    Mutant(
        name="exponential_without_the_rest",
        path="uncertis/dynamics/symmetry/_exponential.py",
        old=(
            "            rest = (1.0 + single) * ratio / (1.0 - ratio)\n            "
            "return total, Fraction((summed + rest) * (1.0 + 1e-12))\n"
        ),
        new="            return total, Fraction(0)\n",
        tests=("test_symmetry_of_systems.ExponentialTests",),
        origin="negative control of ADR-0661",
        meaning="a finite sum is presented as exact",
    ),
    Mutant(
        name="exponential_with_a_square_too_few",
        path="uncertis/dynamics/symmetry/_exponential.py",
        old="        for _ in range(turns):\n",
        new="        for _ in range(turns - 1):\n",
        tests=("test_symmetry_of_systems.ExponentialTests.test_many_turns",),
        origin="negative control of ADR-0661",
        meaning="one square too few",
    ),
    Mutant(
        name="products_listed_as_new_quantities",
        path="uncertis/dynamics/symmetry/conserved.py",
        old="        if known.contains(row):\n            continue\n        found",
        # The constant still has to be left out: its products never end.
        new="        if value.degree == 0:\n            continue\n        found",
        tests=(
            "test_symmetry_of_systems.ConservedQuantityTests.test_powers_of_the_energy_are_not_new",
        ),
        origin="negative control of ADR-0661",
        meaning="the square of the energy counts as a new quantity",
    ),
    Mutant(
        name="logarithm_without_its_factor",
        path="uncertis/dynamics/symmetry/conserved.py",
        old="            found.append((Polynomial.variable(size, place), quotient))\n",
        new=(
            "            found.append((Polynomial.variable(size, place), quotient + "
            "quotient))\n"
        ),
        tests=("test_symmetry_of_systems.ConservedQuantityTests.test_logarithms",),
        origin="negative control of ADR-0661",
        meaning="a quantity with a logarithm is not conserved",
    ),
    Mutant(
        name="independent_quantities_counted_by_number",
        path="uncertis/dynamics/symmetry/conserved.py",
        old="        best = max(best, _modular_rank(rows))\n",
        new="        best = max(best, len(rows))\n",
        tests=("test_symmetry_of_systems.ConservedQuantityTests.test_kepler",),
        origin="negative control of ADR-0661",
        meaning="seven quantities of the motion around a center pass for independent",
    ),
    Mutant(
        name="symmetry_without_the_moving_frame",
        path="uncertis/dynamics/symmetry/fields.py",
        old="                value = -(slopes[i][j] * monomial)\n",
        new="                value = slopes[i][j] * monomial\n",
        tests=(
            "test_symmetry_of_systems.SymmetryTests.test_third_law_of_kepler",
            "test_symmetry_of_systems.SymmetryTests.test_linear_systems",
        ),
        origin="negative control of ADR-0661",
        meaning="the bracket has a wrong sign",
    ),
    Mutant(
        name="signs_that_ignore_the_state_itself",
        path="uncertis/dynamics/symmetry/fields.py",
        old="            rows.append(bits ^ (1 << place) ^ (1 << size))\n",
        new="            rows.append(bits ^ (1 << size))\n",
        tests=(
            "test_symmetry_of_systems.SymmetryTests.test_signs_against_all_patterns",
        ),
        origin="negative control of ADR-0661",
        meaning="a mirrored state is thought to have unchanged rates",
    ),
    Mutant(
        name="even_function_that_passes_a_sign_on",
        path="uncertis/dynamics/symmetry/fields.py",
        old=(
            "    if item.kind in (\"cos\", \"log\"):\n        return [own, *(bits ^ "
            "first[0] for bits in first)]\n"
        ),
        new=(
            "    if item.kind in (\"cos\", \"log\"):\n        return [bits ^ own for "
            "bits in first]\n"
        ),
        tests=(
            "test_symmetry_of_systems.SymmetryTests.test_signs_against_all_patterns",
        ),
        origin="negative control of ADR-0661",
        meaning="the cosine changes its sign with the angle",
    ),
    Mutant(
        name="bracket_without_the_identity_of_jacobi",
        path="uncertis/dynamics/symmetry/brackets.py",
        old=(
            "            if total.coefficients:\n                raise ValueError(\n   "
            "                 \"the identity of Jacobi fails for \"\n"
        ),
        new=(
            "            if total.coefficients and False:\n                raise "
            "ValueError(\n                    \"the identity of Jacobi fails for \"\n"
        ),
        tests=("test_symmetry_of_systems.PoissonTests.test_wrong_brackets",),
        origin="negative control of ADR-0661",
        meaning="any antisymmetric matrix is accepted as a bracket",
    ),
    Mutant(
        name="names_without_the_center",
        path="uncertis/numerics/lie/roots.py",
        old=(
            "    if name == \"so(3)\" and center == 0 and parts.radical_kind == "
            "\"abelian\":\n"
        ),
        new="    if name == \"so(3)\" and parts.radical_kind == \"abelian\":\n",
        tests=("test_lie_algebras.StructureTests.test_familiar_names",),
        origin="negative control of ADR-0661",
        meaning="motions of space and vectors that commute get one name",
    ),
    Mutant(
        name="tube_without_the_residual",
        path="uncertis/dynamics/operators/predictor.py",
        old="            gains.append(_gathered(matrix, rest, h))\n",
        new="            gains.append(_gathered(matrix, [0.0 * r for r in rest], h))\n",
        tests=("test_lifted_predictor.PredictorTests.test_pendulum",),
        origin="negative control of ADR-0662",
        meaning="the lifted model is taken for exact",
    ),
    Mutant(
        name="tube_without_the_products_that_were_dropped",
        path="uncertis/dynamics/operators/predictor.py",
        old=(
            "                math.fsum((base, more, *(v * row[i] for v, row in "
            "left)))\n"
        ),
        new="                math.fsum((base, more))\n",
        tests=("test_lifted_predictor.PredictorTests.test_pendulum",),
        origin="negative control of ADR-0662",
        meaning="the residual of the inputs is forgotten",
    ),
    Mutant(
        name="tube_without_forces",
        path="uncertis/dynamics/operators/predictor.py",
        old=(
            "        extra = [math.fsum(map(mul, row, push)) for row in "
            "self.slope_sizes]\n"
        ),
        new=(
            "        extra = [0.0 * math.fsum(map(mul, row, push)) for row in "
            "self.slope_sizes]\n"
        ),
        tests=(
            "test_lifted_predictor.PredictorTests.test_forces_and_errors_of_the_start",
        ),
        origin="negative control of ADR-0662",
        meaning="an unknown force has no effect",
    ),
    Mutant(
        name="tube_without_the_error_of_the_start",
        path="uncertis/dynamics/operators/predictor.py",
        old="        columns = self._start_columns(x0, doubt)\n",
        new="        columns = self._start_columns(x0, [0.0] * len(doubt))\n",
        tests=(
            "test_lifted_predictor.PredictorTests.test_forces_and_errors_of_the_start",
        ),
        origin="negative control of ADR-0662",
        meaning="the measured state is taken for exact",
    ),
    Mutant(
        name="tube_outside_of_its_region",
        path="uncertis/dynamics/operators/predictor.py",
        old="            valid += inside\n",
        new="            valid += 1\n",
        tests=("test_lifted_predictor.PredictorTests.test_leaving_the_region",),
        origin="negative control of ADR-0662",
        meaning="residuals are used where they were not proved",
    ),
    Mutant(
        name="limits_checked_at_the_times_only",
        path="uncertis/dynamics/operators/predictor.py",
        old="            gaps.append(tuple(_SLACK * g for g in gap))\n",
        new="            gaps.append(tuple(0.0 * g for g in gap))\n",
        tests=("test_lifted_predictor.PredictorTests.test_values_between_the_times",),
        origin="negative control of ADR-0662",
        meaning="an overshoot between two times is not seen",
    ),
    Mutant(
        name="residual_at_the_middle_of_its_range",
        path="uncertis/dynamics/operators/predictor.py",
        old="    return float(value.bound().magnitude)\n",
        new="    return abs(float(value.bound().midpoint))\n",
        tests=("test_lifted_predictor.PredictorTests.test_residuals_are_bounds",),
        origin="negative control of ADR-0662",
        meaning="a typical residual is presented as the largest one",
    ),
    Mutant(
        name="every_plan_is_safe",
        path="uncertis/dynamics/operators/feedback.py",
        old="                sweep.tube.keeps(self.limits),\n",
        new="                True,\n",
        tests=(
            "test_lifted_predictor.ControllerTests.test_state_outside_of_the_limits",
        ),
        origin="negative control of ADR-0662",
        meaning="plans that break limits get a guarantee",
    ),
    Mutant(
        name="last_plan_from_its_beginning",
        path="uncertis/dynamics/operators/feedback.py",
        old="            return LiftedAction(plan.inputs[used], left, plan)\n",
        new="            return LiftedAction(plan.inputs[0], left, plan)\n",
        tests=("test_lifted_predictor.ControllerTests.test_last_plan_is_continued",),
        origin="negative control of ADR-0662",
        meaning="an old plan is repeated and not continued",
    ),
    Mutant(
        name="any_slope_leads_to_a_side",
        path="uncertis/numerics/topology/parts.py",
        old="                if a < b and (g.lo >= 0.0 or g.hi <= 0.0)\n",
        new="                if a < b\n",
        tests=("test_shape_of_sets.PartsTests.test_one_disc",),
        origin="negative control of ADR-0663",
        meaning="a set is pushed across a slope that changes its sign",
    ),
    Mutant(
        name="set_pushed_to_the_wrong_side",
        path="uncertis/numerics/topology/parts.py",
        old="(-g.mignitude * (b - a), j, a if g.lo >= 0.0 else b)\n",
        new="(-g.mignitude * (b - a), j, b if g.lo >= 0.0 else a)\n",
        tests=("test_shape_of_sets.PartsTests.test_one_disc",),
        origin="negative control of ADR-0663",
        meaning="the side with the larger values decides",
    ),
    Mutant(
        name="contacts_without_a_common_point",
        path="uncertis/numerics/topology/parts.py",
        old="        elif met:\n            groups.join(cell.place, other.place)\n",
        new=(
            "        elif met is not None:\n            groups.join(cell.place, "
            "other.place)\n"
        ),
        tests=("test_shape_of_sets.PartsTests.test_a_narrow_gap",),
        origin="negative control of ADR-0663",
        meaning="cells that touch are always one part",
    ),
    Mutant(
        name="open_contacts_are_forgotten",
        path="uncertis/numerics/topology/parts.py",
        old="        if met is None:\n            doubts.append((cell, other))\n",
        new="        if met is None:\n            pass\n",
        tests=("test_shape_of_sets.PartsTests.test_cones_that_meet_in_a_side",),
        origin="negative control of ADR-0663",
        meaning="parts that may be connected are counted as two",
    ),
    Mutant(
        name="open_cells_are_forgotten",
        path="uncertis/numerics/topology/parts.py",
        old=(
            "    undecided = len(open_ones) + sum(cell.state == _OPEN for cell in "
            "cells)\n"
        ),
        new="    undecided = len(open_ones)\n",
        tests=("test_shape_of_sets.PartsTests.test_a_point_stays_open",),
        origin="negative control of ADR-0663",
        meaning="a cell that was never decided is not mentioned",
    ),
    Mutant(
        name="sizes_without_the_edge",
        path="uncertis/numerics/topology/parts.py",
        old="        most[k].append(-amount)\n",
        new="        most[k].append(0.0 * amount)\n",
        tests=("test_shape_of_sets.PartsTests.test_one_disc",),
        origin="negative control of ADR-0663",
        meaning="the upper bound holds only for the cells inside",
    ),
    Mutant(
        name="holes_that_reach_the_border",
        path="uncertis/numerics/topology/parts.py",
        old=(
            "    holes = tuple(part for part in rest.parts if part.at_border is "
            "False)\n"
        ),
        new="    holes = rest.parts\n",
        tests=("test_shape_of_sets.ShapeTests.test_plane",),
        origin="negative control of ADR-0663",
        meaning="the outside is counted as a hole",
    ),
    Mutant(
        name="zero_belongs_to_the_open_set",
        path="uncertis/numerics/topology/parts.py",
        old="        if value.lo > 0.0 or (value.lo == 0.0 and self.strict):\n",
        new="        if value.lo > 0.0:\n",
        tests=("test_shape_of_sets.PartsTests.test_strict_sets_and_zero",),
        origin="negative control of ADR-0663",
        meaning="the border belongs to the set and to the rest",
    ),
    Mutant(
        name="change_inside_of_cells_is_forgotten",
        path="uncertis/numerics/topology/persistence.py",
        old="    error = math.nextafter(change + rounding, math.inf)\n",
        new="    error = math.nextafter(rounding, math.inf)\n",
        tests=("test_shape_of_sets.PersistenceTests.test_error_covers_the_change",),
        origin="negative control of ADR-0663",
        meaning="values at the corners stand for the whole cell",
    ),
    Mutant(
        name="older_part_ends",
        path="uncertis/numerics/topology/persistence.py",
        old="        old, young = sorted((a, b), key=grid.key)\n",
        new="        young, old = sorted((a, b), key=grid.key)\n",
        tests=("test_shape_of_sets.PersistenceTests.test_random_grids",),
        origin="negative control of ADR-0663",
        meaning="the part that appeared first disappears",
    ),
    Mutant(
        name="features_never_shrink_to_nothing",
        path="uncertis/numerics/topology/persistence.py",
        old="        [i for i in rows if alone[0][i] > bound],\n",
        new="        list(rows),\n",
        tests=(
            "test_shape_of_sets.PersistenceTests.test_distance_with_unmatched_features",
        ),
        origin="negative control of ADR-0663",
        meaning="short features need a partner",
    ),
    Mutant(
        name="event_without_the_outside",
        path="uncertis/uq/propagation/regions.py",
        old=(
            "            [*(r.upper for r in self.regions), self.outside, "
            "self.undecided]\n"
        ),
        new="            [*(r.upper for r in self.regions), self.undecided]\n",
        tests=("test_shape_of_sets.RegionTests.test_threshold_and_outside",),
        origin="negative control of ADR-0663",
        meaning="inputs that were not examined are taken for safe",
    ),
    Mutant(
        name="band_with_one_side",
        path="uncertis/stats/descriptive/modality.py",
        old="    radius = math.sqrt(math.log(2.0 / (1.0 - confidence)) / (2.0 * n))\n",
        new="    radius = math.sqrt(math.log(1.0 / (1.0 - confidence)) / (2.0 * n))\n",
        tests=("test_shape_of_sets.ModeTests.test_radius",),
        origin="negative control of ADR-0663",
        meaning="the confidence of a band with two sides is taken for that of one side",
    ),
    Mutant(
        name="p_value_can_be_zero",
        path="uncertis/stats/descriptive/modality.py",
        old="    return (farther + 1) / (replicates + 1)\n",
        new="    return farther / replicates\n",
        tests=("test_shape_of_sets.ModeTests.test_two_groups",),
        origin="negative control of ADR-0663",
        meaning="simulated samples never contain the observed one",
    ),
    Mutant(
        name="long_samples_without_scaling",
        path="uncertis/stats/descriptive/modality.py",
        old="    radius = distance * math.sqrt(size / count) * (1.0 - 1e-6)\n",
        new="    radius = distance * (1.0 - 1e-6)\n",
        tests=("test_shape_of_sets.ModeTests.test_large_samples_are_scaled",),
        origin="negative control of ADR-0663",
        meaning="the distance of a long sample is compared with that of a short one",
    ),
    Mutant(
        name="upper_property_from_values_at_points",
        path="uncertis/numerics/pde/periodic.py",
        old=(
            "    top = [c + r for c, r in zip(medium.center, medium.radius, "
            "strict=True)]\n    parts: "
        ),
        new="    top = list(medium.center)\n    parts: ",
        tests=(
            "test_effective_media.ClosedFormTests.test_values_between_the_points",
        ),
        origin="negative control of ADR-0664",
        meaning="the coefficient between the points is forgotten in the upper bound",
    ),
    Mutant(
        name="lower_property_from_values_at_points",
        path="uncertis/numerics/pde/periodic.py",
        old=(
            "    top = [c + r for c, r in zip(medium.center, medium.radius, "
            "strict=True)]\n    halves = "
        ),
        new="    top = list(medium.center)\n    halves = ",
        tests=(
            "test_effective_media.ClosedFormTests.test_values_between_the_points",
        ),
        origin="negative control of ADR-0664",
        meaning="the coefficient between the points is forgotten in the lower bound",
    ),
    Mutant(
        name="kinks_are_taken_for_smooth",
        path="uncertis/numerics/pde/periodic.py",
        old=(
            "    kinks = any(graph.names[k] == \"sign\" for k in "
            "graph.live(gradient.outputs))\n"
        ),
        new="    kinks = False\n",
        tests=("test_effective_media.ClosedFormTests.test_kinks",),
        origin="negative control of ADR-0664",
        meaning="the second derivative of a kink is taken for zero",
    ),
    Mutant(
        name="flux_with_losses",
        path="uncertis/numerics/pde/periodic.py",
        old="        for _ in range(2):\n",
        new="        for _ in range(0):\n",
        tests=(
            "test_effective_media.BoundTests.test_bounds_without_a_good_solver",
        ),
        origin="negative control of ADR-0664",
        meaning="the lower bound uses a flux that loses heat",
    ),
    Mutant(
        name="mean_flux_is_forgotten",
        path="uncertis/numerics/pde/periodic.py",
        old="    matrix = matmul(matmul(mean, inner), transpose(mean))\n",
        new="    matrix = inner\n",
        tests=("test_effective_media.ClosedFormTests.test_layers",),
        origin="negative control of ADR-0664",
        meaning="the energy of a flux is not divided by its size",
    ),
    Mutant(
        name="slopes_are_constant_in_cells",
        path="uncertis/numerics/pde/periodic.py",
        old="                    share = 12.0 ** -len(name)\n",
        new="                    share = float(not name)\n",
        tests=("test_effective_media.BoundTests.test_upper_bound_is_an_energy",),
        origin="negative control of ADR-0664",
        meaning="the slope changes inside of a cell and its energy with it",
    ),
    Mutant(
        name="coefficient_is_constant_in_cells",
        path="uncertis/numerics/pde/periodic.py",
        old="                            h\n                            * share\n",
        new="                            0.0\n                            * share\n",
        tests=("test_effective_media.BoundTests.test_energies_with_planes",),
        origin="negative control of ADR-0664",
        meaning=(
            "the plane under the coefficient is replaced by its value in the middle"
        ),
    ),
    Mutant(
        name="diffusion_without_the_density",
        path="uncertis/numerics/pde/periodic.py",
        old=(
            "            lower=tuple(tuple(v / high for v in row) for row in "
            "self.lower),\n"
        ),
        new="            lower=self.lower,\n",
        tests=("test_effective_media.BoundTests.test_diffusion_in_a_potential",),
        origin="negative control of ADR-0664",
        meaning="the time in the valleys is not counted",
    ),
    Mutant(
        name="translated_sum_without_rounding",
        path="uncertis/numerics/verified/compiled.py",
        old=(
            "    l{n} = s if 0.0 <= e < INF else below(s, -INF) if -INF < e else "
            "down({a}, {b})\n"
        ),
        new="    l{n} = s if -INF < e < INF else down({a}, {b})\n",
        tests=("test_compiled_enclosure.CompiledEnclosureTests.test_random_formulas",),
        origin="negative control of ADR-0665",
        meaning="the lower end of a sum is not moved outward",
    ),
    Mutant(
        name="translated_product_with_one_corner",
        path="uncertis/numerics/verified/compiled.py",
        old="        p = z if z < p else p\n",
        new="        p = p\n",
        tests=("test_compiled_enclosure.CompiledEnclosureTests.test_random_formulas",),
        origin="negative control of ADR-0665",
        meaning="only one of two corner products is compared",
    ),
    Mutant(
        name="translated_square_without_rounding",
        path="uncertis/numerics/verified/compiled.py",
        old="    l{n} = below(p * p, 0.0) if p else 0.0\n",
        new="    l{n} = p * p\n",
        tests=("test_compiled_enclosure.CompiledEnclosureTests.test_random_formulas",),
        origin="negative control of ADR-0665",
        meaning="the lower end of a square is not moved outward",
    ),
    Mutant(
        name="translated_factor_without_sign",
        path="uncertis/numerics/verified/compiled.py",
        old=(
            "                ends = (\"l\", \"h\") if signs[second] > 0.0 else (\"h\", "
            "\"l\")\n"
        ),
        new="                ends = (\"l\", \"h\")\n",
        tests=("test_compiled_enclosure.CompiledEnclosureTests.test_random_formulas",),
        origin="negative control of ADR-0665",
        meaning="a negative constant does not exchange the ends",
    ),
    Mutant(
        name="translated_product_of_zero_and_infinity",
        path="uncertis/numerics/verified/compiled.py",
        old="    if p == 0.0 or q == 0.0 or p != p or q != q:\n",
        new="    if p != p or q != q:\n",
        tests=(
            "test_compiled_enclosure.CompiledEnclosureTests.test_random_formulas",
            "test_compiled_enclosure.CompiledEnclosureTests.test_infinite_and_huge_bounds",
        ),
        origin="negative control of ADR-0665",
        meaning="a product with zero is moved off zero",
    ),
    Mutant(
        name="steering_reports_every_plan_as_reached",
        path="uncertis/dynamics/control/steering.py",
        old="    reached = miss <= goal_error\n",
        new="    reached = miss < math.inf\n",
        tests=("test_steering.SteeringTests.test_goal_that_cannot_be_reached",),
        origin="negative control of ADR-0666",
        meaning="a plan that ends elsewhere is called a success",
    ),
    Mutant(
        name="steering_without_the_last_correction",
        path="uncertis/dynamics/control/steering.py",
        old=(
            "            c = tuple(a + b for a, b in zip(c, _shortest(slope, rest), "
            "strict=True))\n"
        ),
        new="            c = tuple(c)\n",
        tests=(
            "test_steering.SteeringTests.test_vehicle",
            "test_steering.SteeringTests.test_parking_with_a_proof",
        ),
        origin="negative control of ADR-0666",
        meaning="the end point of the coarse integration is taken for the true one",
    ),
    Mutant(
        name="effort_with_wrong_sizes",
        path="uncertis/dynamics/control/steering.py",
        old="            t * (1.0 if j == 0 else math.sqrt(2.0))\n",
        new="            t\n",
        tests=("test_steering.SteeringTests.test_effort_is_the_integral",),
        origin="negative control of ADR-0666",
        meaning="waves count half of what a constant counts",
    ),
    Mutant(
        name="effort_may_rise",
        path="uncertis/dynamics/control/steering.py",
        old=(
            "            if largest_error(left) <= accuracy and lower <= effort - 0.5 "
            "* hoped:\n"
        ),
        new="            if largest_error(left) <= accuracy:\n",
        tests=("test_steering.SteeringTests.test_known_optimum",),
        origin="negative control of ADR-0666",
        meaning="a step is accepted although the effort does not fall",
    ),
    Mutant(
        name="waves_ignore_the_duration",
        path="uncertis/dynamics/control/steering.py",
        old="        angle = 2.0 * math.pi * k / duration * time\n",
        new="        angle = 2.0 * math.pi * k * time\n",
        tests=(
            "test_steering.SteeringTests.test_known_optimum",
            "test_steering.SteeringTests.test_effort_is_the_integral",
        ),
        origin="negative control of ADR-0666",
        meaning="the waves fit only into a duration of one",
    ),
    Mutant(
        name="subspace_logarithm_with_sines",
        path="uncertis/numerics/optimize/manifold/grassmann.py",
        old=(
            "            shares.append(math.atan2(sine, c) / sine if sine > 0.0 else "
            "1.0)\n"
        ),
        new="            shares.append(1.0)\n",
        tests=(
            "test_models_for_all_parameters.GrassmannTests.test_known_angles",
            "test_models_for_all_parameters.GrassmannTests.test_there_and_back",
        ),
        origin="negative control of ADR-0667",
        meaning="the sine of an angle is taken for the angle",
    ),
    Mutant(
        name="subspace_rest_formed_once",
        path="uncertis/numerics/optimize/manifold/grassmann.py",
        old="        away = _outside(xm, _outside(xm, turned))\n",
        new="        away = _outside(xm, turned)\n",
        tests=("test_models_for_all_parameters.GrassmannTests.test_there_and_back",),
        origin="negative control of ADR-0667",
        meaning="tiny ways lose digits because the rest is formed only once",
    ),
    Mutant(
        name="subspace_transport_leaves_the_way",
        path="uncertis/numerics/optimize/manifold/grassmann.py",
        old=(
            "            if sine <= 1e-300:\n                continue\n            u = "
            "[a / sine for a in column]\n"
        ),
        new=(
            "            if sine <= 1e300:\n                continue\n            u = "
            "[a / sine for a in column]\n"
        ),
        tests=("test_models_for_all_parameters.GrassmannTests.test_transport",),
        origin="negative control of ADR-0667",
        meaning="the part along the way does not turn with it",
    ),
    Mutant(
        name="family_weights_of_squares",
        path="uncertis/dynamics/reduction/parametric.py",
        old="        here = [self._far(at, q) ** 3 for q in self.parameters]\n",
        new="        here = [self._far(at, q) ** 2 for q in self.parameters]\n",
        tests=("test_models_for_all_parameters.SpaceFamilyTests.test_weights",),
        origin="negative control of ADR-0667",
        meaning="the shares are not those of the spline",
    ),
    Mutant(
        name="family_ignores_the_tests",
        path="uncertis/dynamics/reduction/parametric.py",
        old=(
            "        tests = lift if self._tests is None else "
            "self._tests.space(parameters)\n"
        ),
        new="        tests = lift\n",
        tests=(
            "test_models_for_all_parameters.InterpolatedModelTests.test_given_models",
            "test_models_for_all_parameters.InterpolatedModelTests.test_between",
        ),
        origin="negative control of ADR-0667",
        meaning="the space weighs the equations although tests are given",
    ),
    Mutant(
        name="family_returns_unstable_models",
        path="uncertis/dynamics/reduction/parametric.py",
        old="            if _stable(state):\n",
        new="            if state:\n",
        tests=("test_models_for_all_parameters.InterpolatedModelTests.test_refusals",),
        origin="negative control of ADR-0667",
        meaning="a model that grows is returned for a stable system",
    ),
    Mutant(
        name="family_without_the_error_of_the_space",
        path="uncertis/dynamics/reduction/balancing.py",
        old="        error=small.error + extra,\n",
        new="        error=small.error,\n",
        tests=("test_models_for_all_parameters.ModelFamilyTests.test_error_of_the_space",),
        origin="negative control of ADR-0667",
        meaning="the bound forgets the projection",
    ),
    Mutant(
        name="family_collected_where_the_bound_is_small",
        path="uncertis/dynamics/reduction/parametric.py",
        old="        here = max(waiting, key=lambda k: bounds[k])\n",
        new="        here = min(waiting, key=lambda k: bounds[k])\n",
        tests=("test_models_for_all_parameters.ModelFamilyTests.test_choice",),
        origin="negative control of ADR-0667",
        meaning="the next system is the one that is already good",
    ),
    Mutant(
        name="mittag_leffler_without_its_exponentials",
        path="uncertis/numerics/fractional/mittag_leffler.py",
        old=(
            "    parts += [cmath.exp(p) * p ** (1.0 - b) / a for p in poles[inside:]]\n"
        ),
        new="    parts += [0j for p in poles[inside:]]\n",
        tests=(
            "test_memory_and_fractional_derivatives.MittagLefflerTests.test_series",
            "test_memory_and_fractional_derivatives.MittagLefflerTests.test_known_functions",
        ),
        origin="negative control of ADR-0668",
        meaning="the roots to the right of the contour are left out",
    ),
    Mutant(
        name="mittag_leffler_misplaces_the_contour",
        path="uncertis/numerics/fractional/mittag_leffler.py",
        old="    return 0.5 * (abs(s) + s.real)\n",
        new="    return abs(s)\n",
        tests=(
            "test_memory_and_fractional_derivatives.MittagLefflerTests.test_series",
            "test_memory_and_fractional_derivatives.MittagLefflerTests.test_recurrence",
        ),
        origin="negative control of ADR-0668",
        meaning="the parabola passes a root on the wrong side",
    ),
    Mutant(
        name="second_derivative_without_the_jump",
        path="uncertis/numerics/fractional/derivatives.py",
        old="        found += first * span**-a\n",
        new="        found += 0.0 * first\n",
        tests=("test_memory_and_fractional_derivatives.DerivativeTests.test_constant",),
        origin="negative control of ADR-0668",
        meaning="the derivative of Riemann and Liouville forgets the start",
    ),
    Mutant(
        name="noise_of_a_start_at_zero",
        path="uncertis/numerics/fractional/derivatives.py",
        old="        if relative:\n",
        new="        if base:\n",
        tests=("test_memory_and_fractional_derivatives.DerivativeTests.test_noise",),
        origin="negative control of ADR-0668",
        meaning="a first sample that happens to be zero is taken for exact",
    ),
    Mutant(
        name="fractional_start_as_a_smooth_function",
        path="uncertis/numerics/fractional/equations.py",
        old="    if min(powers) == 1.0:\n        return 1\n",
        new="    if min(powers) <= 1.0:\n        return 1\n",
        tests=("test_memory_and_fractional_derivatives.EquationTests.test_relaxation",),
        origin="negative control of ADR-0668",
        meaning="the powers of the time at the start are ignored",
    ),
    Mutant(
        name="fractional_solution_that_never_settled",
        path="uncertis/numerics/fractional/equations.py",
        old=(
            "                if error <= goal * max(1.0, size) and "
            "math.isfinite(error):\n"
        ),
        new="                if error < math.inf:\n",
        tests=(
            "test_memory_and_fractional_derivatives.EquationTests.test_relaxation",
            "test_memory_and_fractional_derivatives.EquationTests.test_refusals",
        ),
        origin="negative control of ADR-0668",
        meaning="the second solution is returned whatever its difference is",
    ),
    Mutant(
        name="memory_bound_without_the_frequency",
        path="uncertis/dynamics/reduction/memory.py",
        old="        top = 2.0 * sine * math.exp(-0.5 * x) * (1.0 + math.exp(-x))\n",
        new="        top = 2.0 * sine * math.exp(-x)\n",
        tests=("test_memory_and_fractional_derivatives.MemoryStatesTests.test_bound",),
        origin="negative control of ADR-0668",
        meaning="the bound holds only for slow decay and not on the imaginary axis",
    ),
    Mutant(
        name="memory_without_the_slow_rates",
        path="uncertis/dynamics/reduction/memory.py",
        old="        return rates, weights, rest * slow ** (b - 5.0)\n",
        new="        return rates, weights, 0.0\n",
        tests=("test_memory_and_fractional_derivatives.MemoryStatesTests.test_bound",),
        origin="negative control of ADR-0668",
        meaning="the error at the lower end of the band is not counted",
    ),
    Mutant(
        name="memory_without_its_direct_part",
        path="uncertis/dynamics/reduction/memory.py",
        old="                + memory.direct * sum(e * f[j]",
        new="                + 0.0 * sum(e * f[j]",
        tests=(
            "test_memory_and_fractional_derivatives.MemoryStatesTests.test_system_with_memory",
        ),
        origin="negative control of ADR-0668",
        meaning="fast signals do not reach the memory",
    ),
    Mutant(
        name="tables_forget_the_ratio_of_the_energies",
        path="uncertis/dynamics/reduction/affine.py",
        old="        (q * n, r * n, shares[q] * shares[r] / share)\n",
        new="        (q * n, r * n, shares[q] * shares[r])\n",
        tests=(
            "test_models_for_all_parameters.SystemFamilyTests.test_bounds",
            "test_models_for_all_parameters.SystemFamilyTests.test_poor_space",
        ),
        origin="negative control of ADR-0669",
        meaning="the norm of the reference is used as if it belonged to the parameters",
    ),
    Mutant(
        name="tables_only_with_squares",
        path="uncertis/dynamics/reduction/affine.py",
        old="            if not factor:\n",
        new="            if not factor or q != r:\n",
        tests=("test_models_for_all_parameters.SystemFamilyTests.test_reference",),
        origin="negative control of ADR-0669",
        meaning="products of two different parts are left out",
    ),
    Mutant(
        name="tables_use_the_largest_ratio",
        path="uncertis/dynamics/reduction/affine.py",
        old="        least = min(ratios, default=0.0) * (1.0 - 1e-12)\n",
        new="        least = max(ratios, default=0.0) * (1.0 - 1e-12)\n",
        tests=(
            "test_models_for_all_parameters.SystemFamilyTests.test_bounds",
            "test_models_for_all_parameters.SystemFamilyTests.test_poor_space",
        ),
        origin="negative control of ADR-0669",
        meaning="the energy is taken to be larger than it is",
    ),
    Mutant(
        name="parts_that_add_energy_are_accepted",
        path="uncertis/dynamics/reduction/affine.py",
        old=(
            "            raise ValueError(\"a part of the matrix can add energy\") "
            "from None\n"
        ),
        new="            return small\n",
        tests=("test_models_for_all_parameters.SystemFamilyTests.test_refusals",),
        origin="negative control of ADR-0669",
        meaning="a part without a sign is treated like one that only takes energy",
    ),
    Mutant(
        name="negative_shares_are_accepted",
        path="uncertis/dynamics/reduction/affine.py",
        old="            if share < 0.0 and any(even.data):\n",
        new="            if share < -math.inf and any(even.data):\n",
        tests=("test_models_for_all_parameters.SystemFamilyTests.test_refusals",),
        origin="negative control of ADR-0669",
        meaning="energy that is taken away is not noticed",
    ),
    Mutant(
        name="cells_are_images_of_a_linear_map",
        path="uncertis/dynamics/reachability/_cells.py",
        old="                    + 0.5\n                    * (1.0 + 1e-12)\n",
        new="                    + 0.0\n                    * (1.0 + 1e-12)\n",
        tests=("test_regions_of_safety.CellTests.test_corners_of_large_cells",),
        origin="negative control of ADR-0670",
        meaning="the second derivatives of the motion are left out",
    ),
    Mutant(
        name="ways_are_straight_lines",
        path="uncertis/dynamics/reachability/_cells.py",
        old="        size = 0.125 * step**2 * (1.0 + 1e-12)\n",
        new="        size = 0.0 * step**2\n",
        tests=(
            "test_regions_of_safety.CellTests.test_a_throw_turns_between_two_steps",
        ),
        origin="negative control of ADR-0670",
        meaning="a way that turns between two times is cut off",
    ),
    Mutant(
        name="distances_grow_without_links",
        path="uncertis/dynamics/reachability/_cells.py",
        old=(
            "                    slopes[i * n + j][1] if i == j else max(map(abs, "
            "slopes[i * n + j]))\n"
        ),
        new="                    slopes[i * n + j][1] if i == j else 0.0\n",
        tests=(
            "test_regions_of_safety.CellTests.test_ends_and_ways",
            "test_regions_of_safety.CellTests.test_every_mixture_of_inputs",
        ),
        origin="negative control of ADR-0670",
        meaning="a push on the speed does not move the position",
    ),
    Mutant(
        name="trends_are_reversed",
        path="uncertis/dynamics/reachability/_cells.py",
        old="            trends = [(low < 0.0, high > 0.0) for low, high in rates]\n",
        new="            trends = [(high > 0.0, low < 0.0) for low, high in rates]\n",
        tests=("test_regions_of_safety.CellTests.test_ends_and_ways",),
        origin="negative control of ADR-0670",
        meaning="a state that cannot fall is treated like one that cannot rise",
    ),
    Mutant(
        name="angles_end_at_a_wall",
        path="uncertis/dynamics/reachability/_cells.py",
        old=(
            "            if k in self.wraps:\n                last = min(last, first + "
            "size - 1)\n"
        ),
        new=(
            "            if k in self.wraps and size < 0:\n                last = "
            "min(last, first + size - 1)\n"
        ),
        tests=(
            "test_regions_of_safety.KnownRegionTests.test_a_car_beside_two_walls",
            "test_regions_of_safety.CellTests.test_numbers_of_cells",
        ),
        origin="negative control of ADR-0670",
        meaning="a full turn leaves the region",
    ),
    Mutant(
        name="unknown_forces_are_forgotten",
        path="uncertis/dynamics/reachability/_decisions.py",
        old=(
            "            self._flow(f, _Forces(f, sizes) if any(sizes) else None) for "
            "f in fields\n"
        ),
        new="            self._flow(f, None) for f in fields\n",
        tests=(
            "test_regions_of_safety.KnownRegionTests.test_an_unknown_push_shortens_the_brake",
            "test_regions_of_safety.CellTests.test_ends_and_ways",
        ),
        origin="negative control of ADR-0670",
        meaning="an input is called safe although a push breaks the limit",
    ),
    Mutant(
        name="inputs_cannot_be_mixed",
        path="uncertis/dynamics/reachability/_decisions.py",
        old=(
            "            min(found) for found in zip(*(d(box) for d in "
            "self._distances), strict=True)\n"
        ),
        new=(
            "            0.0 * min(found)\n            for found in zip(*(d(box) for d "
            "in self._distances), strict=True)\n"
        ),
        tests=(
            "test_regions_of_safety.KnownRegionTests.test_a_cart_between_two_walls",
            "test_regions_of_safety.CellTests.test_every_mixture_of_inputs",
        ),
        origin="negative control of ADR-0670",
        meaning="a state is called lost because the middle input loses it",
    ),
    Mutant(
        name="limits_count_only_at_decisions",
        path="uncertis/dynamics/reachability/_decisions.py",
        old=(
            "                    motion.during(step)\n                ):\n             "
            "       return\n                step += 1\n"
        ),
        new=(
            "                    motion.end(step)\n                ):\n                "
            "    return\n                step += 1\n"
        ),
        tests=(
            "test_regions_of_safety.KnownRegionTests.test_a_cart_between_two_walls",
            "test_regions_of_safety.KnownRegionTests.test_a_region_to_keep_out_of",
        ),
        origin="negative control of ADR-0670",
        meaning="a limit may be broken between two decisions",
    ),
    Mutant(
        name="one_lost_end_loses_a_cell",
        path="uncertis/dynamics/reachability/safe_region.py",
        old=(
            "            for z in motion.touched(step, grid):\n                if "
            "status[z] != _LOST:\n"
        ),
        new=(
            "            for z in motion.touched(step, grid)[:1]:\n                if "
            "status[z] != _LOST:\n"
        ),
        tests=(
            "test_regions_of_safety.KnownRegionTests.test_a_cart_between_two_walls",
        ),
        origin="negative control of ADR-0670",
        meaning="only the first cell of all ends is looked at",
    ),
    Mutant(
        name="one_safe_end_saves_a_cell",
        path="uncertis/dynamics/reachability/safe_region.py",
        old=(
            "            if all(status[z] == _SAFE or z in candidates for z in "
            "touched):\n"
        ),
        new=(
            "            if any(status[z] == _SAFE or z in candidates for z in "
            "touched):\n"
        ),
        tests=(
            "test_regions_of_safety.KnownRegionTests.test_a_cart_between_two_walls",
            "test_regions_of_safety.SupervisorTests.test_random_forces_do_not_break_a_limit",
        ),
        origin="negative control of ADR-0670",
        meaning="a move is good if one of its ends is",
    ),
    Mutant(
        name="removed_cells_have_no_followers",
        path="uncertis/dynamics/reachability/safe_region.py",
        old="            if not has_move(number, move + 1):\n",
        new="            if move < 0 and not has_move(number, move + 1):\n",
        tests=(
            "test_regions_of_safety.KnownRegionTests.test_a_cart_between_two_walls",
        ),
        origin="negative control of ADR-0670",
        meaning="a cell keeps a move into a cell that was removed",
    ),
    Mutant(
        name="allowed_inputs_need_one_safe_end",
        path="uncertis/dynamics/reachability/safe_region.py",
        old=(
            "                if all(self._status[z] == _SAFE for z in "
            "motion.touched(step, grid)):\n"
        ),
        new=(
            "                if any(self._status[z] == _SAFE for z in "
            "motion.touched(step, grid)):\n"
        ),
        tests=(
            "test_regions_of_safety.SupervisorTests.test_allowed_inputs_end_in_safe_states",
        ),
        origin="negative control of ADR-0670",
        meaning="the guard accepts an input that may leave the region",
    ),
    Mutant(
        name="time_of_the_luckiest_end",
        path="uncertis/dynamics/reachability/arrival.py",
        old="                    left = [len(cells)]\n",
        new="                    left = [1]\n",
        tests=(
            "test_regions_of_safety.ArrivalTests.test_a_cart_that_shall_rest",
            "test_regions_of_safety.ArrivalTests.test_the_inputs_arrive_in_time",
        ),
        origin="negative control of ADR-0670",
        meaning="the upper bound counts the fastest of all ends",
    ),
    Mutant(
        name="targets_are_met_only_at_the_end",
        path="uncertis/dynamics/reachability/arrival.py",
        old="                (option, min(option.touch, option.time + low[item]))\n",
        new="                (option, option.time + low[item])\n",
        tests=(
            "test_regions_of_safety.ArrivalTests.test_a_cart_that_shall_rest",
            "test_regions_of_safety.ArrivalTests.test_the_inputs_arrive_in_time",
        ),
        origin="negative control of ADR-0670",
        meaning="the lower bound ignores a target that is passed on the way",
    ),
    Mutant(
        name="missing_numbers_are_passed_over",
        path="uncertis/core/_checks.py",
        old=(
            "        if not size <= largest:\n            largest = math.inf if "
            "math.isnan(size) else size\n"
        ),
        new="        if size > largest:\n            largest = size\n",
        tests=("test_wrong_numbers.HelperTests.test_largest_error",),
        origin="negative control of ADR-0671",
        meaning="an error that is no number looks small",
    ),
    Mutant(
        name="nested_entries_are_not_searched",
        path="uncertis/core/_checks.py",
        old="            finite_entries(value, name)\n",
        new="            continue\n",
        tests=("test_wrong_numbers.HelperTests.test_entries",),
        origin="negative control of ADR-0671",
        meaning="only the outer list is looked at",
    ),
    Mutant(
        name="shares_that_are_no_numbers_are_accepted",
        path="uncertis/dynamics/operators/partitions.py",
        old="        if not (min(row) >= 0.0 and abs(math.fsum(row) - 1.0) <= 1e-9):\n",
        new="        if min(row) < 0.0 or abs(math.fsum(row) - 1.0) > 1e-9:\n",
        tests=(
            "test_wrong_numbers.SilentErrorTests.test_shares_that_do_not_add_to_one",
        ),
        origin="negative control of ADR-0671",
        meaning="a comparison with a missing number is never true",
    ),
    Mutant(
        name="a_field_before_its_start",
        path="uncertis/dynamics/stochastic/fields.py",
        old="    if not time >= 0.0:\n",
        new="    if time != time:\n",
        tests=("test_wrong_numbers.SilentErrorTests.test_time_before_the_start",),
        origin="negative control of ADR-0671",
        meaning="the variance at a negative time is negative",
    ),
    Mutant(
        name="a_sensor_that_failed_is_a_state",
        path="uncertis/dynamics/reachability/_cells.py",
        old="        finite_entries(state, \"the state\")\n        found = []\n",
        new="        found = []\n",
        tests=("test_wrong_numbers.WrongNumberTests.test_sets",),
        origin="negative control of ADR-0671",
        meaning="a missing reading is called unsafe and not refused",
    ),
    Mutant(
        name="missing_coefficients_count_as_zero",
        path="uncertis/dynamics/operators/compression.py",
        old="        if len(values) != len(coefficients):\n",
        new="        if len(values) < len(coefficients) - 1:\n",
        tests=("test_wrong_numbers.SilentErrorTests.test_number_of_coefficients",),
        origin="negative control of ADR-0671",
        meaning="a short list of coefficients is filled with zeros",
    ),
    Mutant(
        name="missing_label_is_a_group",
        path="uncertis/core/_checks.py",
        old="        elif label != label:\n",
        new="        elif label is NotImplemented:\n",
        tests=(
            "test_missing_numbers.SharedCheckTests.test_labels",
            "test_missing_numbers.MissingNumberTests.test_labels",
        ),
        origin="negative control of ADR-0673",
        meaning="A label that is NaN opens a group of its own.",
    ),
    Mutant(
        name="missing_number_is_known",
        path="uncertis/core/_checks.py",
        old=(
            "    if math.isnan(number):\n        raise ValueError(f\"{name} must not "
            "be NaN\")\n"
        ),
        new=(
            "    if number is None:\n        raise ValueError(f\"{name} must not be "
            "NaN\")\n"
        ),
        tests=("test_missing_numbers.MissingNumberTests.test_points",),
        origin="negative control of ADR-0673",
        meaning="A distribution function gives 0 or 1 for a missing argument.",
    ),
    Mutant(
        name="quick_answer_for_every_list",
        path="uncertis/core/_checks.py",
        old="            if all(map(math.isfinite, values)):\n                return\n",
        new="            if any(map(math.isfinite, values)):\n                return\n",
        tests=("test_missing_numbers.MissingNumberTests.test_data",),
        origin="negative control of ADR-0673",
        meaning="One finite entry is enough for the quick answer.",
    ),
    Mutant(
        name="any_seed_is_taken",
        path="uncertis/core/_checks.py",
        old=(
            "    if isinstance(seed, bool) or not isinstance(seed, int):\n        "
            "raise TypeError(\"seed must be an integer\")\n    return seed\n"
        ),
        new="    return seed  # type: ignore[return-value]\n",
        tests=("test_missing_numbers.SeedTests.test_seeds_are_integers",),
        origin="negative control of ADR-0673",
        meaning="A seed that is NaN gives other numbers in every run.",
    ),
    Mutant(
        name="failed_value_has_zero_slope",
        path="uncertis/numerics/autodiff/forward.py",
        old=(
            "    if isinstance(value, float) and not math.isfinite(value):\n        "
            "return (math.nan,) * len(row)\n    return row\n"
        ),
        new="    return row\n",
        tests=(
            "test_missing_numbers.DerivativeTests.test_a_failed_function_has_no_stationary_point",
        ),
        origin="negative control of ADR-0673",
        meaning="The gradient of a function that failed is zero.",
    ),
    Mutant(
        name="reverse_sweep_of_a_failed_value",
        path="uncertis/numerics/autodiff/reverse.py",
        old=(
            "    if index is None or isinstance(value, float) and not "
            "math.isfinite(value):\n"
        ),
        new="    if index is None:\n",
        tests=(
            "test_missing_numbers.DerivativeTests.test_a_part_that_does_not_depend_on_the_inputs",
        ),
        origin="negative control of ADR-0673",
        meaning="A missing term without inputs leaves the gradient of the other terms.",
    ),
    Mutant(
        name="weight_of_a_failed_output",
        path="uncertis/numerics/autodiff/reverse.py",
        old="        if weight and not math.isfinite(cast(float, _primal(value))):\n",
        new="        if not math.isfinite(cast(float, _primal(value))):\n",
        tests=(
            "test_missing_numbers.DerivativeTests.test_an_output_without_weight_does_not_matter",
        ),
        origin="negative control of ADR-0673",
        meaning="An output with the weight zero spoils the product with the others.",
    ),
    Mutant(
        name="missing_rate_is_no_step",
        path="uncertis/dynamics/control/dynamic_programming.py",
        old="            finite_entries(course, \"drift\")\n",
        new="",
        tests=("test_missing_numbers.GivenFunctionTests.test_feedback_without_rates",),
        origin="negative control of ADR-0673",
        meaning="A state whose rate is missing stays where it is.",
    ),
    Mutant(
        name="missing_limit_state_is_safe",
        path="uncertis/engineering/reliability/reliability_sensitivity.py",
        old="        flag = known_number(limit_state(x), \"limit_state\") <= 0.0\n",
        new="        flag = limit_state(x) <= 0.0\n",
        tests=("test_missing_numbers.GivenFunctionTests.test_failure_probability",),
        origin="negative control of ADR-0673",
        meaning="A design without a value of the limit state counts as safe.",
    ),
    Mutant(
        name="simplex_of_failures_goes_on",
        path="uncertis/numerics/optimize/unconstrained/nelder_mead.py",
        old="            if not near and size_now <= floor * scale:\n",
        new="            if False and size_now <= floor * scale:\n",
        tests=("test_missing_numbers.GivenFunctionTests.test_simplex_without_a_value",),
        origin="negative control of ADR-0673",
        meaning=(
            "The simplex method uses all evaluations although no point has a value."
        ),
    ),
    Mutant(
        name="smoother_without_gain",
        path="uncertis/measurement/estimation/cubature_smoother.py",
        old="        gain = _right_divide(cross, pc)\n",
        new="        gain = _right_divide(pc, pc)\n",
        tests=("test_measurement_cubature7_filter_reversion",),
        origin="negative control of the shared smoother",
        meaning=(
            "The backward recursion of all three cubature smoothers uses a gain of one."
        ),
    ),
    Mutant(
        name="unused_seed_goes_unchecked",
        path="uncertis/core/random_streams.py",
        old="    if seed is not None:\n        resolve_stream(seed)\n",
        new="    if seed is None:\n        resolve_stream(seed)\n",
        tests=("test_missing_numbers.SharedCheckTests.test_levels_and_seeds",),
        origin="negative control of ADR-0673",
        meaning="A seed that the call does not need may be anything.",
    ),
    Mutant(
        name="missing_gradient_is_a_rejection",
        path="uncertis/stats/inference/mcmc/hamiltonian.py",
        old="            self.missing = any(map(math.isnan, gradient))\n",
        new="",
        tests=("test_missing_numbers.GivenFunctionTests.test_langevin_steps",),
        origin="negative control of ADR-0673",
        meaning=(
            "The Langevin sampler rejects every step beside a gradient that failed."
        ),
    ),
    Mutant(
        name="infinite_smallest_singular_value",
        path="uncertis/numerics/tensor/systems.py",
        old="        positive_real(smallest, \"smallest\")\n",
        new="",
        tests=("test_missing_numbers.InfiniteBoundTests.test_error_bounds",),
        origin="negative control of ADR-0673",
        meaning="An infinite smallest singular value gives an error bound of zero.",
    ),
    Mutant(
        name="tensor_total_index_is_closed",
        path="uncertis/numerics/tensor/functions.py",
        old="        return 1.0 - (self.closed_index(others) if others else 0.0)\n",
        new="        return self.closed_index(group)\n",
        tests=("test_tensor_trains.FunctionTests",),
        origin="negative control of ADR-0624",
        meaning="the total index leaves out the interactions",
    ),
    Mutant(
        name="geometric_map_last_kick_lost",
        path="uncertis/dynamics/geometric/taylor_map.py",
        old="        p = moved(p, -step * kicks[-1], force)\n",
        new="        p = moved(p, 0.0 * kicks[-1], force)\n",
        tests=("test_geometric_integration.TaylorMapTests",),
        origin="negative control of ADR-0621",
        meaning="every step of a symplectic map lacks its last half kick",
    ),
    Mutant(
        name="markov_elimination_loses_the_row_sum",
        path="uncertis/numerics/linalg/banded.py",
        old="                    sums[i] -= factor * sums[k]\n",
        new="                    sums[i] -= 0.0 * sums[k]\n",
        tests=("test_stochastic_dynamics.DominantFactorTests",),
        origin="negative control of ADR-0625",
        meaning="the rate at which a chain is left does not reach other rows",
    ),
    Mutant(
        name="control_riccati_residual_rounded",
        path="uncertis/dynamics/control/riccati.py",
        old="        terms += two_product(x, y)\n",
        new="        terms.append(two_product(x, y)[0])\n",
        tests=("test_optimal_control.RiccatiTests",),
        origin="negative control of ADR-0622",
        meaning="Newton's method sees the rounding errors of the products",
    ),
    Mutant(
        name="conic_dependent_rows_kept",
        path="uncertis/numerics/optimize/convex/conic.py",
        old="        if size > 1e-10 * _size(vector):\n",
        new="        if size > 0.0:\n",
        tests=("test_conic_programs.ConicProgramTests",),
        origin="negative control of ADR-0623",
        meaning="equalities that follow from others stay in the program",
    ),
    Mutant(
        name="units_step_follows_the_largest_state",
        path="uncertis/numerics/ode/taylor_series.py",
        old="            if last_one * step**k <= tolerance * peak:\n",
        new="            if last_one >= 0.0:\n",
        tests=("test_units.FlowTests",),
        origin="negative control of ADR-0628",
        meaning="a small fast state is integrated with the step of a large slow one",
    ),
    Mutant(
        name="eigen_reflection_from_one_side",
        path="uncertis/numerics/linalg/nonsymmetric.py",
        old="        for i in range(low, min(k + 3, high) + 1):\n",
        new="        for i in range(k, min(k + 3, high) + 1):\n",
        tests=("test_nonsymmetric_eigenvalues",),
        origin="negative control of ADR-0628",
        meaning="a reflection misses the rows above the bulge",
    ),
    Mutant(
        name="eigen_without_exceptional_shift",
        path="uncertis/numerics/linalg/nonsymmetric.py",
        old="            if sweeps % 10 == 0:\n",
        new="            if sweeps % 10 == 11:\n",
        tests=("test_nonsymmetric_eigenvalues",),
        origin="negative control of ADR-0628",
        meaning="the iteration stops at a cyclic permutation",
    ),
    Mutant(
        name="units_matrix_not_balanced",
        path="uncertis/numerics/linalg/nonsymmetric.py",
        old="            if smaller >= _BALANCED * (column + across):\n",
        new="            if smaller >= 0.0:\n",
        tests=("test_units.LinearAlgebraTests",),
        origin="negative control of ADR-0628",
        meaning="entries of very different size stay side by side",
    ),
    Mutant(
        name="units_orbit_in_raw_numbers",
        path="uncertis/dynamics/orbits.py",
        old="        sizes = _sizes(runs, first, monodromy)\n",
        new="        sizes = [1.0] * n\n",
        tests=("test_units.FlowTests",),
        origin="negative control of ADR-0628",
        meaning="the search for a periodic orbit uses absolute tolerances",
    ),
    Mutant(
        name="units_cost_without_a_size",
        path="uncertis/dynamics/control/scaling.py",
        old=(
            "            cost=nearest_power(_cost_size(problem, samples, "
            "duration, sizes)),\n"
        ),
        new="            cost=1.0,\n",
        tests=("test_units.ControlTests",),
        origin="negative control of ADR-0628",
        meaning="a cheap problem of optimal control has another solution",
    ),
    Mutant(
        name="units_first_guess_is_optimal",
        path="uncertis/dynamics/control/trajectory.py",
        old="        if decrease * (1.0 + push) <= small * small * size:\n",
        new="        if decrease * (1.0 + push) <= small * small * (1.0 + size):\n",
        tests=("test_units.ControlTests",),
        origin="negative control of ADR-0628",
        meaning="a small cost ends the iteration at the first guess",
    ),
    Mutant(
        name="units_small_solution_is_zero",
        path="uncertis/numerics/approximation/boundary_value.py",
        old=(
            "        change = max(abs(v) / d for v, d in zip(step, after,"
            " strict=True))\n"
        ),
        new=(
            "        change = max(abs(v) / (d + 1.0) for v, d in zip(step"
            ", after, strict=True))\n"
        ),
        tests=("test_units.BoundaryValueTests",),
        origin="negative control of ADR-0628",
        meaning="a boundary value problem with small values ends too early",
    ),
    Mutant(
        name="units_polynomial_as_given",
        path="uncertis/numerics/optimize/polynomial/scaling.py",
        old="            near = all(abs(v) <= 2.0 for v in logs)\n",
        new="            near = True\n",
        tests=("test_units.OptimizationTests",),
        origin="negative control of ADR-0628",
        meaning="the sizes of the variables are not taken from the coefficients",
    ),
)


@dataclass(frozen=True)
class CatalogueRow:
    """One mutant of either list, with its counterpart in the other.

    Attributes:
        kind: ``"text"`` (a mutant of this runner) or ``"memory"`` (a defect of
            ``tests/oracle_mutations.py``).
        name: The mutant's name or the defect's key.
        tests: Test ids that must fail on it.
        counterparts: Names (text rows: the registry key; memory rows: the
            text mutants that name this key), empty when unlinked.
        meaning: What the defect models.

    """

    kind: str
    name: str
    tests: tuple[str, ...]
    counterparts: tuple[str, ...]
    meaning: str


def memory_mutations(root: Path = ROOT) -> tuple[tuple[str, tuple[str, ...], str], ...]:
    """Return ``(key, suites, defect)`` of the in-memory defects.

    The module ``tests/oracle_mutations.py`` is imported with ``src`` and
    ``tests`` of ``root`` on the path (removed again afterwards); importing it
    imports the library, which this tool otherwise never does in its own
    process.

    Args:
        root: Repository root.

    Returns:
        One tuple per entry of ``oracle_mutations.MUTATIONS``.

    """
    added = [str(root / "src"), str(root / "tests")]
    sys.path[:0] = added
    try:
        import oracle_mutations  # type: ignore[import-not-found]

        return tuple(
            (m.key, tuple(m.suites), m.defect) for m in oracle_mutations.MUTATIONS
        )
    finally:
        for entry in added:
            sys.path.remove(entry)


def catalogue(
    mutants: Iterable[Mutant] | None = None, root: Path = ROOT
) -> tuple[CatalogueRow, ...]:
    """Return both mutant lists as one table, linked by ``registry_key``.

    Args:
        mutants: The text mutants (default: :data:`DEFAULT_MUTANTS`).
        root: Repository root (for the in-memory list).

    Returns:
        The text rows in order, then the in-memory rows. A text row names its
        in-memory counterpart; an in-memory row lists the text mutants that
        name it.

    Raises:
        ValueError: If a ``registry_key`` names no in-memory defect.

    """
    listed = tuple(DEFAULT_MUTANTS if mutants is None else mutants)
    memory = memory_mutations(root)
    keys = {key for key, _, _ in memory}
    rows: list[CatalogueRow] = []
    for mutant in listed:
        if mutant.registry_key and mutant.registry_key not in keys:
            raise ValueError(
                f"{mutant.name}: registry_key {mutant.registry_key!r} is not an "
                "in-memory defect"
            )
        rows.append(
            CatalogueRow(
                "text",
                mutant.name,
                mutant.tests,
                (mutant.registry_key,) if mutant.registry_key else (),
                mutant.meaning,
            )
        )
    for key, suites, defect in memory:
        linked = tuple(m.name for m in listed if m.registry_key == key)
        rows.append(CatalogueRow("memory", key, suites, linked, defect))
    return tuple(rows)


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--list", action="store_true", help="print the mutants only")
    parser.add_argument(
        "--catalogue",
        action="store_true",
        help="print the text mutants and the in-memory defects, linked",
    )
    parser.add_argument("--only", default="", help="name substring filter")
    parser.add_argument("--json", default="", help="write the results to this file")
    parser.add_argument("--timeout", type=float, default=600.0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the default mutants; return 0 if all are killed, else 1."""
    args = _parse(argv)
    chosen = tuple(m for m in DEFAULT_MUTANTS if args.only in m.name)
    if args.catalogue:
        for row in catalogue(chosen):
            link = ",".join(row.counterparts) or "-"
            print(f"{row.kind:6s} {row.name:42s} counterpart: {link}")
        return 0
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
