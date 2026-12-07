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
            "            return 2.0 * (0.5 * self._shift + _rescale(self._mean, "
            "self._sexp - 1))\n"
        ),
        new="            return self._shift + _rescale(self._mean, self._sexp)\n",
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
        old=("        return math.hypot(*(magnitude / h for h in steps))\n"),
        new=(
            "        return math.sqrt(math.fsum((magnitude / h) ** 2 for h in steps))\n"
        ),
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
    # --- end of the numerical assurance block ---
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
