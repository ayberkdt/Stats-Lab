"""Tests for the verification helpers of document 12 (ADR-0447).

Three helpers are checked here:

* ``tools/mutation_check.py``: the textual mutation runner (MR-12-04). A
  synthetic mini repository gives every verdict (killed, survived, invalid,
  error) in about a second each, including a path outside the copy and a
  test set whose tests are all skipped; the real mutant list is checked for
  anchors that still apply, and the whole list is run on the real tree in the
  slow tier (``UNCERTIS_SLOW=1``) with a hash of ``src`` and ``tests`` before
  and after.
* ``tests/linalg_helpers.stale_cache_check`` (MR-12-05): a deliberately stale
  toy cache is caught, the fixed one passes, a mutation that changes nothing
  is refused, and the helper is applied to the real caches found by search.
* ``uncertis.core.resource_records`` (MR-12-07): process memory
  (RSS), traced Python memory and wall time with their measuring methods. No
  test asserts a timing beyond "positive and finite".
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import mmap
import os
import platform
import statistics
import sys
import tempfile
import textwrap
import tracemalloc
import unittest
from pathlib import Path
from unittest import mock

from linalg_helpers import (
    StaleCacheReport,
    VacuousMutationError,
    assert_cache_invalidated,
    stale_cache_check,
)

from uncertis.core import (
    ResourceRecord,
    RssSnapshot,
    measure_resources,
    rss_snapshot,
)
from uncertis.core import resource_records as rr
from uncertis.inverse import EllipticDiffusion1D, EllipticDiffusion2D
from uncertis.inverse.benchmarks.orbit import TwoBodyRangeModel
from uncertis.numerics import EvaluationContext, EvaluationKey

ROOT = Path(__file__).resolve().parents[1]
SLOW = os.environ.get("UNCERTIS_SLOW") == "1"


def _load_runner():  # type: ignore[no-untyped-def]
    """Import ``tools/mutation_check.py`` as a module."""
    path = ROOT / "tools" / "mutation_check.py"
    spec = importlib.util.spec_from_file_location("mutation_check_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


mc = _load_runner()

CALC = '''"""A tiny module."""


def add(a, b):
    return a + b


def unused(x):
    return x * 2
'''

CALC_TESTS = textwrap.dedent(
    """\
    import sys
    import unittest
    import warnings

    from uncertis.calc import add


    class AddTests(unittest.TestCase):
        def test_add(self):
            self.assertEqual(add(2, 3), 5)


    class BrokenTests(unittest.TestCase):
        def test_always_fails(self):
            self.fail("deliberate")


    class SkippedTests(unittest.TestCase):
        @unittest.skip("gated")
        def test_gated(self):
            self.fail("never runs")


    class ExpectedFailureOnlyTests(unittest.TestCase):
        @unittest.expectedFailure
        def test_known(self):
            self.assertEqual(add(2, 3), 6)


    class NoisyTests(unittest.TestCase):
        def test_noisy(self):
            warnings.warn("a warning", stacklevel=1)
            sys.stderr.write("text on the error stream\\n")
            self.assertEqual(add(2, 3), 5)

        def test_subtests(self):
            for k in range(3):
                with self.subTest(k=k):
                    self.assertEqual(add(k, 1), k + 1)
    """
)


def make_repo(parent: Path, *, newline: str = "\n") -> Path:
    """Write a two-file repository with one test module and return its root."""
    (parent / "src" / "uncertis").mkdir(parents=True)
    (parent / "tests").mkdir()
    (parent / "src" / "uncertis" / "__init__.py").write_bytes(b"")
    (parent / "src" / "uncertis" / "calc.py").write_bytes(
        CALC.replace("\n", newline).encode()
    )
    (parent / "tests" / "test_calc.py").write_text(CALC_TESTS, encoding="utf-8")
    return parent


class ReplacementTests(unittest.TestCase):
    """``apply_replacement`` is exact, keeps line endings and refuses no-ops."""

    def test_unique_replacement(self) -> None:
        """One occurrence is replaced and nothing else changes."""
        self.assertEqual(mc.apply_replacement("a + b\nc", "a + b", "a - b"), "a - b\nc")

    def test_crlf_is_preserved(self) -> None:
        """A multi-line anchor written with LF matches a CRLF file."""
        text = "x = 1\r\ny = 2\r\n"
        out = mc.apply_replacement(text, "x = 1\ny = 2", "x = 1\ny = 3")
        self.assertEqual(out, "x = 1\r\ny = 3\r\n")

    def test_absent_repeated_and_empty_text_are_refused(self) -> None:
        """Zero or several occurrences, an empty anchor and a no-op raise."""
        for old, new, count in (
            ("q", "r", 1),
            ("a", "b", 1),
            ("", "b", 1),
            ("a", "a", 2),
        ):
            with self.subTest(old=old, new=new, count=count):
                with self.assertRaises(ValueError):
                    mc.apply_replacement("a a", old, new, count)
        self.assertEqual(mc.apply_replacement("a a", "a", "b", 2), "b b")


class SyntheticRepositoryTests(unittest.TestCase):
    """Every verdict of the runner on a small repository."""

    def setUp(self) -> None:
        """Create the repository in a temporary directory."""
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = make_repo(Path(self._tmp.name))

    def mutant(self, name: str, old: str, new: str, tests: tuple[str, ...]):  # type: ignore[no-untyped-def]
        """Build a mutant of ``calc.py``."""
        return mc.Mutant(name, "uncertis/calc.py", old, new, tests)

    def test_killed_survived_invalid_and_error(self) -> None:
        """A noticed mutant is killed; an unnoticed one survives; bad ones say so."""
        good = ("test_calc.AddTests",)
        cases = {
            "killed": self.mutant("k", "return a + b", "return a - b", good),
            "survived": self.mutant("s", "return x * 2", "return x * 3", good),
            "invalid": self.mutant("i", "no such text", "other", good),
            "syntax": self.mutant("y", "return a + b", "return a +", good),
            "error": self.mutant("e", "return a + b", "return a - b", ("test_nope",)),
        }
        got = {
            key: mc.run_mutant(m, self.root, scratch=Path(self._tmp.name))
            for key, m in cases.items()
        }
        self.assertEqual(got["killed"].verdict, "killed")
        self.assertGreaterEqual(got["killed"].failures, 1)
        self.assertEqual(got["killed"].failed, ("test_calc.AddTests.test_add",))
        self.assertEqual(got["survived"].verdict, "survived")
        self.assertEqual(got["invalid"].verdict, "invalid")
        self.assertEqual(got["syntax"].verdict, "invalid")
        self.assertIn("compile", got["syntax"].detail)
        self.assertEqual(got["error"].verdict, "error")

    def test_failing_baseline_makes_every_verdict_an_error(self) -> None:
        """A kill on a test set that already fails proves nothing."""
        broken = self.mutant(
            "b", "return a + b", "return a - b", ("test_calc.BrokenTests",)
        )
        fine = self.mutant("f", "return a + b", "return a - b", ("test_calc.AddTests",))
        results = mc.check_mutants(
            (broken, fine), self.root, scratch=Path(self._tmp.name)
        )
        self.assertEqual([r.verdict for r in results], ["error", "killed"])
        self.assertIn("baseline", results[0].detail)

    def test_all_skipped_test_set_is_an_error_not_a_survivor(self) -> None:
        """A set whose tests are all skipped executes nothing: baseline error."""
        gated = self.mutant(
            "g", "return a + b", "return a - b", ("test_calc.SkippedTests",)
        )
        (result,) = mc.check_mutants((gated,), self.root, scratch=Path(self._tmp.name))
        self.assertEqual(result.verdict, "error")
        self.assertIn("baseline", result.detail)
        direct = mc.run_mutant(gated, self.root, scratch=Path(self._tmp.name))
        self.assertEqual(direct.verdict, "error")

    def test_executed_count_does_not_depend_on_the_report_layout(self) -> None:
        """Expected failures, warnings, stderr text and subtests are counted."""
        scratch = Path(self._tmp.name)
        expected = self.mutant(
            "x", "return a + b", "return a - b", ("test_calc.ExpectedFailureOnlyTests",)
        )
        noisy = self.mutant(
            "n", "return a + b", "return a - b", ("test_calc.NoisyTests",)
        )
        results = mc.check_mutants((expected, noisy), self.root, scratch=scratch)
        # An expected-failure-only set runs one test and notices nothing.
        self.assertEqual(results[0].verdict, "survived", results[0])
        self.assertEqual(results[0].tests_run, 1)
        # Warnings and stderr text do not hide the tests; failing subtests count.
        self.assertEqual(results[1].verdict, "killed", results[1])
        self.assertGreaterEqual(results[1].tests_run, 2)
        direct = mc.run_mutant(noisy, self.root, scratch=scratch)
        self.assertEqual(direct.verdict, "killed")

    def test_a_path_outside_the_copy_is_invalid_and_nothing_is_touched(self) -> None:
        """An absolute path or a ``..`` path never reaches a file outside the copy."""
        victim = Path(self._tmp.name) / "victim.py"
        victim.write_bytes(b"VALUE = 1\n")
        stamp = (1_500_000_000, 1_500_000_000)
        os.utime(victim, stamp)
        before = (victim.read_bytes(), victim.stat().st_mtime)
        good = ("test_calc.AddTests",)
        for path in (str(victim), "../../victim.py", "../victim.py"):
            with self.subTest(path=path):
                m = mc.Mutant("esc", path, "VALUE = 1", "VALUE = 2", good)
                result = mc.run_mutant(m, self.root, scratch=Path(self._tmp.name))
                self.assertEqual(result.verdict, "invalid", result)
                self.assertIn("outside", result.detail)
        self.assertEqual(before, (victim.read_bytes(), victim.stat().st_mtime))

    def test_one_copy_is_restored_between_mutants_and_source_is_untouched(
        self,
    ) -> None:
        """Mutants do not leak into each other; the trees keep their hash."""
        good = ("test_calc.AddTests",)
        kill = self.mutant("k", "return a + b", "return a - b", good)
        survivor = self.mutant("s", "return x * 2", "return x * 3", good)
        before = mc.tree_digest(self.root / "src", self.root / "tests")
        results = mc.check_mutants(
            (kill, survivor, kill), self.root, scratch=Path(self._tmp.name)
        )
        self.assertEqual([r.verdict for r in results], ["killed", "survived", "killed"])
        self.assertEqual(before, mc.tree_digest(self.root / "src", self.root / "tests"))
        source = (self.root / "src/uncertis/calc.py").read_bytes()
        self.assertIn(b"a + b", source)
        self.assertNotIn(b"a - b", source)

    def test_tree_digest_sees_a_change_and_ignores_bytecode(self) -> None:
        """One changed byte changes the digest; a ``__pycache__`` file does not."""
        src = self.root / "src"
        before = mc.tree_digest(src)
        cache = src / "uncertis" / "__pycache__"
        cache.mkdir()
        (cache / "calc.cpython-312.pyc").write_bytes(b"x")
        self.assertEqual(mc.tree_digest(src), before)
        path = src / "uncertis" / "calc.py"
        path.write_bytes(path.read_bytes().replace(b"a + b", b"a - b"))
        self.assertNotEqual(mc.tree_digest(src), before)

    def test_crlf_source_file_is_mutated_and_killed(self) -> None:
        """A CRLF file takes an LF anchor and the mutant is still judged."""
        with tempfile.TemporaryDirectory() as other:
            root = make_repo(Path(other), newline="\r\n")
            m = self.mutant(
                "crlf",
                "def add(a, b):\n    return a + b",
                "def add(a, b):\n    return a - b",
                ("test_calc.AddTests",),
            )
            result = mc.run_mutant(m, root, scratch=Path(other))
            self.assertEqual(result.verdict, "killed")


class DefaultMutantListTests(unittest.TestCase):
    """The shipped list: anchors apply, names are unique, five or more mutants."""

    def test_list_shape(self) -> None:
        """At least five mutants, unique names, each with an origin and tests."""
        names = [m.name for m in mc.DEFAULT_MUTANTS]
        self.assertGreaterEqual(len(names), 5)
        self.assertEqual(len(names), len(set(names)))
        for m in mc.DEFAULT_MUTANTS:
            self.assertTrue(m.origin and m.meaning and m.tests, m.name)

    def test_every_anchor_applies_and_compiles(self) -> None:
        """Each replacement matches the real file exactly once and still compiles."""
        for m in mc.DEFAULT_MUTANTS:
            with self.subTest(m.name):
                text = (ROOT / "src" / m.path).read_bytes().decode("utf-8")
                mutated = mc.apply_replacement(text, m.old, m.new, m.count)
                compile(mutated, m.path, "exec")
                self.assertNotEqual(mutated, text)
                for test_id in m.tests:
                    self.assertTrue(
                        (ROOT / "tests" / (test_id.split(".")[0] + ".py")).is_file()
                    )

    @unittest.skipUnless(SLOW, "slow tier: copies and hashes the real tree")
    def test_one_real_mutant_is_killed_and_the_trees_are_untouched(self) -> None:
        """A real mutant is killed; the hash of ``src`` and ``tests`` is unchanged."""
        chosen = [
            m
            for m in mc.DEFAULT_MUTANTS
            if m.name == "evaluation_cache_set_key_keeps_entries"
        ]
        self.assertEqual(len(chosen), 1)
        before = mc.tree_digest(ROOT / "src", ROOT / "tests")
        results = mc.check_mutants(chosen, ROOT)
        self.assertEqual(before, mc.tree_digest(ROOT / "src", ROOT / "tests"))
        self.assertEqual([r.verdict for r in results], ["killed"], results)

    @unittest.skipUnless(SLOW, "slow tier: runs every listed mutant, several minutes")
    def test_every_listed_mutant_is_killed_slow_tier(self) -> None:
        """No listed mutant survives; a survivor would be a finding."""
        before = mc.tree_digest(ROOT / "src", ROOT / "tests")
        results = mc.check_mutants(mc.DEFAULT_MUTANTS, ROOT)
        self.assertEqual(before, mc.tree_digest(ROOT / "src", ROOT / "tests"))
        for r in results:
            with self.subTest(r.name):
                self.assertEqual(r.verdict, "killed", r)


class ToyCache:
    """A cache keyed on ``x`` only, whose output also depends on ``scale``."""

    def __init__(self, scale: float = 1.0, *, stale: bool) -> None:
        """Store the scale and whether the key forgets it."""
        self.scale = scale
        self.stale = stale
        self._memo: dict[object, tuple[float, ...]] = {}

    def value(self, x: float) -> tuple[float, ...]:
        """Return ``(scale * x, x)`` from the cache when the key matches."""
        key: object = x if self.stale else (x, self.scale)
        if key not in self._memo:
            self._memo[key] = (self.scale * x, x)
        return self._memo[key]


class StaleCacheHelperTests(unittest.TestCase):
    """A stale toy cache is caught, a correct one passes, a vacuous test is refused."""

    def run_toy(self, stale: bool, change: float = 3.0) -> StaleCacheReport:
        """Check a toy cache whose ``scale`` is changed after a warm call."""

        def mutate(obj: object) -> None:
            assert isinstance(obj, ToyCache)
            obj.scale = change

        return stale_cache_check(
            lambda: ToyCache(1.0, stale=stale),
            lambda obj: obj.value(2.0),  # type: ignore[attr-defined]
            mutate,
            name="scale",
        )

    def test_deliberately_stale_cache_is_caught(self) -> None:
        """The stale toy returns the old value; the report says so."""
        report = self.run_toy(True)
        self.assertTrue(report.stale)
        self.assertEqual(report.before, (2.0, 2.0))
        self.assertEqual(report.after, (2.0, 2.0))
        self.assertEqual(report.expected, (6.0, 2.0))
        with self.assertRaises(AssertionError):
            assert_cache_invalidated(
                lambda: ToyCache(1.0, stale=True),
                lambda obj: obj.value(2.0),  # type: ignore[attr-defined]
                lambda obj: setattr(obj, "scale", 3.0),
                name="scale",
            )

    def test_correct_cache_passes(self) -> None:
        """The toy keyed on ``(x, scale)`` follows the change."""
        report = self.run_toy(False)
        self.assertFalse(report.stale)
        self.assertEqual(report.after, (6.0, 2.0))

    def test_mutation_that_changes_nothing_is_refused(self) -> None:
        """Setting the scale to its current value proves nothing: the helper says so."""
        with self.assertRaises(VacuousMutationError):
            self.run_toy(True, change=1.0)

    def test_relative_tolerance(self) -> None:
        """A change below ``rel_tol`` is vacuous; at ``rel_tol = 0`` it is seen."""
        args = (
            lambda: ToyCache(1.0, stale=True),
            lambda obj: obj.value(2.0),  # type: ignore[attr-defined]
            lambda obj: setattr(obj, "scale", 1.0 + 1e-12),
        )
        self.assertTrue(stale_cache_check(*args).stale)
        with self.assertRaises(VacuousMutationError):
            stale_cache_check(*args, rel_tol=1e-6)


class RealCacheTests(unittest.TestCase):
    """The helper applied to the caches found in the repository."""

    def test_evaluation_context_follows_its_key_not_a_hidden_attribute(self) -> None:
        """Changing the key invalidates; changing state outside the key does not."""

        class Model:
            gain = 1.0

        def build() -> tuple[Model, EvaluationContext]:
            return Model(), EvaluationContext(EvaluationKey(model_version=1))

        def observe(pair: object) -> object:
            model, ctx = pair  # type: ignore[misc]
            record = ctx.evaluate("value", (1.5,), lambda: model.gain * 3.0)
            return record.value

        def with_key(pair: object) -> None:
            model, ctx = pair  # type: ignore[misc]
            model.gain = 2.0
            ctx.update_key(model_version=2)

        def without_key(pair: object) -> None:
            pair[0].gain = 2.0  # type: ignore[index]

        self.assertFalse(
            assert_cache_invalidated(build, observe, with_key, name="gain+key").stale
        )
        # The documented assumption of the context: state outside the key is
        # invisible to it, and the helper reports exactly that.
        self.assertTrue(stale_cache_check(build, observe, without_key).stale)

    def test_orbit_model_linearization_cache_follows_every_attribute(self) -> None:
        """``jvp`` and ``vjp`` after assigning an attribute equal a fresh model."""
        x = (1.0, 0.0, 0.0, 1.0)
        v = (1.0, 0.0, 0.0, 0.0)
        w = (1.0, -2.0)

        def build() -> TwoBodyRangeModel:
            return TwoBodyRangeModel(
                (0.5, 1.0), ((3.0, 0.0),), mu=1.0, steps_per_interval=8
            )

        def observe(model: object) -> object:
            return model.jvp(x, v) + model.vjp(x, w)  # type: ignore[attr-defined]

        changes = {
            "mu": 2.0,
            "stations": ((0.0, 3.5),),
            "times": (0.25, 0.75),
            "steps_per_interval": 5,
        }
        for name, value in changes.items():
            with self.subTest(name):
                assert_cache_invalidated(
                    build,
                    observe,
                    lambda obj, n=name, val=value: setattr(obj, n, val),
                    name=name,
                    rel_tol=1e-12,
                )

    def test_elliptic_diffusion_boundary_is_not_served_stale(self) -> None:
        """``boundary`` assigned after a call: the helper finds no stale value."""
        x = (0.1, 0.2, 0.3, 0.4)
        for sensors in ((0.3, 0.6), (0.05, 0.6)):
            with self.subTest(sensors=sensors):
                assert_cache_invalidated(
                    lambda s=sensors: EllipticDiffusion1D(
                        4, sensors=s, boundary=(0.0, 1.0)
                    ),
                    lambda m: m.value(x),  # type: ignore[attr-defined]
                    lambda m: setattr(m, "boundary", (2.0, 3.0)),
                    name="boundary",
                    rel_tol=1e-13,
                )


class EllipticDiffusionBoundaryTests(unittest.TestCase):
    """Regression tests of ``EllipticDiffusion1D`` after its boundary was fixed.

    Before the fix the cache was keyed on ``x`` only and the boundary term of
    the readings was computed once in ``__init__``: a sensor in the first or
    last half-cell (here 0.05 on four cells) returned the construction-time
    boundary, with or without a warm cache. The oracle is linearity: with no
    source the state is ``u_(a,b) = a + (b - a) u_(0,1)``, and so are the
    sensor readings (the interpolation weights sum to one).
    """

    X = (0.1, 0.2, 0.3, 0.4)
    SENSORS = (0.05, 0.3, 0.6)

    def model(self, boundary: tuple[float, float]) -> EllipticDiffusion1D:
        """Build the model with the given boundary."""
        return EllipticDiffusion1D(4, sensors=self.SENSORS, boundary=boundary)

    def linear_prediction(self, a: float, b: float) -> list[float]:
        """Return ``a + (b - a) G_(0,1)(x)`` from a model with boundary (0, 1)."""
        base = self.model((0.0, 1.0)).value(self.X)
        return [a + (b - a) * v for v in base]

    def assert_close(self, got: tuple[float, ...], want: list[float]) -> None:
        """Compare element-wise within 1e-12."""
        self.assertEqual(len(got), len(want))
        for g, w in zip(got, want, strict=True):
            self.assertAlmostEqual(g, w, delta=1e-12)

    def test_assigned_before_any_call(self) -> None:
        """Assignment before the first call is honoured at the 0.05 sensor."""
        m = self.model((0.0, 1.0))
        m.boundary = (2.0, 3.0)
        self.assert_close(m.value(self.X), self.linear_prediction(2.0, 3.0))
        self.assertEqual(m.value(self.X), self.model((2.0, 3.0)).value(self.X))

    def test_assigned_after_a_call_same_and_new_point(self) -> None:
        """Assignment after a warm call: same ``x`` and a new ``x`` both follow it."""
        m = self.model((0.0, 1.0))
        m.value(self.X)
        m.boundary = (2.0, 3.0)
        fresh = self.model((2.0, 3.0))
        self.assertEqual(m.value(self.X), fresh.value(self.X))
        self.assert_close(m.value(self.X), self.linear_prediction(2.0, 3.0))
        other = (0.0, 0.0, 0.0, 0.0)
        self.assertEqual(m.value(other), fresh.value(other))
        self.assertEqual(m.state(other), fresh.state(other))

    def test_derivative_routes_follow_the_assignment(self) -> None:
        """``state``, ``system``, ``jvp`` and ``vjp`` agree with a fresh model."""
        m = self.model((0.0, 1.0))
        m.value(self.X)
        m.vjp(self.X, (1.0, 0.0, 0.0))
        m.boundary = (-1.0, 4.0)
        fresh = self.model((-1.0, 4.0))
        v = (1.0, -0.5, 0.25, 2.0)
        w = (1.0, 0.0, -1.0)
        self.assertEqual(m.state(self.X), fresh.state(self.X))
        self.assertEqual(m.system(self.X), fresh.system(self.X))
        self.assertEqual(m.jvp(self.X, v), fresh.jvp(self.X, v))
        self.assertEqual(m.vjp(self.X, w), fresh.vjp(self.X, w))

    def test_unchanged_boundary_still_hits_the_cache(self) -> None:
        """The key is not too fine: same ``x`` and boundary, one forward solve."""
        m = self.model((0.0, 1.0))
        m.value(self.X)
        m.boundary = (0.0, 1.0)
        m.value(self.X)
        m.jvp(self.X, (1.0, 0.0, 0.0, 0.0))
        self.assertEqual(m.counts.forward, 1)
        m.boundary = (0.0, 2.0)
        m.value(self.X)
        self.assertEqual(m.counts.forward, 2)

    def test_other_documented_attributes_are_read_only(self) -> None:
        """``cells``, ``length`` and ``sensors`` raise on assignment."""
        m = self.model((0.0, 1.0))
        for name, value in (("cells", 5), ("length", 2.0), ("sensors", (0.1,))):
            with self.subTest(name=name):
                with self.assertRaises(AttributeError):
                    setattr(m, name, value)
        self.assertEqual((m.cells, m.length, m.sensors), (4, 1.0, self.SENSORS))
        self.assertEqual(m.output_dimension, 3)

    def test_boundary_setter_validates(self) -> None:
        """A non-finite or wrongly sized boundary is refused and leaves the old one."""
        m = self.model((0.0, 1.0))
        for bad in ((0.0, float("nan")), (1.0,), (1.0, 2.0, 3.0), (float("inf"), 0.0)):
            with self.subTest(bad=bad):
                with self.assertRaises((ValueError, TypeError)):
                    m.boundary = bad  # type: ignore[assignment]
        self.assertEqual(m.boundary, (0.0, 1.0))


class EllipticDiffusion2DAttributeTests(unittest.TestCase):
    """The attributes of ``EllipticDiffusion2D`` are fixed at construction.

    Before the fix they were assignable although the sensor operator, the grid
    and the right-hand side are built in ``__init__`` and the cached evaluation
    holds the factorization of the chosen solver: a ``solver`` change after a
    warm call made ``jvp`` fail, a ``tolerance`` change returned the old state,
    and ``sensors``, ``lengths`` or ``average_radius`` gave wrong readings even
    before any call.
    """

    X = tuple(0.1 * k - 0.7 for k in range(16))
    NAMES = ("nx", "ny", "lengths", "sensors", "average_radius", "solver", "tolerance")
    NEW = {
        "nx": 5,
        "ny": 5,
        "lengths": (2.0, 1.0),
        "sensors": ((0.2, 0.2),),
        "average_radius": 0.1,
        "solver": "banded_cholesky",
        "tolerance": 1e-2,
    }

    def model(self, **kw: object) -> EllipticDiffusion2D:
        """Build the 4 x 4 model with the reviewer's sensors."""
        args: dict[str, object] = {
            "sensors": ((0.3, 0.4), (0.7, 0.6)),
            "source": 1.0,
        }
        args.update(kw)
        return EllipticDiffusion2D(4, 4, **args)  # type: ignore[arg-type]

    def test_every_documented_attribute_is_read_only(self) -> None:
        """Assignment raises ``AttributeError`` before and after a warm call."""
        for warm in (False, True):
            m = self.model()
            if warm:
                m.value(self.X)
            for name in self.NAMES:
                with self.subTest(name=name, warm=warm):
                    with self.assertRaises(AttributeError):
                        setattr(m, name, self.NEW[name])

    def test_failed_assignment_leaves_the_model_consistent(self) -> None:
        """After refused assignments, all derivative routes equal a fresh model."""
        m = self.model()
        m.value(self.X)
        for name in self.NAMES:
            try:
                setattr(m, name, self.NEW[name])
            except AttributeError:
                pass
        fresh = self.model()
        v = tuple(0.01 * k for k in range(16))
        w = (1.0, -2.0)
        self.assertEqual(m.value(self.X), fresh.value(self.X))
        self.assertEqual(m.jvp(self.X, v), fresh.jvp(self.X, v))
        self.assertEqual(m.vjp(self.X, w), fresh.vjp(self.X, w))
        self.assertEqual((m.nx, m.ny, m.solver, m.tolerance), (4, 4, "pcg", 1e-12))

    def test_solver_and_tolerance_are_chosen_at_construction(self) -> None:
        """Models built with another solver or tolerance work from the start."""
        base = self.model()
        chol = self.model(solver="banded_cholesky")
        loose = self.model(tolerance=1e-2)
        v = tuple(0.01 * k for k in range(16))
        for m in (chol, loose):
            m.value(self.X)
            self.assertEqual(len(m.jvp(self.X, v)), 2)
        for a, b in zip(base.value(self.X), chol.value(self.X), strict=True):
            self.assertAlmostEqual(a, b, delta=1e-9)
        self.assertEqual(loose.solver, "pcg")
        self.assertEqual(loose.tolerance, 1e-2)

    def test_refine_keeps_the_constructed_values(self) -> None:
        """``refined`` rebuilds from the read-only attributes."""
        m = self.model(solver="banded_cholesky", tolerance=1e-8, average_radius=0.1)
        r = m.refined(2)
        self.assertEqual((r.nx, r.ny), (8, 8))
        self.assertEqual(
            (r.solver, r.tolerance, r.average_radius), (m.solver, 1e-8, 0.1)
        )
        self.assertEqual(r.sensors, m.sensors)
        self.assertEqual(r.lengths, m.lengths)


class RssTests(unittest.TestCase):
    """Process memory is positive, ordered and grows with a held allocation."""

    @unittest.skipUnless(
        sys.platform == "win32" or sys.platform.startswith("linux"),
        "RSS reader implemented for Windows and Linux",
    )
    def test_snapshot_is_positive_and_ordered(self) -> None:
        """Current RSS is positive, at most the peak, and the method is named."""
        snap = rss_snapshot()
        self.assertIsInstance(snap, RssSnapshot)
        self.assertIsNotNone(snap.current_bytes)
        assert snap.current_bytes is not None and snap.peak_bytes is not None
        self.assertGreater(snap.current_bytes, 1_000_000)
        self.assertGreaterEqual(snap.peak_bytes, snap.current_bytes)
        self.assertTrue(snap.method.startswith(("windows:", "linux:")), snap.method)

    @unittest.skipUnless(
        sys.platform == "win32" or sys.platform.startswith("linux"),
        "RSS reader implemented for Windows and Linux",
    )
    def test_rss_grows_when_a_known_allocation_is_held(self) -> None:
        """Holding 64 MiB of touched pages raises RSS by at least half of it.

        The pages come from an anonymous mapping: ``malloc`` may serve a large
        request from memory that an earlier test freed and that is still
        resident, and RSS then does not grow at all.
        """
        size = 64 * 1024 * 1024
        before = rss_snapshot().current_bytes
        with mmap.mmap(-1, size) as held:
            for offset in range(0, size, 4096):
                held[offset] = 1
            during = rss_snapshot().current_bytes
            self.assertEqual(held[0], 1)
        assert before is not None and during is not None
        self.assertGreater(during - before, size // 2)

    def test_linux_reader_parses_proc_status(self) -> None:
        """``/proc/self/status`` text gives bytes from kibibytes (any platform)."""
        text = "Name:\tpython\nVmHWM:\t   2048 kB\nVmRSS:\t   1024 kB\n"
        with mock.patch("builtins.open", mock.mock_open(read_data=text)):
            snap = rr._rss_linux()
        assert snap is not None
        self.assertEqual(
            (snap.current_bytes, snap.peak_bytes), (1024 * 1024, 2048 * 1024)
        )
        with mock.patch("builtins.open", mock.mock_open(read_data="Name:\tx\n")):
            self.assertIsNone(rr._rss_linux())

    def test_missing_source_is_none_not_zero(self) -> None:
        """When no reader works the snapshot is ``None`` with method ``unavailable``."""
        with (
            mock.patch.object(rr, "_rss_windows", return_value=None),
            mock.patch.object(rr, "_rss_linux", return_value=None),
            mock.patch.object(rr, "_rss_posix_peak", return_value=None),
        ):
            snap = rss_snapshot()
        self.assertEqual(snap, RssSnapshot(None, None, "unavailable"))


class MeasureResourcesTests(unittest.TestCase):
    """``measure_resources`` records counts, methods and plausible numbers."""

    def test_counts_fields_and_methods(self) -> None:
        """The callable runs warmup + repeats + one traced run; fields agree."""
        calls: list[int] = []

        def work() -> int:
            calls.append(1)
            return sum(range(2000))

        result, rec = measure_resources(work, label="sum", repeats=5, warmup=2)
        self.assertEqual(result, sum(range(2000)))
        self.assertEqual(len(calls), 2 + 5 + 1)
        self.assertIsInstance(rec, ResourceRecord)
        self.assertEqual((rec.label, rec.repeats, rec.warmup), ("sum", 5, 2))
        self.assertEqual(len(rec.wall_seconds), 5)
        self.assertTrue(all(0.0 < t < 60.0 for t in rec.wall_seconds))
        self.assertEqual(rec.wall_median_seconds, statistics.median(rec.wall_seconds))
        self.assertEqual(
            rec.wall_spread_seconds, max(rec.wall_seconds) - min(rec.wall_seconds)
        )
        methods = dict(rec.methods)
        self.assertEqual(set(methods), {"rss", "tracemalloc", "wall"})
        self.assertIn("perf_counter", methods["wall"])
        self.assertIn("tracemalloc", methods["tracemalloc"])
        self.assertIsNotNone(rec.tracemalloc_peak_bytes)
        self.assertTrue(rec.python.startswith(platform.python_implementation()))

    def test_traced_peak_sees_a_known_allocation(self) -> None:
        """A list of 100000 pointers is at least 800 kB of traced memory."""

        def work() -> int:
            data = [None] * 100_000
            return len(data)

        _, rec = measure_resources(work, label="list", repeats=1, warmup=0)
        self.assertGreaterEqual(rec.tracemalloc_peak_bytes or 0, 800_000)
        self.assertFalse(tracemalloc.is_tracing())

    def test_tracing_off_gives_none_and_one_run_less(self) -> None:
        """``trace_memory=False`` records ``None`` and does not make the extra run."""
        calls: list[int] = []
        _, rec = measure_resources(
            lambda: calls.append(1),
            label="off",
            repeats=3,
            warmup=0,
            trace_memory=False,
        )
        self.assertEqual(len(calls), 3)
        self.assertIsNone(rec.tracemalloc_peak_bytes)
        self.assertEqual(dict(rec.methods)["tracemalloc"], "off")

    def test_tracing_already_running_is_left_running(self) -> None:
        """A caller's own ``tracemalloc`` session survives the measurement."""
        tracemalloc.start()
        try:
            measure_resources(lambda: [0] * 1000, label="t", repeats=1, warmup=0)
            self.assertTrue(tracemalloc.is_tracing())
        finally:
            tracemalloc.stop()

    @unittest.skipUnless(
        sys.platform == "win32" or sys.platform.startswith("linux"),
        "RSS reader implemented for Windows and Linux",
    )
    def test_record_shows_rss_growth_of_a_held_allocation(self) -> None:
        """A callable that keeps 48 MiB alive raises ``rss_after`` over before.

        The pages come from an anonymous mapping, as in ``RssTests``.
        """
        held: list[mmap.mmap] = []
        size = 48 * 1024 * 1024

        def work() -> int:
            if not held:
                block = mmap.mmap(-1, size)
                self.addCleanup(block.close)
                for offset in range(0, size, 4096):
                    block[offset] = 1
                held.append(block)
            return len(held)

        _, rec = measure_resources(
            work, label="hold", repeats=1, warmup=0, trace_memory=False
        )
        assert rec.rss_before_bytes is not None and rec.rss_after_bytes is not None
        self.assertGreater(rec.rss_after_bytes - rec.rss_before_bytes, size // 2)
        assert rec.rss_peak_bytes is not None
        self.assertGreaterEqual(rec.rss_peak_bytes, rec.rss_after_bytes)

    def test_json_round_trip_and_digest(self) -> None:
        """The canonical JSON holds every field; the digest is a SHA-256 of it."""
        _, rec = measure_resources(lambda: 1, label="json", repeats=2, warmup=0)
        data = json.loads(rec.to_json())
        self.assertEqual(data["label"], "json")
        self.assertEqual(data["schema_version"], rr.RESOURCE_RECORD_SCHEMA_VERSION)
        self.assertEqual(len(data["wall_seconds"]), 2)
        self.assertEqual(data["methods"], dict(rec.methods))
        self.assertTrue(rec.digest().startswith("sha256:"))
        self.assertEqual(rec.digest(), rec.digest())
        other = dataclasses.replace(rec, label="other")
        self.assertNotEqual(other.digest(), rec.digest())

    def test_invalid_arguments_and_exceptions(self) -> None:
        """Bad counts are refused; a raising callable propagates, tracing is off."""
        for kwargs in (
            {"label": ""},
            {"label": "x", "repeats": 0},
            {"label": "x", "warmup": -1},
            {"label": "x", "repeats": True},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    measure_resources(lambda: 1, **kwargs)  # type: ignore[arg-type]

        def boom() -> int:
            raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            measure_resources(boom, label="boom", repeats=1, warmup=0)
        self.assertFalse(tracemalloc.is_tracing())


if __name__ == "__main__":
    unittest.main()
