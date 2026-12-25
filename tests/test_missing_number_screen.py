"""Tests of the screen that repeats the calls of the tests with a missing number.

The screen (``tools/missing_number_screen.py``) is tested on small functions written
here, whose behaviour is known by construction: one refuses NaN, one passes it on, one
loses it in a comparison, one never ends. One test file of the library is screened as an
end-to-end check, with and without the reasons for the cases that are right.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import inspect
import io
import math
import signal
import subprocess
import sys
import tempfile
import types
import unittest
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest import mock

if importlib.util.find_spec("resource") is None:
    raise unittest.SkipTest("the screen needs the timers and limits of a POSIX system")

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = ROOT / "docs" / "research" / "missing-number-screen-expected.txt"
_TOOL = ROOT / "tools" / "missing_number_screen.py"
_SPEC = importlib.util.spec_from_file_location("missing_number_screen", _TOOL)
assert _SPEC is not None and _SPEC.loader is not None
screen = importlib.util.module_from_spec(_SPEC)
sys.modules["missing_number_screen"] = screen
_SPEC.loader.exec_module(screen)


@dataclass(frozen=True)
class Fit:
    """A result with a number and an entry that says how it went."""

    value: float
    converged: bool = True
    message: str = "done"


def refusing(values: Sequence[float]) -> float:
    """Return the sum of finite numbers."""
    if not all(map(math.isfinite, values)):
        raise ValueError("values must be finite")
    return math.fsum(values)


def largest(values: Sequence[float]) -> float:
    """Return the largest number; ``max`` passes over NaN unless it comes first."""
    return max(0.0, *values)


def endless(x: float) -> float:
    """Halve a number until it is small; NaN never is."""
    while not x <= 1.0:
        x = x / 2.0
    return x


def _call(function: Any, *args: Any, **options: Any) -> Any:
    """Return a recorded call of a function."""
    return screen.Call(function.__name__, function, (), args, options)


@contextlib.contextmanager
def _alarm(seconds: float) -> Any:
    """Use the time limit of the screen inside of a test."""
    old = signal.signal(signal.SIGALRM, screen._ring)
    try:
        with mock.patch.object(screen, "CALL_LIMIT", seconds):
            yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old)


class PlaceTests(unittest.TestCase):
    """Where numbers are found and how one is replaced."""

    def test_numbers_and_functions_are_found_in_nested_values(self) -> None:
        """Lists, tuples and dictionaries are searched; texts and flags are not."""
        value = ([1.0, True], {"a": (2, None, "3")}, abs, math.sin, lambda x: x)
        self.assertEqual(
            list(screen.places(value)),
            [((0, 0), "number"), ((1, "a", 0), "number"), ((4,), "function")],
        )

    def test_a_replacement_keeps_types_and_the_original(self) -> None:
        """Only the entry at the place changes, in a copy."""
        value = ([1.0, 2.0], {"a": (3.0,)})
        changed = screen.replaced(value, (1, "a", 0), 9.0)
        self.assertEqual(changed, ([1.0, 2.0], {"a": (9.0,)}))
        self.assertEqual(value, ([1.0, 2.0], {"a": (3.0,)}))
        self.assertIsInstance(changed[1]["a"], tuple)

    def test_arrays_are_copied(self) -> None:
        """One entry of a copy of an array is replaced."""
        try:
            numpy = importlib.import_module("numpy")
        except ImportError:  # pragma: no cover - NumPy is optional
            self.skipTest("NumPy is not installed")
        table = numpy.ones((2, 2))
        path, kind = list(screen.places([table]))[3]
        changed = screen.replaced([table], path, math.nan)[0]
        self.assertEqual(kind, "number")
        self.assertEqual(int(numpy.isnan(changed).sum()), 1)
        self.assertTrue(math.isnan(changed[1, 1]) and table.sum() == 4.0)

    def test_a_given_function_fails_after_some_calls(self) -> None:
        """The first results are good; the first number of later ones is spoiled."""
        used: list[int] = []
        changed = screen.failing(lambda x: (x, 2 * x), 2, math.nan, used)
        self.assertEqual([changed(1.0), changed(2.0)], [(1.0, 2.0), (2.0, 4.0)])
        later = changed(3.0)
        self.assertTrue(math.isnan(later[0]) and later[1] == 6.0)
        self.assertEqual(used, [3])

    def test_results_without_a_number_stay(self) -> None:
        """A text or an object of another kind is returned as it is."""
        self.assertEqual(screen.spoiled("text", math.nan), ("text", False))
        thing = object()
        self.assertEqual(screen.spoiled(thing, math.nan), (thing, False))

    def test_a_function_that_returned_nan_by_itself(self) -> None:
        """Nothing was changed when the good result was missing already."""
        used: list[int] = []
        changed = screen.failing(lambda x: (math.nan, x), 0, math.nan, used)
        self.assertEqual(changed(1.0)[1], 1.0)
        self.assertEqual(used, [])


class ResultTests(unittest.TestCase):
    """What is read from a result."""

    def test_nan_is_seen_in_objects_texts_and_closures(self) -> None:
        """Every place where a reader could find it counts."""
        hidden = math.nan
        seen = [
            Fit(math.nan),
            {"a": [(1.0, complex(0.0, math.nan))]},
            "value nan, error 0.1",
            lambda: hidden,
        ]
        for value in seen:
            with self.subTest(value=value):
                self.assertEqual(screen.count_wrong(value, math.nan), 1)
        for value in (Fit(1.0), "banana", None, [1, "x"], math.inf):
            with self.subTest(value=value):
                self.assertEqual(screen.count_wrong(value, math.nan), 0)

    def test_long_results_are_read_to_the_end(self) -> None:
        """The number of objects is limited, the number of numbers is not."""
        rows = [[1.0] * 50 for _ in range(1000)]
        for place in (0, 999):
            with self.subTest(place):
                rows[place][25] = math.nan
                self.assertEqual(screen.count_wrong([rows, "end"], math.nan), 1)
                rows[place][25] = 1.0

    def test_the_recorder_is_no_part_of_a_result(self) -> None:
        """A result may hold a recorded function, and that one all recorded calls."""
        recorder = screen.Recorder()
        recorder.calls["f"] = [_call(largest, [math.nan])]
        recorded = recorder._function("largest", largest, 0)
        self.assertEqual(screen.count_wrong([recorded, 1.0], math.nan), 0)
        self.assertEqual(screen.count_wrong([recorded, math.nan], math.nan), 1)

    def test_an_infinite_number_may_become_nan(self) -> None:
        """For an infinite argument both are a visible result."""
        for value in (math.inf, -math.inf, math.nan, "inf"):
            self.assertEqual(screen.count_wrong([value], math.inf), 1)
        self.assertEqual(screen.count_wrong([1.0], math.inf), 0)

    def test_a_result_that_holds_nan_by_itself(self) -> None:
        """One more NaN than in the good answer is visible."""

        def pair(x: float) -> tuple[float, float]:
            """Return the number and an entry that is always missing."""
            return x, math.nan

        draw = screen.random.Random(1)
        with _alarm(0.5):
            rows = screen.screen_call(_call(pair, 1.0), [math.nan], draw)
        self.assertEqual([row["outcome"] for row in rows], ["visible"])

    def test_numbers_in_a_message_are_no_flag(self) -> None:
        """Two messages that differ in a number say the same; other words do not."""
        one = screen.flags(Fit(1.0, message="error 1.5e-9 after 7 steps"))
        two = screen.flags(Fit(2.0, message="error 2.5e-3 after 9 steps"))
        self.assertEqual(one, two)
        self.assertNotEqual(one, screen.flags(Fit(1.0, message="stopped")))
        self.assertNotEqual(one, screen.flags(Fit(1.0, converged=False)))

    def test_counts_of_failures_are_a_flag(self) -> None:
        """A count for each chain counts as one number does; real numbers do not."""

        def of(counts: object) -> Any:
            """Return the flags of a result with this entry."""
            return screen.flags(types.SimpleNamespace(divergences=counts))

        self.assertNotEqual(of((0, 0)), of((0, 3)))
        self.assertNotEqual(of([True, False]), of([True, True]))
        self.assertEqual(of((0, 0.25)), ())


class OutcomeTests(unittest.TestCase):
    """The outcome of calls whose behaviour is known."""

    def _outcomes(self, function: Any, *args: Any, **options: Any) -> set[str]:
        """Return the outcomes of all changed forms of a call."""
        draw = screen.random.Random(1)
        with _alarm(0.2):
            rows = screen.screen_call(
                _call(function, *args, **options), [math.nan], draw
            )
        return {row["outcome"] for row in rows}

    def test_a_function_that_refuses(self) -> None:
        """A ``ValueError`` is the wanted outcome."""
        self.assertEqual(self._outcomes(refusing, [1.0, 2.0, 3.0]), {"refused"})

    def test_a_function_that_passes_it_on(self) -> None:
        """A result that is not a number is visible."""
        self.assertEqual(self._outcomes(lambda x: 2.0 * x, 3.0), {"visible"})

    def test_a_comparison_that_loses_it(self) -> None:
        """The largest of the other numbers is an ordinary answer."""
        self.assertEqual(self._outcomes(largest, [1.0, 3.0]), {"silent", "unread"})

    def test_an_option_that_is_not_read(self) -> None:
        """The answer is the one of the good call."""

        def scaled(x: float, *, tolerance: float) -> float:
            """Return twice the number."""
            return 2.0 * x

        rows = self._outcomes(scaled, 1.0, tolerance=1e-9)
        self.assertEqual(rows, {"visible", "unread"})

    def test_a_status_that_changes(self) -> None:
        """A result that says that it failed is flagged, not silent."""

        def fitted(x: float) -> Fit:
            """Return the number, or a failed fit."""
            return Fit(x) if x > 0.0 else Fit(0.0, converged=False)

        self.assertEqual(self._outcomes(fitted, 1.0), {"flagged"})

    def test_a_longer_history_is_no_flag(self) -> None:
        """Only an entry that the good answer does not have counts."""
        good = screen.Answer("answer", "1.0", ("reason: step", "converged: True"))
        flags = ("reason: step", "reason: step", "converged: True")
        longer = screen.Answer("answer", "2.0", flags)
        self.assertEqual(screen.outcome_of(good, longer), "silent")
        flags = ("reason: step", "converged: False")
        failed = screen.Answer("answer", "2.0", flags)
        self.assertEqual(screen.outcome_of(good, failed), "flagged")

    def test_a_warning_is_a_flag(self) -> None:
        """A warning tells the caller."""

        def warned(x: float) -> float:
            """Return one, with a warning for anything else."""
            if x != 1.0:
                warnings.warn("not one", stacklevel=2)
            return 1.0

        self.assertEqual(self._outcomes(warned, 1.0), {"flagged"})

    def test_a_loop_without_end(self) -> None:
        """The call is stopped after the time limit."""
        self.assertEqual(self._outcomes(endless, 8.0), {"endless"})

    def test_a_failed_look_up(self) -> None:
        """A message of Python itself is an open case, one with the number is not."""

        def named(x: float) -> str:
            """Return a name from a table by its key."""
            return {1.0: "one"}[x]

        def counted(x: float) -> str:
            """Return a name from a list by its place."""
            return ["one"][0 if x == 1.0 else 5]

        self.assertEqual(self._outcomes(named, 1.0), {"refused"})
        self.assertEqual(self._outcomes(counted, 1.0), {"error"})

    def test_a_function_that_fails_later(self) -> None:
        """A given function that returns NaN from the third call on is found."""

        def smallest(function: Any) -> float:
            """Return the least of five values, passing over NaN."""
            return min(9.0, *(function(k) for k in range(5)))

        self.assertEqual(
            self._outcomes(smallest, lambda k: float(k)), {"silent", "unread"}
        )

    def test_options_that_the_call_leaves_out(self) -> None:
        """They are tried if they take one number, also when the default is None."""

        def solve(
            x: float,
            scale: float = 1.0,
            *,
            tolerance: float = 1e-3,
            steps: int | None = None,
            weights: Sequence[float] | None = None,
            strict: bool = False,
        ) -> float:
            """Return a number; the tolerance is checked and the steps are not."""
            if not tolerance > 0.0:
                raise ValueError("tolerance must be positive")
            return x * scale

        names = [
            _call(solve, 1.0).left_out(),
            _call(solve, 1.0, 2.0, steps=3).left_out(),
            screen.Call("m", Fit.__eq__, (Fit(1.0),), (Fit(1.0),), {}).left_out(),
        ]
        self.assertEqual(names, [["scale", "tolerance", "steps"], ["tolerance"], []])
        draw = screen.random.Random(1)
        with _alarm(0.5):
            rows = screen.screen_call(_call(solve, 1.0), [math.nan], draw)
        self.assertEqual(
            {row["argument"]: row["outcome"] for row in rows},
            {
                "x": "visible",
                "scale": "visible",
                "tolerance": "refused",
                "steps": "unread",
            },
        )

    def test_a_call_that_fails_by_itself_is_left_out(self) -> None:
        """Without a good answer there is nothing to compare."""
        self.assertEqual(self._outcomes(refusing, [math.inf]), set())


class RecorderTests(unittest.TestCase):
    """Which calls are kept."""

    def setUp(self) -> None:
        """Make a module that looks like a part of the library."""
        self.module = types.ModuleType("uncertis_example")
        source = (
            "def outer(x):\n    return inner(x) + 1.0\n"
            "def inner(x):\n    return 2.0 * x\n"
            "class Box:\n"
            "    def __init__(self, size):\n        self.size = size\n"
            "    def scaled(self, by):\n        return Box(self.size * by)\n"
            "    @staticmethod\n    def unit(size=1.0):\n        return Box(size)\n"
            "__all__ = ['outer', 'inner', 'Box']\n"
        )
        exec(source, self.module.__dict__)
        sys.modules["uncertis_example"] = self.module
        self.addCleanup(sys.modules.pop, "uncertis_example")
        self.recorder = screen.Recorder()
        self.recorder.attach([self.module])

    def test_calls_of_the_test_are_kept_and_inner_calls_are_not(self) -> None:
        """The library calls ``inner`` and ``Box`` itself; no test does."""
        m: Any = self.module
        self.assertEqual(m.outer(3.0), 7.0)
        self.assertEqual(m.Box(2.0).scaled(4.0).size, 8.0)
        self.assertEqual(m.Box.unit(size=5.0).size, 5.0)
        names = sorted(self.recorder.calls)
        self.assertEqual(
            names,
            [
                f"uncertis_example.{n}"
                for n in ("Box", "Box.scaled", "Box.unit", "outer")
            ],
        )
        self.assertEqual(len(self.recorder.calls["uncertis_example.Box"]), 1)
        call = self.recorder.calls["uncertis_example.Box.scaled"][0]
        self.assertEqual((call.args, call.argument((0, 0))), ((4.0,), "by"))
        call = self.recorder.calls["uncertis_example.Box"][0]
        self.assertEqual(call.argument((0, 0)), "size")

    def test_one_call_of_each_kind_is_kept(self) -> None:
        """More calls with the same types of arguments add nothing."""
        m: Any = self.module
        for x in (1.0, 2.0, 3):
            m.outer(x)
        self.assertEqual(len(self.recorder.calls["uncertis_example.outer"]), 2)

    def test_restore_puts_the_functions_back(self) -> None:
        """Afterwards nothing is recorded and the functions are the original ones."""
        self.recorder.restore()
        self.recorder.clear()
        self.module.outer(1.0)
        self.assertEqual(self.recorder.calls, {})
        self.assertFalse(hasattr(self.module.outer, "__wrapped__"))
        self.assertIsInstance(
            inspect.getattr_static(self.module.Box, "unit"), staticmethod
        )


class ProcessTests(unittest.TestCase):
    """A search inside of the interpreter does not see the alarm."""

    def test_the_other_files_are_screened(self) -> None:
        """The file in which the process ended is noted, and the next one follows."""
        script = """
import json, os, sys
for test in sys.argv[2:]:
    if test == "bad":
        os._exit(3)
    row = {"test": test, "counts": {"refused nan": 1}}
    with open(sys.argv[1], "a") as log:
        log.write(json.dumps(row) + "\\n")
"""
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "screen.jsonl"
            command = [sys.executable, "-c", script, str(log)]
            screen.screen_part(command, log, ["a", "bad", "b"])
            rows = screen.read_log(log)
        self.assertEqual(list(rows), ["a", "bad", "b"])
        self.assertIn("status 3", rows["bad"]["failed"][0])
        self.assertEqual(rows["b"]["counts"], {"refused nan": 1})

    def test_a_search_that_does_not_end(self) -> None:
        """The process ends after the second limit and says where it was."""
        script = """
import signal, sys
sys.path.insert(0, sys.argv[1])
import missing_number_screen as screen
signal.signal(signal.SIGALRM, screen._ring)
screen.CALL_LIMIT, screen.HARD_LIMIT = 0.1, 0.5
def is_seed(value):
    return value in range(2**62)
screen.attempt(screen.Call("is_seed", is_seed, (), (1.5,), {}), (1.5,), {})
"""
        done = subprocess.run(
            [sys.executable, "-c", script, str(_TOOL.parent)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(done.returncode, 1)
        self.assertIn("in is_seed", done.stderr)


class CommandTests(unittest.TestCase):
    """The tool as a command."""

    def test_open_cases_decide_the_exit_status(self) -> None:
        """A case without a reason gives one, a listed case zero."""
        rows = [
            {
                "counts": {"refused": 3, "unread": 1},
                "functions": ["a.f"],
                "test": "tests/test_a.py",
                "failed": ["test_x (test_a.T.test_x)"],
                "open": [
                    {
                        "name": "a.f",
                        "argument": "x",
                        "place": "()",
                        "number": "nan",
                        "outcome": "unread",
                        "text": "1.0",
                    }
                ],
            }
        ]
        text, new = screen.summary(rows, set())
        self.assertEqual(new, 1)
        self.assertIn("a.f x\n    unread: (): 1.0", text)
        self.assertIn("failed in tests/test_a.py: test_x", text)
        self.assertEqual(screen.summary(rows, {"a.f x"})[1], 0)

    def test_infinite_numbers_are_only_reported(self) -> None:
        """Whether an infinite number has a meaning is for a reader to say."""
        call = _call(largest, [1.0, 3.0])
        with _alarm(0.5):
            found = screen.screen_call(
                call, [math.nan, math.inf], screen.random.Random(1)
            )
        self.assertEqual({row["number"] for row in found}, {"nan", "inf"})
        items = [
            {**row, "outcome": "silent"} for row in found if row["number"] == "inf"
        ]
        rows = [{"counts": {}, "functions": [], "failed": [], "open": items}]
        text, new = screen.summary(rows, set())
        self.assertEqual(new, 0)
        self.assertIn("open cases for inf:\nlargest values", text)

    def test_comments_of_the_list_are_no_names(self) -> None:
        """Reasons stand after ``#``; names are separated by any space."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "expected.txt"
            path.write_text("# reason\n\na.f   x  # more\na.g y\n", encoding="utf-8")
            self.assertEqual(screen.read_expected(path), {"a.f x", "a.g y"})

    def test_an_unknown_file_is_an_error(self) -> None:
        """A misspelled test file is not passed over."""
        out = io.StringIO()
        with contextlib.redirect_stderr(out), self.assertRaises(SystemExit) as caught:
            screen.main(["tests/test_that_is_not_there.py"])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("test_that_is_not_there", out.getvalue())

    def test_one_file_of_the_library(self) -> None:
        """All cases of the status codes are known; without the list there are three."""
        command = [
            sys.executable,
            str(_TOOL),
            "tests/test_solver_status.py",
            "--expect",
        ]
        with tempfile.TemporaryDirectory() as folder:
            empty = Path(folder) / "none.txt"
            empty.write_text("# nothing\n", encoding="utf-8")
            strict = subprocess.run(
                [*command, str(empty)], capture_output=True, text=True, timeout=300
            )
        self.assertEqual(strict.returncode, 1, strict.stdout + strict.stderr)
        self.assertIn("uncertis.core.is_status name", strict.stdout)
        self.assertIn("refused", strict.stdout)
        listed = subprocess.run(
            [*command, str(EXPECTED)], capture_output=True, text=True, timeout=300
        )
        self.assertEqual(listed.returncode, 0, listed.stdout + listed.stderr)

    def test_every_listed_case_is_an_argument_of_a_public_name(self) -> None:
        """The list holds no name that was changed or removed."""
        for case in sorted(screen.read_expected(EXPECTED)):
            with self.subTest(case=case):
                name, argument = case.split()
                item: Any = importlib.import_module("uncertis")
                parts = name.split(".")[1:]
                for k, part in enumerate(parts):
                    if not hasattr(item, part):
                        importlib.import_module("uncertis." + ".".join(parts[: k + 1]))
                    item = getattr(item, part)
                code = inspect.unwrap(item.__init__ if inspect.isclass(item) else item)
                names = inspect.signature(code).parameters
                kinds = {p.kind for p in names.values()}
                self.assertTrue(
                    argument in names
                    or argument == "*args"
                    or inspect.Parameter.VAR_KEYWORD in kinds
                )


if __name__ == "__main__":
    unittest.main()
