r"""Repeat the calls of the tests with a missing number and list the calls that answer.

A missing number (NaN) is part of no valid calculation. A call may refuse it, or pass
it on so that the result shows it. It must not answer with an ordinary number. This
happens without intention, because every comparison with NaN is false: a check
``if x < 0`` lets it pass, a loop ends early, a limit is not applied, ``max`` passes
over it, and as a label it opens a group of its own.

The screen runs test files and records the calls that they make themselves to
functions, classes and methods of the public interface. Every recorded call is made
again as it was, then with one number replaced, with one option that the call leaves
out, and with given functions that return NaN from their first or from their third call
on. The outcome of a changed call is one of

* ``refused``: a ``ValueError``, ``TypeError`` or arithmetic error, or a failed look-up
  with a message of the library or the number in it;
* ``visible``: NaN is in the result, in its text or in the object that was changed;
* ``flagged``: there was a warning, or a status, message or count of failures of the
  result differs from that of the good call;
* ``unread``: the answer is that of the good call, so the number was not used;
* ``silent``: another ordinary answer;
* ``endless``, ``memory``, ``error``: no answer in time, too much memory, or an
  exception that says nothing about the number.

The last five are open cases. Some of them are right: a predicate answers "no", a
factorization reads one triangle, a constant does not depend on the point. They are
listed with the reason in ``docs/research/missing-number-screen-expected.txt``, and with
``--expect`` the exit status is one if another case is found::

    python tools/missing_number_screen.py tests/test_linalg_backend.py
    python tools/missing_number_screen.py --jobs 2 --log screen.jsonl \
        --expect docs/research/missing-number-screen-expected.txt

The time and memory limits need a POSIX system; the tool does not run on Windows.
A run over all test files takes about half an hour on two processors. With ``--log`` it
goes on where it was stopped. With ``--infinite`` numbers are also replaced by infinity.
These cases are printed for reading and do not change the exit status: an infinite span,
limit or level has a meaning.

A call that no test makes itself is not examined, and one number of a call is changed at
a time: a number that is only used together with another option may stay unread. A clean
run is therefore no proof that a function refuses everything it should.

References:
    [REF-PYTHON-MATH], [REF-PYTHON-UNITTEST],
    [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

"""

from __future__ import annotations

import argparse
import cmath
import collections
import contextlib
import copy
import faulthandler
import functools
import importlib
import inspect
import io
import itertools
import json
import math
import os
import random
import re
import resource
import signal
import subprocess
import sys
import tempfile
import time
import types
import unittest
import warnings
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
#: A test may replace the clock of the module ``time``.
_clock = time.perf_counter

#: Outcomes that need a correction or a reason.
OPEN = ("silent", "unread", "endless", "memory", "error")
#: Calls with other argument types that are kept per function and test file.
KEPT_CALLS = 3
#: A call with more numbers, or a slower one, is not repeated.
MOST_NUMBERS = 3000
SLOWEST_CALL = 0.4
#: Messages of Python for an index that does not exist. They do not explain anything.
PLAIN_ERRORS = tuple(
    f"{kind} index out of range" for kind in ("list", "tuple", "string")
)
#: Seconds for one changed call, and for all changed calls of one test file.
CALL_LIMIT = 3.0
FILE_LIMIT = 420.0
#: A loop inside of the interpreter, such as a search in ``range(2**62)``, does not end
#: at the first limit. After this time the process ends and the file is left out.
HARD_LIMIT = 60.0
#: Test files about the repository itself; they make no call of a method.
NOT_SCREENED = (
    "api_reference",
    "architecture",
    "benchmark",
    "ci_",
    "documentation_examples",
    "examples",
    "guide_figures",
    "laboratory",
    "literature_archive",
    "mutation",
    "missing_number_screen",
    "oracle_registry",
    "packaging",
    "presentation",
    "proof_matrix",
    "release_evidence",
    "scientific_attributions",
    "typed",
    "ykn_contracts",
)
#: Attributes of a result that say how a calculation went.
FLAG = re.compile(
    r"converged|success|status|complete|message|reason|warning|note|fail|excluded|"
    r"nonfinite|diverg|reject|stationary|valid|met$|violation|outcome|diagnos|problem"
)


class _TooLong(BaseException):
    """The time of a call is over.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """


def _ring(*_: object) -> None:
    """End the running call.

    Raises:
        _TooLong: Always.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    raise _TooLong


def places(value: object, path: tuple[Any, ...] = ()) -> Iterator[tuple[Any, str]]:
    """Yield where a value holds numbers and functions, as ``(path, kind)``.

    Lists, tuples, dictionaries and arrays of floats are searched.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        yield path, "number"
    elif type(value) in (list, tuple):
        for index, item in enumerate(value):  # type: ignore[arg-type,var-annotated]
            yield from places(item, (*path, index))
    elif type(value) is dict:
        for key, item in value.items():
            yield from places(item, (*path, key))
    elif _is_array(value):
        for index in range(min(value.size, 50)):  # type: ignore[attr-defined]
            yield (*path, ("flat", index)), "number"
    elif isinstance(value, (types.FunctionType, types.MethodType, functools.partial)):
        yield path, "function"


def _is_array(value: object) -> bool:
    """Whether a value is a NumPy array of floats that is not a single number.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    return (
        type(value).__module__ == "numpy"
        and getattr(value, "ndim", 0) > 0
        and getattr(value, "dtype", None) is not None
        and value.dtype.kind == "f"  # type: ignore[attr-defined]
    )


def replaced(value: Any, path: Sequence[Any], new: object) -> Any:
    """Return a copy of a nested value with another entry at one place.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if not path:
        return new
    head, rest = path[0], path[1:]
    if isinstance(head, tuple) and head and head[0] == "flat":
        changed = value.copy()
        changed.flat[head[1]] = new
        return changed
    if type(value) is dict:
        return {**value, head: replaced(value.get(head), rest, new)}
    items = list(value)
    items[head] = replaced(items[head], rest, new)
    return tuple(items) if type(value) is tuple else items


def _at(value: Any, path: Sequence[Any]) -> Any:
    """Return the entry at a path of :func:`places`.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    for step in path:
        flat = isinstance(step, tuple) and step and step[0] == "flat"
        value = float(value.flat[step[1]]) if flat else value[step]
    return value


def spoiled(value: Any, wrong: float) -> tuple[Any, bool]:
    """Return a result with its first number replaced, and whether that changed it.

    Dual numbers, expressions and other objects stay as they are.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    for path, kind in places(value):
        if kind == "number":
            changed = _text(_at(value, path)) != _text(wrong)
            return replaced(value, path, wrong), changed
    return value, False


def failing(
    function: Callable[..., Any], after: int, wrong: float, used: list[int]
) -> Callable[..., Any]:
    """Return a function whose results are spoiled after some calls.

    Args:
        function: The good function.
        after: Number of good calls.
        wrong: The number that is put into later results.
        used: Gets an entry for every spoiled result.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    calls = 0

    @functools.wraps(function, assigned=("__name__", "__doc__"), updated=())
    def changed(*args: Any, **options: Any) -> Any:
        """Call the function and spoil its result.

        References:
            [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

        """
        nonlocal calls
        calls += 1
        result = function(*args, **options)
        if calls <= after:
            return result
        result, done = spoiled(result, wrong)
        if done:
            used.append(calls)
        return result

    return changed


def count_wrong(value: object, wrong: float) -> int:
    """Return how often NaN, or an infinite number if that was given, is in a result.

    Attributes, items, texts and the variables of a returned function are searched. A
    recorded function holds the recorder with the arguments of all calls. These are not
    part of the result.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    text = re.compile(r"\bnan\b" if math.isnan(wrong) else r"\b(?:nan|inf)\b")
    bad = cmath.isnan if math.isnan(wrong) else _is_not_finite
    waiting: list[tuple[object, int]] = [(value, 0)]
    seen: set[int] = set()
    left, found = 30_000, 0
    while waiting and left:
        item, depth = waiting.pop()
        left -= 1
        if isinstance(item, (float, complex)):
            found += bad(item)
        elif isinstance(item, str):
            found += len(text.findall(item))
        elif item is None or isinstance(
            item, (int, bytes, type, types.ModuleType, Recorder)
        ):
            continue
        elif id(item) not in seen and depth <= 7:
            seen.add(id(item))
            for part in _parts(item):
                if isinstance(part, (float, complex)):
                    found += bad(part)  # a long list of numbers is read to its end
                else:
                    waiting.append((part, depth + 1))
    return found


def _is_not_finite(value: complex) -> bool:
    """Whether a number is infinite or NaN.

    References:
        [REF-PYTHON-MATH]. No equation is evaluated.

    """
    return not cmath.isfinite(value)


def _parts(item: object) -> list[object]:
    """Return what an object holds.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if type(item).__module__ == "numpy":
        with contextlib.suppress(Exception):
            return list(item.ravel().tolist())  # type: ignore[attr-defined]
        return []
    if isinstance(item, dict):
        return list(item.values())
    if isinstance(item, (list, tuple, set, frozenset)):
        return list(item)
    parts: list[object] = []
    if isinstance(item, (types.FunctionType, types.MethodType)):
        for cell in getattr(item, "__closure__", None) or ():
            with contextlib.suppress(ValueError):
                parts.append(cell.cell_contents)
        return parts
    parts.extend(getattr(item, "__dict__", {}).values())
    for kind in type(item).__mro__:
        for name in getattr(kind, "__slots__", ()) or ():
            if isinstance(name, str) and hasattr(item, name):
                parts.append(getattr(item, name))
    return parts


def flags(value: object, depth: int = 0) -> tuple[str, ...]:
    """Return the entries of a result that say how a calculation went.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    found: list[str] = []
    if depth > 3:
        return ()
    if isinstance(value, (list, tuple)):
        for item in value[:20]:
            found.extend(flags(item, depth + 1))
        return tuple(found)
    names = list(getattr(value, "__dict__", {}))
    for kind in type(value).__mro__:
        slots = getattr(kind, "__slots__", ()) or ()
        names.extend(name for name in slots if isinstance(name, str))
        if kind.__module__.startswith("uncertis"):
            names.extend(
                k
                for k, v in vars(kind).items()
                if isinstance(v, property) and FLAG.search(k)
            )
    for name in dict.fromkeys(names):
        try:
            item = getattr(value, name)
        except Exception:  # a property may refuse
            continue
        if FLAG.search(name) and _mark(item) is not None:
            found.append(f"{name}: {_mark(item)}")
        elif type(item).__module__.startswith("uncertis") or type(item) is tuple:
            found.extend(flags(item, depth + 1))
    return tuple(found)


def _mark(item: object) -> str | None:
    """Return an entry of a result as text without the numbers in it.

    Two messages that differ in a number say the same. A real number is no mark.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if item is None or isinstance(item, (bool, int)):
        return repr(item)
    if isinstance(item, str):
        return re.sub(r"[-+]?\d[\d.e+-]*", "#", item)[:200]
    if isinstance(item, (tuple, list)) and len(item) <= 50:
        marks = [_mark(entry) for entry in item]
        return None if None in marks else " ".join(map(str, marks))
    return None


def _text(value: object) -> str:
    """Return the text of a value without addresses.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    return re.sub(r"0x[0-9a-f]+", "", repr(value))


@dataclass(frozen=True)
class Call:
    """A call that a test made.

    Attributes:
        name: Dotted public name.
        run: Function, method or class.
        owner: The object of a method, else empty.
        args: Positional arguments.
        options: Keyword arguments.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """

    name: str
    run: Callable[..., Any]
    owner: tuple[object, ...]
    args: tuple[object, ...]
    options: dict[str, object]

    def argument(self, path: Sequence[Any]) -> str:
        """Return the name of the argument at the start of a path.

        References:
            [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

        """
        if path[0] == 1:
            return str(path[1])
        code = getattr(self.run, "__init__", None) if self._is_class else self.run
        code = getattr(functools.reduce(_unwrapped, range(9), code), "__code__", None)
        if code is None:
            return str(path[1])
        names = code.co_varnames[: code.co_argcount]
        names = names[1:] if self._is_class or self.owner else names
        return str(names[path[1]]) if path[1] < len(names) else "*args"

    def left_out(self) -> list[str]:
        """Return the options that the call does not give and that take one number.

        References:
            [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

        """
        try:
            known = list(inspect.signature(self.run).parameters.values())
        except (TypeError, ValueError):
            return []
        given = len(self.owner) + len(self.args)
        return [
            item.name
            for place, item in enumerate(known)
            if (item.kind is item.KEYWORD_ONLY or place >= given)
            and item.kind in (item.KEYWORD_ONLY, item.POSITIONAL_OR_KEYWORD)
            and item.name not in self.options
            and _takes_a_number(item)
        ]

    @property
    def _is_class(self) -> bool:
        """Whether a class was called.

        References:
            [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

        """
        return isinstance(self.run, type)


def _takes_a_number(option: inspect.Parameter) -> bool:
    """Whether the default of an option is a number, or ``None`` in place of one.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if option.default is None:
        kinds = {part.strip() for part in str(option.annotation).split("|")}
        return bool(kinds & {"int", "float"})
    number = isinstance(option.default, (int, float))
    return number and not isinstance(option.default, bool)


def _unwrapped(function: Any, _: int) -> Any:
    """Return what a decorator wraps.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    return getattr(function, "__wrapped__", function)


@dataclass
class Recorder:
    """Keeps the calls that tests make themselves to the public interface.

    Attributes:
        calls: The calls by name.
        active: Whether calls are kept.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """

    calls: dict[str, list[Call]] = field(default_factory=dict)
    active: bool = True
    _kinds: dict[str, set[object]] = field(default_factory=dict)
    _undo: list[tuple[Any, str, object]] = field(default_factory=list)

    def clear(self) -> None:
        """Forget all calls.

        References:
            [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

        """
        self.calls.clear()
        self._kinds.clear()

    def _wanted(self, name: str, args: Any, options: Any) -> object | None:
        """Return the types of a call if it is new and comes from a test.

        References:
            [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

        """
        if not self.active or len(self._kinds.get(name, ())) >= KEPT_CALLS:
            return None
        frame = sys._getframe(2)
        while frame is not None and frame.f_globals.get("__name__") in (
            "dataclasses",
            "functools",
        ):
            frame = frame.f_back  # type: ignore[assignment]
        if frame is None or frame.f_globals.get("__name__", "").startswith("uncertis"):
            return None
        kinds = (
            tuple(type(v).__name__ for v in args),
            tuple(sorted((k, type(v).__name__) for k, v in options.items())),
        )
        return None if kinds in self._kinds.get(name, ()) else kinds

    def _keep(self, call: Call, kinds: object, seconds: float) -> None:
        """Keep a call that is short and has numbers.

        References:
            [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

        """
        found = places((call.args, call.options))
        count = sum(1 for _ in itertools.islice(found, MOST_NUMBERS + 1))
        if 0 < count <= MOST_NUMBERS and seconds < SLOWEST_CALL:
            self._kinds.setdefault(call.name, set()).add(kinds)
            self.calls.setdefault(call.name, []).append(call)

    def _function(self, name: str, original: Any, bound: int) -> Any:
        """Return a function that records its calls.

        References:
            [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

        """

        @functools.wraps(original)
        def recorded(*args: Any, **options: Any) -> Any:
            """Call the function and keep the arguments.

            References:
                [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

            """
            kinds = self._wanted(name, args[bound:], options)
            if kinds is None:
                return original(*args, **options)
            before = _copied(args[bound:]), _copied(options)
            begin = _clock()
            result = original(*args, **options)
            seconds = _clock() - begin
            self._keep(Call(name, original, args[:bound], *before), kinds, seconds)
            return result

        return recorded

    def _beginning(self, name: str, cls: type, original: Any) -> Any:
        """Return an ``__init__`` that records the calls of a class.

        References:
            [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

        """

        @functools.wraps(original)
        def recorded(this: Any, *args: Any, **options: Any) -> None:
            """Build the object and keep the arguments.

            References:
                [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

            """
            kinds = None
            if type(this) is cls:
                kinds = self._wanted(name, args, options)
            before = _copied(args), _copied(options)
            begin = _clock()
            original(this, *args, **options)
            if kinds is not None:
                seconds = _clock() - begin
                self._keep(Call(name, cls, (), *before), kinds, seconds)

        return recorded

    def _set(self, owner: Any, name: str, new: object, old: object) -> None:
        """Replace an attribute until :meth:`restore`.

        References:
            [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

        """
        self._undo.append((owner, name, old))
        setattr(owner, name, new)

    def attach(self, modules: Sequence[types.ModuleType]) -> None:
        """Record the calls of everything that the modules export.

        References:
            [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

        """
        known: set[int] = set()
        for module in modules:
            for name in getattr(module, "__all__", ()):
                item = getattr(module, name)
                if id(item) in known:
                    continue
                known.add(id(item))
                label = f"{module.__name__}.{name}"
                if isinstance(item, types.FunctionType):
                    new = self._function(label, item, 0)
                    for other in list(sys.modules.values()):
                        if (
                            getattr(other, "__name__", "").startswith("uncertis")
                            and other.__dict__.get(name) is item
                        ):
                            self._set(other, name, new, item)
                elif isinstance(item, type) and _is_plain_class(item):
                    self._attach_class(label, item)

    def _attach_class(self, label: str, cls: type) -> None:
        """Record the calls of a class and of its public methods.

        References:
            [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

        """
        for name, item in list(vars(cls).items()):
            inner = getattr(item, "__func__", item)
            if not isinstance(inner, types.FunctionType):
                continue
            if name == "__init__":
                self._set(cls, name, self._beginning(label, cls, inner), item)
            elif not name.startswith("_") or name == "__call__":
                bound = 0 if isinstance(item, staticmethod) else 1
                new = self._function(f"{label}.{name}", inner, bound)
                if isinstance(item, (classmethod, staticmethod)):
                    new = type(item)(new)
                self._set(cls, name, new, item)

    def restore(self) -> None:
        """Put the original functions back.

        References:
            [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

        """
        self.active = False
        for owner, name, old in reversed(self._undo):
            setattr(owner, name, old)
        self._undo.clear()


def _is_plain_class(cls: type) -> bool:
    """Whether objects are made by calling a class: no error, enumeration, protocol.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    return (
        not issubclass(cls, (BaseException, tuple))
        and "Enum" not in type(cls).__name__
        and not getattr(cls, "_is_protocol", False)
    )


def _copied(value: Any) -> Any:
    """Return arguments whose lists and dictionaries are copies.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    try:
        if isinstance(value, dict):
            return {k: _copied_one(v) for k, v in value.items()}
        return tuple(map(_copied_one, value))
    except Exception:  # an object may refuse to be copied
        return dict(value) if isinstance(value, dict) else tuple(value)


def _copied_one(value: Any) -> Any:
    """Return a copy of a list, tuple or dictionary, else the value.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    return copy.deepcopy(value) if type(value) in (list, tuple, dict) else value


@dataclass(frozen=True)
class Answer:
    """What a call gave.

    Attributes:
        outcome: ``answer``, ``refused``, ``endless``, ``memory`` or ``error``.
        text: Text of the result or of the error.
        flags: Entries that say how the calculation went.
        wrong: How often the wrong number is in the result.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """

    outcome: str
    text: str = ""
    flags: tuple[str, ...] = ()
    wrong: int = 0


def attempt(call: Call, args: Any, options: Any, wrong: float = math.nan) -> Answer:
    """Make a call within a time limit and say what came of it.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    owner = call.owner
    with contextlib.suppress(Exception):
        owner = copy.deepcopy(owner)
    try:
        faulthandler.dump_traceback_later(HARD_LIMIT, exit=True, file=sys.__stderr__)
        signal.setitimer(signal.ITIMER_REAL, CALL_LIMIT)
        with warnings.catch_warnings(record=True) as heard:
            warnings.simplefilter("always")
            result = call.run(*owner, *args, **options)
            if isinstance(result, types.GeneratorType):
                result = list(itertools.islice(result, 50))
        said = tuple(f"{w.category.__name__}" for w in heard)
        held = (result, owner) if result is None else (result,)
        found = count_wrong(held, wrong)
        return Answer("answer", _text(result), said + flags(result), found)
    except _TooLong:
        return Answer("endless")
    except (ValueError, TypeError, ArithmeticError) as error:
        return Answer("refused", f"{type(error).__name__}: {error}")
    except MemoryError:
        return Answer("memory")
    except Exception as error:
        told = isinstance(error, LookupError) and str(error) not in PLAIN_ERRORS
        kind = "refused" if told or isinstance(error, _own_errors()) else "error"
        return Answer(kind, f"{type(error).__name__}: {error}")
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        faulthandler.cancel_dump_traceback_later()


@functools.cache
def _own_errors() -> tuple[type[BaseException], ...]:
    """Return the exceptions that the library defines.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    found: list[type[BaseException]] = []
    waiting: list[type[BaseException]] = [Exception]
    while waiting:
        for kind in waiting.pop().__subclasses__():
            waiting.append(kind)
            if kind.__module__.startswith("uncertis"):
                found.append(kind)
    return tuple(found)


def outcome_of(good: Answer, changed: Answer) -> str:
    """Compare a changed call with the good one.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if changed.outcome != "answer":
        return changed.outcome
    if changed.wrong > good.wrong:
        return "visible"
    if set(changed.flags) != set(good.flags):  # a history may be longer or shorter
        return "flagged"
    return "unread" if changed.text == good.text else "silent"


def _chosen(call: Call, draw: random.Random) -> list[tuple[Any, str]]:
    """Return the first, the last and a random number of every argument.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    groups: dict[object, list[tuple[Any, str]]] = {}
    for path, kind in places((call.args, call.options)):
        groups.setdefault((path[:2], kind), []).append((path, kind))
    chosen: list[tuple[Any, str]] = []
    for group in groups.values():
        some = [group[0], group[-1], draw.choice(group)]
        chosen.extend(dict.fromkeys(some))
    return chosen[:24]


def screen_call(
    call: Call, numbers: Sequence[float], draw: random.Random
) -> list[dict[str, Any]]:
    """Return the outcome of every changed form of a call.

    Args:
        call: The recorded call.
        numbers: What is put into its arguments: NaN, or NaN and infinity. Given
            functions are only spoiled with the first.
        draw: Chooses one place of every argument besides the first and the last.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    sink = io.StringIO()
    rows: list[dict[str, Any]] = []
    whole = (call.args, call.options)
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        good = {number: attempt(call, *_copied(whole), number) for number in numbers}
        if any(answer.outcome != "answer" for answer in good.values()):
            return []
        options = [((1, name), "option") for name in call.left_out()]
        for path, kind in (*_chosen(call, draw), *options):
            if kind == "function":
                forms = [(numbers[0], after) for after in (0, 2)]
            else:
                forms = [(number, 0) for number in numbers]
            for wrong, after in forms:
                if kind == "number" and count_wrong(_at(whole, path), wrong):
                    continue
                used: list[int] = []
                new: object = wrong
                if kind == "function":
                    new = failing(_at(whole, path), after, wrong, used)
                changed = attempt(call, *replaced(_copied(whole), path, new), wrong)
                outcome = outcome_of(good[wrong], changed)
                if kind == "function" and not used and outcome != "refused":
                    continue
                rows.append(
                    {
                        "name": call.name,
                        "argument": call.argument(path),
                        "place": f"after {after}"
                        if kind == "function"
                        else repr(path[2:]),
                        "number": repr(wrong),
                        "outcome": outcome,
                        "text": changed.text[:160],
                    }
                )
    return rows


def screen_file(
    test: str, recorder: Recorder, numbers: Sequence[float]
) -> dict[str, Any]:
    """Run one test file and repeat its calls.

    References:
        [REF-PYTHON-UNITTEST]. No equation is evaluated.

    """
    recorder.clear()
    recorder.active = True
    sink = io.StringIO()
    begin = time.time()
    failed: list[str] = []
    signal.setitimer(signal.ITIMER_REAL, 900.0)
    try:
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            suite = unittest.defaultTestLoader.loadTestsFromName(Path(test).stem)
            result = unittest.TextTestRunner(stream=sink, verbosity=0).run(suite)
        failed = [str(case) for case, _ in (*result.failures, *result.errors)]
    except _TooLong:
        failed = ["not finished"]
    except unittest.SkipTest:
        pass
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        recorder.active = False
    draw = random.Random(5)
    counts: collections.Counter[str] = collections.Counter()
    found: list[dict[str, Any]] = []
    begin_calls = time.time()
    for calls in recorder.calls.values():
        for call in calls:
            if time.time() - begin_calls > FILE_LIMIT:
                counts["not repeated"] += 1
                continue
            for row in screen_call(call, numbers, draw):
                counts[f"{row['outcome']} {row['number']}"] += 1
                if row["outcome"] in OPEN:
                    found.append(row)
    return {
        "test": test,
        "functions": sorted(recorder.calls),
        "counts": dict(counts),
        "failed": failed,
        "open": found,
        "seconds": round(time.time() - begin, 1),
    }


def _work(
    root: Path, log: Path, numbers: Sequence[float], tests: Sequence[str]
) -> None:
    """Screen test files in this process and append the results to a file.

    References:
        [REF-PYTHON-UNITTEST]. No equation is evaluated.

    """
    os.chdir(root)
    sys.path[:0] = [str(root / part) for part in ("src", "tests", "tools", "")]
    limit = 3500 * 2**20
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    signal.signal(signal.SIGALRM, _ring)
    warnings.simplefilter("ignore")
    generator = importlib.import_module("generate_api_reference")
    names = ["uncertis" + (f".{area}" if area else "") for area in generator.areas()]
    names = [n.replace("uncertis.uncertis", "uncertis") for n in names]
    recorder = Recorder()
    recorder.attach([importlib.import_module(name) for name in dict.fromkeys(names)])
    for test in tests:
        row = screen_file(test, recorder, numbers)
        with log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")


def screen_part(command: Sequence[str], log: Path, tests: Sequence[str]) -> None:
    """Screen test files in another process, which may end before its time.

    Args:
        command: The command without the test files. It appends a line to the log after
            every file.
        log: File for the results. A file in which the process ended is noted as failed,
            and the others are screened in a new process.
        tests: The test files.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    waiting = list(tests)
    while waiting:
        code = subprocess.run([*command, *waiting]).returncode
        done = set(read_log(log))
        waiting = [test for test in waiting if test not in done]
        if waiting:
            row = {
                "test": waiting.pop(0),
                "functions": [],
                "counts": {},
                "failed": [f"the process ended with status {code}, see its messages"],
                "open": [],
            }
            with log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")


def read_log(path: Path) -> dict[str, dict[str, Any]]:
    """Return the results of a log by test file; there may be no log yet.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    return {row["test"]: row for row in map(json.loads, lines)}


def read_expected(path: Path) -> set[str]:
    """Return the cases ``name argument`` of a file; ``#`` starts a comment.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    lines = path.read_text(encoding="utf-8").splitlines()
    texts = (line.split("#", 1)[0].split() for line in lines)
    return {" ".join(words) for words in texts if words}


def summary(rows: Sequence[dict[str, Any]], expected: set[str]) -> tuple[str, int]:
    """Return the report of a run and the number of cases of NaN without a reason.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    counts: collections.Counter[str] = collections.Counter()
    cases: dict[str, dict[str, dict[str, str]]] = {"nan": {}, "inf": {}}
    for row in rows:
        counts.update(row["counts"])
        for item in row["open"]:
            key = f"{item['name']} {item['argument']}"
            text = " ".join(f"{item['place']}: {item['text']}".split())
            found = cases[item["number"]].setdefault(key, {})
            found.setdefault(item["outcome"], text)
    lines = []
    new = sorted(set(cases["nan"]) - expected)
    for number, keys in (("inf", sorted(cases["inf"])), ("nan", new)):
        if keys:
            lines.append(f"open cases for {number}:")
        for key in keys:
            lines.append(key)
            some = cases[number][key].items()
            lines.extend(f"    {outcome}: {text}"[:150] for outcome, text in some)
    lines.extend(
        f"failed in {row['test']}: {case}" for row in rows for case in row["failed"]
    )
    names = {name for row in rows for name in row["functions"]}
    parts = ", ".join(f"{name} {count}" for name, count in counts.most_common())
    lines.append(f"{len(rows)} test files, {len(names)} names; changed calls: {parts}")
    lines.append(f"open cases: {len(cases['nan'])}, without a reason: {len(new)}")
    return "\n".join(lines), len(new)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the screen and print the open cases.

    Returns:
        One if ``--expect`` is given and a case is not in that file, else zero.

    References:
        [REF-PYTHON-UNITTEST]. No equation is evaluated.

    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("tests", nargs="*", help="test files; all if there is none")
    parser.add_argument("--jobs", type=int, default=1, help="number of processes")
    parser.add_argument("--log", type=Path, help="file for the results of each test")
    parser.add_argument("--expect", type=Path, help="file with the accepted cases")
    parser.add_argument("--infinite", action="store_true", help="also use infinity")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args(argv)
    numbers = (math.nan, math.inf) if options.infinite else (math.nan,)
    if options.worker:
        _work(ROOT, options.log, numbers, options.tests)
        sys.stdout.flush()
        os._exit(0)  # a test may have left a thread behind
    tests = options.tests or [
        str(path.relative_to(ROOT))
        for path in sorted((ROOT / "tests").glob("test_*.py"))
        if not any(part in path.name for part in NOT_SCREENED)
    ]
    missing = [test for test in tests if not (ROOT / test).is_file()]
    if missing:
        parser.error("no such test file: " + ", ".join(missing))
    with tempfile.TemporaryDirectory() as folder:
        log = options.log or Path(folder) / "screen.jsonl"
        done = read_log(log)
        waiting = [test for test in tests if test not in done]
        size = max(1, min(10, len(waiting) // max(1, options.jobs)))
        parts = [waiting[k::size] for k in range(size)] if waiting else []
        command = [sys.executable, __file__, "--worker", "--log", str(log)]
        command += ["--infinite"] if options.infinite else []
        with ThreadPoolExecutor(options.jobs) as pool:
            list(pool.map(lambda part: screen_part(command, log, part), parts))
        found = read_log(log)
    rows = [found[test] for test in tests]
    expected = read_expected(options.expect) if options.expect else set()
    text, new = summary(rows, expected)
    print(text)
    ended = sum(1 for row in rows if not row["counts"] and row["failed"])
    return 1 if options.expect and (new or ended) else 0


if __name__ == "__main__":
    sys.exit(main())
