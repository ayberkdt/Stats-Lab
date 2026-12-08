"""Screen functions of samples for results that depend on the unit or the origin.

A statistic of a sample has a definite behaviour when the unit of the data
changes: a mean scales with the unit, a variance with its square, a
correlation or a skewness not at all. It has a definite behaviour under a
common offset as well: a mean moves with the offset, a variance does not. A
routine that squares the data before it centres or scales them keeps these
relations at ordinary magnitudes and loses them far from one or far from
zero: the result overflows, underflows to zero, or cancels.

The screen does not know what a function computes. It calls every public
function whose required parameters are samples (or are dimensionless
parameters it can supply by name) and learns the behaviour of each number
in the result from a mild change of the data:

* unit screen: the data are multiplied by ``2**66`` and by ``2**-66``. A
  number of the result that changes by ``2**(66 d)`` and ``2**(-66 d)`` for
  one of the degrees ``d`` in ``DEGREES`` is taken to be homogeneous of that
  degree. The call is repeated at ``2**k`` for the exponents in
  ``UNIT_EXPONENTS`` and their negatives, and the number must equal its
  value at scale one times ``2**(k d)`` wherever that product is a normal
  double.
* offset screen: the data are shifted by ``+8`` and ``-8``. A number that
  does not move is invariant, one that moves by the offset is equivariant.
  The call is repeated at the offsets in ``OFFSETS``.

The scales are powers of two and the samples are multiples of ``1/1024``,
so the changed data are exact and the exact result obeys the relation
exactly: a deviation is the routine's own.

What a report means. A deviation is a lead, not a verdict: it says that the
result at an extreme scale is not the result at scale one carried over. A
refusal with a named reason can be the documented behaviour (a variance
beyond the largest double cannot be returned), and a field that counts
iterations is expected to change. Functions whose required parameters the
screen cannot supply are not screened and are counted as such; a function
that passes was screened on one sample of twelve values, not proved.

Usage::

    python tools/metamorphic_screen.py uncertis.stats.descriptive
    python tools/metamorphic_screen.py --kind offset --json out.json uncertis.stats

The exit status is 0 when the screen ran, whatever it found; with
``--expect FILE`` it is 1 when the set of flagged functions differs from the
names listed in ``FILE`` (one qualified name per line, ``#`` comments), or
when a call did not return within the limit. A name written after ``?`` is
not called and not compared. This is for a fit whose duration is near the
limit, so that the verdict would depend on the machine: a call that is
abandoned keeps computing beside the calls that follow.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import inspect
import json
import math
import os
import pkgutil
import random
import sys
import threading
import warnings
from collections.abc import Callable, Collection, Sequence
from typing import Any

SAMPLE_NAMES = frozenset(
    {
        "values", "sample", "data", "x", "y", "xs", "ys", "observations", "samples",
        "first", "second", "a", "b", "series", "sample_a", "sample_b", "left", "right",
        "x_values", "y_values", "residuals", "errors", "readings", "measurements",
    }
)  # fmt: skip
POINT_NAMES = frozenset({"points", "inputs", "design", "rows", "features", "nodes"})
DIMENSIONLESS: dict[str, Any] = {
    "probability": 0.3, "p": 0.3, "q": 0.3, "alpha": 0.05, "level": 0.95,
    "confidence": 0.95, "confidence_level": 0.95, "coverage": 0.95,
    "proportion": 0.1, "fraction": 0.25, "trim": 0.1, "k": 2, "n": 3, "order": 2,
    "degree": 2, "lag": 1, "max_lag": 3, "lags": 3, "bins": 4, "groups": 3,
    "block_size": 3, "window": 4, "size": 4, "n_bins": 4, "n_groups": 3,
    "probabilities": (0.1, 0.5, 0.9), "quantile": 0.3, "tau": 0.3, "df": 5.0,
    "nu": 5.0, "seed": 5, "draws": 50, "n_bootstrap": 40, "resamples": 40,
    "replicates": 40, "n_resamples": 40, "n_permutations": 40, "permutations": 40,
}  # fmt: skip
DEGREES = (0, 1, 2, -1, -2, 3, 4, 0.5, -0.5)
PROBE_EXPONENT = 66
UNIT_EXPONENTS = (332, 500, 531, 664, 830, 997)
PROBE_OFFSET = 8.0
OFFSETS = (2.0**20, 2.0**30, 2.0**40, -(2.0**40))
SAMPLE_SIZE = 12
MATCH = 1e-7
OFFSET_MATCH = 1e-6
MAX_LEAVES = 60
MAX_DEPTH = 4
CALL_LIMIT_SECONDS = 25.0
MAX_ABANDONED = 6


@dataclasses.dataclass(frozen=True)
class Deviation:
    """One number of a result, or one call, that broke the relation it had shown.

    Attributes:
        function: Qualified name of the screened function.
        kind: ``"unit"`` or ``"offset"``.
        change: The scale as ``"2^k"`` or the offset as a number.
        leaf: Path of the number inside the result, or ``""`` for a call
            that raised.
        got: What the call returned or raised.
        want: What the relation gives, or ``""`` for a call that raised.

    """

    function: str
    kind: str
    change: str
    leaf: str
    got: str
    want: str


class _Samples:
    """Fixed samples by parameter name: multiples of 1/1024 in ``[-4, 4]``.

    The sample of a parameter is drawn from a generator seeded with the name
    of the parameter, so it is the same whichever functions were screened
    before and whichever packages a run covers.
    """

    def __init__(self, seed: int = 11) -> None:
        self._seed = seed
        self._signed: dict[str, list[float]] = {}
        self._positive: dict[str, list[float]] = {}

    def signed(self, name: str, size: int = SAMPLE_SIZE) -> list[float]:
        """Return the signed sample of a parameter, creating it on first use."""
        if name not in self._signed:
            source = random.Random(f"{self._seed}/signed/{name}")
            self._signed[name] = [
                source.randrange(-4096, 4097) / 1024.0 for _ in range(size)
            ]
        return self._signed[name]

    def positive(self, name: str, size: int = SAMPLE_SIZE) -> list[float]:
        """Return the positive sample of a parameter, creating it on first use."""
        if name not in self._positive:
            source = random.Random(f"{self._seed}/positive/{name}")
            self._positive[name] = [
                source.randrange(512, 4097) / 1024.0 for _ in range(size)
            ]
        return self._positive[name]


def leaves(result: object) -> dict[str, float]:
    """Return the numbers of a result by their path inside it.

    Dataclass fields, tuple and list items (the first eight) and dictionary
    values are followed to a depth of four; booleans, strings and ``None``
    are skipped. At most sixty numbers are collected.
    """
    found: dict[str, float] = {}
    _collect(result, "", 0, found)
    return found


def _collect(item: object, path: str, depth: int, found: dict[str, float]) -> None:
    if depth > MAX_DEPTH or len(found) >= MAX_LEAVES:
        return
    if item is None or isinstance(item, (bool, str, bytes)):
        return
    if isinstance(item, (int, float)):
        found[path or "value"] = float(item)
    elif isinstance(item, complex):
        found[f"{path}.real"] = item.real
        found[f"{path}.imag"] = item.imag
    elif dataclasses.is_dataclass(item) and not isinstance(item, type):
        for field in dataclasses.fields(item):
            _collect(
                getattr(item, field.name, None),
                f"{path}.{field.name}",
                depth + 1,
                found,
            )
    elif isinstance(item, (tuple, list)):
        for index, entry in enumerate(item[:8]):
            _collect(entry, f"{path}[{index}]", depth + 1, found)
    elif isinstance(item, dict):
        for key, entry in list(item.items())[:8]:
            _collect(entry, f"{path}[{key!r}]", depth + 1, found)


def _close(a: float, b: float, relative: float = MATCH) -> bool:
    if a == b:
        return True
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(a - b) <= relative * max(abs(a), abs(b))


def screenable(function: Callable[..., object]) -> tuple[str, ...] | None:
    """Return the required parameters when the screen can supply them all.

    At least one of them must be a sample or a point cloud, at most three
    may be, and every other one must be a dimensionless parameter known by
    name. ``None`` means the function is not screened. A parameter named
    ``seed`` is supplied even when it has a default: a default that draws
    from the operating system makes two calls on the same data differ, and
    the verdict would then change from one run to the next.
    """
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return None
    required = tuple(
        parameter.name
        for parameter in signature.parameters.values()
        if parameter.default is inspect.Parameter.empty
        and parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
    )
    data = [name for name in required if name in SAMPLE_NAMES or name in POINT_NAMES]
    if not data or len(data) > 3:
        return None
    if any(
        name not in SAMPLE_NAMES
        and name not in POINT_NAMES
        and name not in DIMENSIONLESS
        for name in required
    ):
        return None
    if "seed" in signature.parameters and "seed" not in required:
        return (*required, "seed")
    return required


def _arguments(
    parameters: Sequence[str],
    samples: _Samples,
    change: Callable[[float], float],
    *,
    positive: bool,
) -> dict[str, object]:
    arguments: dict[str, object] = {}
    for name in parameters:
        if name in DIMENSIONLESS:
            arguments[name] = DIMENSIONLESS[name]
        elif name in POINT_NAMES:
            base = (
                samples.positive(name, 2 * SAMPLE_SIZE)
                if positive
                else samples.signed(name, 2 * SAMPLE_SIZE)
            )
            arguments[name] = [
                [change(base[2 * i]), change(base[2 * i + 1])]
                for i in range(SAMPLE_SIZE)
            ]
        else:
            base = samples.positive(name) if positive else samples.signed(name)
            arguments[name] = [change(value) for value in base]
    return arguments


def _degree(base: float, up: float, down: float) -> float | None:
    for degree in DEGREES:
        if _close(up, base * 2.0 ** (PROBE_EXPONENT * degree)) and _close(
            down, base * 2.0 ** (-PROBE_EXPONENT * degree)
        ):
            return degree
    return None


def unit_screen(
    function: Callable[..., object],
    name: str,
    parameters: Sequence[str],
    samples: _Samples,
) -> list[Deviation]:
    """Screen one function under a change of the unit of its samples.

    Signed samples are tried first and positive ones when the function
    refuses them. A function that cannot be called at scale one, or none of
    whose numbers is homogeneous, yields no deviation.
    """
    for positive in (False, True):

        def call(scale: float, positive: bool = positive) -> dict[str, float]:
            arguments = _arguments(
                parameters, samples, lambda v: scale * v, positive=positive
            )
            return leaves(function(**arguments))

        try:
            base = call(1.0)
            up = call(2.0**PROBE_EXPONENT)
            down = call(2.0**-PROBE_EXPONENT)
        except Exception:  # noqa: BLE001 - any refusal means "not screenable with this sample"
            continue
        degrees = {
            leaf: _degree(value, up.get(leaf, math.nan), down.get(leaf, math.nan))
            for leaf, value in base.items()
            if value != 0.0 and math.isfinite(value)
        }
        usable = {
            leaf: degree for leaf, degree in degrees.items() if degree is not None
        }
        if not usable:
            continue
        found: list[Deviation] = []
        for exponent in UNIT_EXPONENTS:
            for signed_exponent in (exponent, -exponent):
                change = f"2^{signed_exponent}"
                try:
                    got = call(2.0**signed_exponent)
                except Exception as error:  # noqa: BLE001 - reported, not judged
                    found.append(
                        Deviation(
                            name,
                            "unit",
                            change,
                            "",
                            f"{type(error).__name__}: {error}"[:160],
                            "",
                        )
                    )
                    continue
                for leaf, degree in usable.items():
                    wanted_exponent = (
                        math.log2(abs(base[leaf])) + signed_exponent * degree
                    )
                    if not -1000.0 < wanted_exponent < 1000.0:
                        continue
                    want = base[leaf] * 2.0 ** (signed_exponent * degree)
                    value = got.get(leaf, math.nan)
                    if not _close(value, want):
                        found.append(
                            Deviation(
                                name, "unit", change, leaf, repr(value), repr(want)
                            )
                        )
        return found
    return []


def _offset_kind(base: float, up: float, down: float) -> str | None:
    slack = 1e-9 * max(1.0, abs(base))
    if abs(up - base) <= slack and abs(down - base) <= slack:
        return "invariant"
    slack = 1e-9 * max(PROBE_OFFSET, abs(base))
    if (
        abs(up - base - PROBE_OFFSET) <= slack
        and abs(down - base + PROBE_OFFSET) <= slack
    ):
        return "equivariant"
    return None


def offset_screen(
    function: Callable[..., object],
    name: str,
    parameters: Sequence[str],
    samples: _Samples,
) -> list[Deviation]:
    """Screen one function under a common offset of its samples.

    An invariant number may differ from its value without the offset by
    ``1e-6`` of its magnitude; an equivariant one by that plus four units in
    the last place of the shifted value, which is the rounding of the result
    itself.
    """

    def call(offset: float) -> dict[str, float]:
        arguments = _arguments(
            parameters, samples, lambda v: offset + v, positive=False
        )
        return leaves(function(**arguments))

    try:
        base = call(0.0)
        up = call(PROBE_OFFSET)
        down = call(-PROBE_OFFSET)
    except Exception:  # noqa: BLE001 - any refusal means "not screenable with this sample"
        return []
    kinds = {
        leaf: _offset_kind(value, up.get(leaf, math.nan), down.get(leaf, math.nan))
        for leaf, value in base.items()
        if math.isfinite(value)
    }
    usable = {leaf: kind for leaf, kind in kinds.items() if kind is not None}
    found: list[Deviation] = []
    for offset in OFFSETS:
        change = f"{offset:g}"
        try:
            got = call(offset)
        except Exception as error:  # noqa: BLE001 - reported, not judged
            found.append(
                Deviation(
                    name,
                    "offset",
                    change,
                    "",
                    f"{type(error).__name__}: {error}"[:160],
                    "",
                )
            )
            continue
        for leaf, kind in usable.items():
            want = base[leaf] + (offset if kind == "equivariant" else 0.0)
            value = got.get(leaf, math.nan)
            slack = OFFSET_MATCH * max(abs(base[leaf]), 1e-3)
            if kind == "equivariant":
                slack += 4.0 * math.ulp(abs(want))
            if not abs(value - want) <= slack:
                found.append(
                    Deviation(name, "offset", change, leaf, repr(value), repr(want))
                )
    return found


@dataclasses.dataclass
class ScreenReport:
    """What a run of the screen did.

    Attributes:
        candidates: Public functions found in the modules.
        screened: Functions whose required parameters the screen supplied.
        abandoned: Functions whose calls did not return within the limit.
        skipped: Functions that the caller asked not to call.
        deviations: Every deviation, in the order found.

    """

    candidates: int = 0
    screened: int = 0
    abandoned: list[str] = dataclasses.field(default_factory=list)
    skipped: list[str] = dataclasses.field(default_factory=list)
    deviations: list[Deviation] = dataclasses.field(default_factory=list)

    def flagged(self) -> list[str]:
        """Return the names of the functions with a deviation, sorted."""
        return sorted({deviation.function for deviation in self.deviations})


def _modules(package: str) -> list[Any]:
    root = importlib.import_module(package)
    modules = [root]
    if hasattr(root, "__path__"):
        for info in pkgutil.walk_packages(root.__path__, package + "."):
            try:
                modules.append(importlib.import_module(info.name))
            except Exception:  # noqa: BLE001 - an optional dependency may be missing
                continue
    return modules


def run(
    packages: Sequence[str],
    *,
    kinds: Sequence[str] = ("unit", "offset"),
    call_limit: float = CALL_LIMIT_SECONDS,
    skip: Collection[str] = (),
) -> ScreenReport:
    """Screen every public function defined in the modules of ``packages``.

    Each function is screened in a thread that is abandoned after
    ``call_limit`` seconds; the run stops after ``MAX_ABANDONED`` of them,
    because an abandoned thread keeps computing, takes time from the calls
    that follow and can change state that they share. A function whose
    qualified name is in ``skip`` is not called.
    """
    report = ScreenReport()
    samples = _Samples()
    seen: set[int] = set()
    for package in packages:
        for module in _modules(package):
            for attribute, function in vars(module).items():
                if (
                    attribute.startswith("_")
                    or not inspect.isfunction(function)
                    or function.__module__ != module.__name__
                    or id(function) in seen
                ):
                    continue
                seen.add(id(function))
                report.candidates += 1
                parameters = screenable(function)
                if parameters is None:
                    continue
                name = f"{module.__name__}.{attribute}"
                if name in skip:
                    report.skipped.append(name)
                    continue
                box: list[Deviation] = []

                def work(
                    function: Callable[..., object] = function,
                    name: str = name,
                    parameters: Sequence[str] = parameters,
                    box: list[Deviation] = box,
                ) -> None:
                    if "unit" in kinds:
                        box.extend(unit_screen(function, name, parameters, samples))
                    if "offset" in kinds:
                        box.extend(offset_screen(function, name, parameters, samples))

                thread = threading.Thread(target=work, daemon=True)
                thread.start()
                thread.join(call_limit)
                if thread.is_alive():
                    report.abandoned.append(name)
                    if len(report.abandoned) >= MAX_ABANDONED:
                        return report
                    continue
                report.screened += 1
                report.deviations.extend(box)
    return report


def _expected(path: str) -> tuple[set[str], set[str]]:
    """Return the names expected to be flagged and the names not compared."""
    names = set()
    uncompared = set()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            text = line.split("#", 1)[0].strip()
            if text.startswith("?"):
                uncompared.add(text[1:].strip())
            elif text:
                names.add(text)
    return names, uncompared


def compare_with_expected(
    flagged: set[str],
    abandoned: Sequence[str],
    expected: set[str],
    uncompared: set[str],
) -> list[str]:
    """Return the differences between a run and the expected names.

    Args:
        flagged: Functions with a deviation.
        abandoned: Functions whose call did not return within the limit.
        expected: Names that are expected to be flagged.
        uncompared: Names whose verdict is not compared.

    Returns:
        One line per difference; empty when the run is the expected one.

    """
    lines = [
        f"not expected: {name}" for name in sorted(flagged - expected - uncompared)
    ]
    lines.extend(
        f"expected, not flagged: {name}" for name in sorted(expected - flagged)
    )
    lines.extend(
        f"no result, not listed with '?': {name}"
        for name in sorted(set(abandoned) - uncompared)
    )
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    """Run the screen from the command line and print its report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("packages", nargs="+", help="packages or modules to screen")
    parser.add_argument("--kind", choices=("unit", "offset", "both"), default="both")
    parser.add_argument(
        "--json", dest="json_path", help="write the deviations to this file"
    )
    parser.add_argument(
        "--expect", help="file of function names that are expected to be flagged"
    )
    parser.add_argument("--limit", type=float, default=CALL_LIMIT_SECONDS)
    options = parser.parse_args(argv)
    kinds = ("unit", "offset") if options.kind == "both" else (options.kind,)
    warnings.simplefilter("ignore")
    expected: set[str] = set()
    uncompared: set[str] = set()
    if options.expect:
        expected, uncompared = _expected(options.expect)
    report = run(
        options.packages, kinds=kinds, call_limit=options.limit, skip=uncompared
    )
    by_function: dict[str, list[Deviation]] = {}
    for deviation in report.deviations:
        by_function.setdefault(deviation.function, []).append(deviation)
    for name in sorted(by_function):
        rows = by_function[name]
        print(f"{name}: {len(rows)} deviation(s)")
        for row in rows[:8]:
            where = (
                f"{row.leaf} = {row.got}, relation gives {row.want}"
                if row.leaf
                else row.got
            )
            print(f"    {row.kind} {row.change}: {where}")
    for name in report.abandoned:
        print(f"{name}: no result within {options.limit:g} s")
    print(
        f"functions {report.candidates}, screened {report.screened}, "
        f"flagged {len(by_function)}, abandoned {len(report.abandoned)}, "
        f"not called {len(report.skipped)}"
    )
    if options.json_path:
        with open(options.json_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "candidates": report.candidates,
                    "screened": report.screened,
                    "abandoned": report.abandoned,
                    "skipped": report.skipped,
                    "deviations": [dataclasses.asdict(d) for d in report.deviations],
                },
                handle,
                indent=1,
            )
    status = 0
    if options.expect:
        differences = compare_with_expected(
            set(by_function), report.abandoned, expected, uncompared
        )
        for line in differences:
            print(line)
        status = 1 if differences else 0
    sys.stdout.flush()
    return status


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    # Abandoned threads may still compute; do not wait for them.
    os._exit(code)
