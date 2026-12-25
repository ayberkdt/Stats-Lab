"""Enclosures of recorded functions as straight code for many boxes.

Searches over boxes evaluate one formula many thousand times. With
:class:`~uncertis.numerics.verified.Interval` every operation creates an object and
looks up a method, which takes longer than the arithmetic. Here the recorded operations
become one Python function that works on pairs of floats. It performs the same
operations with the same rounding, and its results are equal to those of the class.

Main entry points:
    ``compiled_enclosure``: the function for a recorded program or a formula.
    ``CompiledEnclosure``: the result; call it with a box.

Assumptions:
    The formula consists of operators and ``admath``. Functions other than the four
    operations, squares and signs run through the class.

Common pitfalls:
    - Translating a formula takes about as long as twenty evaluations. The first few
      calls therefore run through the class.

References:
    [EQ-VER-COMP-001], [EQ-VER-INT-001], [REF-MOORE-KEARFOTT-CLOUD-2009].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics import admath
from uncertis.numerics.autodiff.graph import Program, trace_program
from uncertis.numerics.verified.interval import (
    _RULES,
    Interval,
    _add_down,
    _add_up,
    _integer_power,
    _make,
    _product_bounds,
    enclose_constant,
)

__all__ = ["CompiledEnclosure", "compiled_enclosure"]

Pair = tuple[float, float]
#: Calls that run through the class before the program is translated.
_PATIENCE = 8


class CompiledEnclosure:
    """A recorded function that maps boxes to enclosures of its values.

    Attributes:
        dimension: Number of variables.
        outputs: Number of values.

    References:
        [EQ-VER-COMP-001].

    """

    __slots__ = ("_calls", "_program", "_run", "dimension", "outputs")

    @_equation("EQ-VER-COMP-001")
    def __init__(self, program: Program) -> None:
        """Keep the program; it is translated when it is used often.

        References:
            [EQ-VER-COMP-001]. No equation is evaluated.

        """
        self.dimension = program.dimension
        self.outputs = len(program.outputs)
        self._program = program
        self._calls = 0
        self._run: Callable[[Sequence[Pair]], list[Pair]] | None = None

    @_equation("EQ-VER-COMP-001")
    def __call__(self, box: Sequence[Interval]) -> tuple[Interval, ...]:
        """Return enclosures of all values on a box.

        Raises:
            ValueError: If the number of intervals is wrong, or an argument leaves the
                domain of a function.
            ZeroDivisionError: If a divisor contains zero.

        References:
            [EQ-VER-COMP-001]. The translated operations.

        """
        if len(box) != self.dimension:
            raise ValueError(f"the box needs {self.dimension} intervals")
        if self._run is None:
            self._calls += 1
            if self._calls <= _PATIENCE:
                values = self._program.evaluate(box, constant=enclose_constant)
                return tuple([enclose_constant(v) for v in values])
            self._run = _translated(self._program)
        return tuple([_make(a, b) for a, b in self._run([(v.lo, v.hi) for v in box])])

    @_equation("EQ-VER-COMP-001")
    def bounds(self, box: Sequence[Pair]) -> list[Pair]:
        """Return the bounds of all values as pairs of floats.

        The pairs of the box are taken as they are; nothing is checked.

        References:
            [EQ-VER-COMP-001]. The translated operations.

        """
        if self._run is None:
            return [(v.lo, v.hi) for v in self([_make(a, b) for a, b in box])]
        return self._run(box)


@_equation("EQ-VER-COMP-001")
@_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
def compiled_enclosure(
    function: Program | Callable[[Sequence[Any]], Any], dimension: int | None = None
) -> CompiledEnclosure:
    """Return a fast function for enclosures of a formula on boxes.

    Args:
        function: A recorded program, or a formula of a sequence of numbers.
        dimension: Number of variables of a formula.

    Raises:
        ValueError: If the number of variables of a formula is missing.

    References:
        [EQ-VER-COMP-001], [REF-MOORE-KEARFOTT-CLOUD-2009].

    """
    if isinstance(function, Program):
        return CompiledEnclosure(function)
    if dimension is None:
        raise ValueError("a formula needs the number of its variables")
    return CompiledEnclosure(trace_program(function, dimension))


_SUM = """
    s = {a} + {b}
    z = s - {a}
    e = ({a} - (s - z)) + ({b} - z)
    l{n} = s if 0.0 <= e < INF else below(s, -INF) if -INF < e else down({a}, {b})
    s = {c} + {d}
    z = s - {c}
    e = ({c} - (s - z)) + ({d} - z)
    h{n} = s if -INF < e <= 0.0 else below(s, INF) if e < INF else up({c}, {d})
"""
_PRODUCT = """
    if l{a} >= 0.0:
        if l{b} >= 0.0:
            p, q = l{a} * l{b}, h{a} * h{b}
        elif h{b} <= 0.0:
            p, q = h{a} * l{b}, l{a} * h{b}
        else:
            p, q = h{a} * l{b}, h{a} * h{b}
    elif h{a} <= 0.0:
        if l{b} >= 0.0:
            p, q = l{a} * h{b}, h{a} * l{b}
        elif h{b} <= 0.0:
            p, q = h{a} * h{b}, l{a} * l{b}
        else:
            p, q = l{a} * h{b}, l{a} * l{b}
    elif l{b} >= 0.0:
        p, q = l{a} * h{b}, h{a} * h{b}
    elif h{b} <= 0.0:
        p, q = h{a} * l{b}, l{a} * l{b}
    else:
        p, z = l{a} * h{b}, h{a} * l{b}
        p = z if z < p else p
        q, z = l{a} * l{b}, h{a} * h{b}
        q = z if z > q else q
"""
_CHECKED = """
    if p == 0.0 or q == 0.0 or p != p or q != q:
        l{n}, h{n} = products(l{a}, h{a}, l{b}, h{b})
    else:
        l{n}, h{n} = below(p, -INF), below(q, INF)
"""
_SQUARE = """
    if l{a} > 0.0:
        p, q = l{a}, h{a}
    elif h{a} < 0.0:
        p, q = -h{a}, -l{a}
    else:
        p, q = 0.0, -l{a} if -l{a} > h{a} else h{a}
    l{n} = below(p * p, 0.0) if p else 0.0
    h{n} = below(q * q, INF) if q else 0.0
"""
_GENERAL = """
    p = {call}
    l{n}, h{n} = p.lo, p.hi
"""


@_equation("EQ-VER-COMP-001")
def _translated(program: Program) -> Callable[[Sequence[Pair]], list[Pair]]:
    """Return a function of pairs that performs the operations of a program.

    The text consists of the numbers and the names of operations only. Constants,
    exponents and functions are passed as objects.

    References:
        [EQ-VER-COMP-001]. One block for every operation.

    """
    tape, places = program._compiled()
    known: dict[str, Any] = {
        "INF": math.inf,
        "below": math.nextafter,
        "down": _add_down,
        "up": _add_up,
        "products": _product_bounds,
        "make": _make,
        "power": _integer_power,
    }
    lines = ["def run(box):"]
    signs: dict[int, float] = {}
    for n, (name, a, b) in enumerate(tape):
        block: str
        if name == "input":
            block = f"    l{n}, h{n} = box[{a}]"
        elif name == "constant":
            value = enclose_constant(b)
            known[f"l{n}"], known[f"h{n}"] = value.lo, value.hi
            if value.lo == value.hi and value.lo != 0.0:
                signs[n] = value.lo
            continue
        elif name == "add":
            block = _SUM.format(n=n, a=f"l{a}", b=f"l{b}", c=f"h{a}", d=f"h{b}")
        elif name == "sub":
            block = _SUM.format(n=n, a=f"l{a}", b=f"(-h{b})", c=f"h{a}", d=f"(-l{b})")
        elif name == "neg":
            block = f"    l{n}, h{n} = -h{a}, -l{a}"
        elif name == "mul":
            first, second = (b, a) if a in signs else (a, b)
            if second in signs:
                ends = ("l", "h") if signs[second] > 0.0 else ("h", "l")
                start = (
                    f"    p, q = {ends[0]}{first} * l{second}, "
                    f"{ends[1]}{first} * l{second}"
                )
            else:
                start = _PRODUCT.format(a=a, b=b)
            block = start + _CHECKED.format(n=n, a=a, b=b)
        elif name == "sqr":
            block = _SQUARE.format(n=n, a=a)
        else:
            if name == "pow" and isinstance(b, int):
                call = f"power(make(l{a}, h{a}), r{n})"
                known[f"r{n}"] = b
            elif name in ("pow", "div", "abs", "sign", "atan2"):
                call = f"f{n}(make(l{a}, h{a}), " + (
                    f"make(l{b}, h{b}))" if name in ("div", "atan2") else f"r{n})"
                )
                known[f"r{n}"] = b
                known[f"f{n}"] = _OTHERS[name]
            else:
                call = f"f{n}(make(l{a}, h{a}))"
                known[f"f{n}"] = _RULES.get(name) or getattr(admath, name)
            block = _GENERAL.format(call=call, n=n)
        lines.append(block.strip("\n"))
    lines.append("    return [" + ", ".join(f"(l{k}, h{k})" for k in places) + "]\n")
    exec("\n".join(lines), known)  # noqa: S102 - names and numbers; see the docstring
    run: Callable[[Sequence[Pair]], list[Pair]] = known["run"]
    return run


_OTHERS: dict[str, Callable[[Any, Any], Any]] = {
    "pow": lambda x, r: x**r,
    "div": lambda x, y: x / y,
    "abs": lambda x, _: abs(x),
    "sign": lambda x, _: x.sign(),
    "atan2": admath.atan2,
}
