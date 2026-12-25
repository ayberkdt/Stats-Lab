"""Record a program once and run it in any arithmetic.

:func:`trace_program` calls a function on symbolic operands and keeps the
sequence of its operations as an :class:`ExpressionGraph`. The resulting
:class:`Program` can then be evaluated on every operand type that provides the
arithmetic operators and :class:`~uncertis.numerics.admath`: floats, dual
numbers, truncated series, intervals, affine forms and Taylor models. A graph
can also be *transformed*, which a running program cannot: the derivatives of
a program are again programs ([EQ-AD-GRAPH-001]), and the Taylor coefficients
of the solution of ``y' = f(t, y)`` follow from the graph of ``f`` by one
recurrence per operation (:mod:`uncertis.numerics.ode.taylor_series`).

The graph stores each distinct operation once (common subexpressions are
shared) and simplifies only by identities that hold exactly in the real
numbers and in every arithmetic: adding zero, multiplying by zero or one, a
product of a node with itself becomes a square. Constants are never rounded:
``2 * 3`` is folded because the result is exact, ``0.1 * 0.2`` is not.

Main entry points:
    ``trace_program``: record a function of ``n`` variables.
    ``Program``: ``evaluate``, ``jacobian``, ``gradient``, ``hessian``,
        ``operation_count``.

Assumptions:
    The recorded function performs the same operations at every point. A
    comparison of a recorded variable therefore raises: the recording could
    follow one branch only. ``abs`` is recorded as an operation.

Common pitfalls:
    - A number written in the program is the binary double that Python reads:
      ``0.1`` stands for the double nearest to one tenth, also in interval
      arithmetic. Use :meth:`uncertis.numerics.verified.Interval.parse` for
      the decimal number.
    - ``math.sin`` of a recorded variable raises, because it would call
      ``float``. Use :class:`~uncertis.numerics.admath`.
    - A value computed from constants alone before the recording starts, such
      as ``math.log(2)``, is a rounded double and enters as such.

References:
    [EQ-AD-GRAPH-001], [REF-GRIEWANK-WALTHER-2008].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Final, cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.numerics.autodiff.forward import (
    AutodiffUnsupportedError,
    Dual,
    _TapeOperand,
    admath,
)

__all__ = ["Expression", "ExpressionGraph", "Program", "trace_program"]

#: Functions of one argument that are recorded under their ``admath`` name.
UNARY_FUNCTIONS: Final = (
    "sqrt",
    "exp",
    "expm1",
    "log",
    "log1p",
    "log2",
    "log10",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "sinh",
    "cosh",
    "tanh",
    "erf",
    "erfc",
)


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def _exact(value: object) -> Fraction | None:
    """Return a constant as a fraction, or ``None`` when it is not rational.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

    """
    if isinstance(value, int | Fraction):
        return Fraction(value)
    if isinstance(value, float) and math.isfinite(value):
        return Fraction(value)
    return None


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def _as_number(value: Fraction) -> float | int | Fraction:
    """Return a fraction as an int or float when that is exact.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

    """
    if value.denominator == 1:
        return int(value)
    try:
        rounded = float(value)
    except OverflowError:
        return value
    return rounded if Fraction(rounded) == value else value


class ExpressionGraph:
    """The operations of a program, each stored once.

    A node is an index into three parallel lists: the name of the operation,
    the indices of its arguments (always smaller, so the order of the indices
    is an order of evaluation) and the data of a leaf (the value of a
    constant, the position of an input, the exponent of a power).

    References:
        [EQ-AD-GRAPH-001], [REF-GRIEWANK-WALTHER-2008].

    """

    __slots__ = ("_table", "arguments", "data", "names")

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __init__(self) -> None:
        """Create an empty graph.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        self.names: list[str] = []
        self.arguments: list[tuple[int, ...]] = []
        self.data: list[Any] = []
        self._table: dict[tuple[object, ...], int] = {}

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def _node(self, name: str, arguments: tuple[int, ...], data: Any = None) -> int:
        """Return the index of an operation, adding it when it is new.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        key = (name, arguments, type(data).__name__, data)
        found = self._table.get(key)
        if found is None:
            found = len(self.names)
            self._table[key] = found
            self.names.append(name)
            self.arguments.append(arguments)
            self.data.append(data)
        return found

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def constant(self, value: Any) -> int:
        """Return the node of a constant; equal rational values share one.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        exact = _exact(value)
        return self._node("constant", (), value if exact is None else _as_number(exact))

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def variable(self, position: int) -> int:
        """Return the node of the input at ``position``.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        return self._node("input", (), position)

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def _rational(self, node: int) -> Fraction | None:
        """Return the value of a rational constant node, otherwise ``None``.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        return _exact(self.data[node]) if self.names[node] == "constant" else None

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def _fold(self, value: Fraction) -> int | None:
        """Return the node of an exact result when an int or float holds it.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        number = _as_number(value)
        return None if isinstance(number, Fraction) else self.constant(number)

    @_equation("EQ-AD-GRAPH-001")
    def add(self, a: int, b: int) -> int:
        """Return the node of ``a + b``.

        References:
            [EQ-AD-GRAPH-001]. The sum is recorded.

        """
        x, y = self._rational(a), self._rational(b)
        if x == 0:
            return b
        if y == 0:
            return a
        if x is not None and y is not None:
            folded = self._fold(x + y)
            if folded is not None:
                return folded
        if self.names[b] == "neg":
            return self.sub(a, self.arguments[b][0])
        if self.names[a] == "neg":
            return self.sub(b, self.arguments[a][0])
        return self._node("add", (a, b) if a <= b else (b, a))

    @_equation("EQ-AD-GRAPH-001")
    def sub(self, a: int, b: int) -> int:
        """Return the node of ``a - b``.

        References:
            [EQ-AD-GRAPH-001]. The difference is recorded.

        """
        x, y = self._rational(a), self._rational(b)
        if y == 0:
            return a
        if a == b:
            return self.constant(0)
        if x == 0:
            return self.neg(b)
        if x is not None and y is not None:
            folded = self._fold(x - y)
            if folded is not None:
                return folded
        if self.names[b] == "neg":
            return self.add(a, self.arguments[b][0])
        return self._node("sub", (a, b))

    @_equation("EQ-AD-GRAPH-001")
    def neg(self, a: int) -> int:
        """Return the node of ``-a``.

        References:
            [EQ-AD-GRAPH-001]. The negative is recorded.

        """
        x = self._rational(a)
        if x is not None:
            return self.constant(_as_number(-x))
        if self.names[a] == "neg":
            return self.arguments[a][0]
        if self.names[a] == "sub":
            left, right = self.arguments[a]
            return self.sub(right, left)
        return self._node("neg", (a,))

    @_equation("EQ-AD-GRAPH-001")
    def mul(self, a: int, b: int) -> int:
        """Return the node of ``a b``; ``a a`` is recorded as a square.

        References:
            [EQ-AD-GRAPH-001]. The product is recorded.

        """
        x, y = self._rational(a), self._rational(b)
        if x is not None and y is not None:
            folded = self._fold(x * y)
            if folded is not None:
                return folded
        for value, other in ((x, b), (y, a)):
            if value == 0:
                return self.constant(0)
            if value == 1:
                return other
            if value == -1:
                return self.neg(other)
        if a == b:
            return self._node("sqr", (a,))
        if self.names[a] == "neg" and self.names[b] == "neg":
            return self.mul(self.arguments[a][0], self.arguments[b][0])
        if self.names[a] == "neg":
            return self.neg(self.mul(self.arguments[a][0], b))
        if self.names[b] == "neg":
            return self.neg(self.mul(a, self.arguments[b][0]))
        return self._node("mul", (a, b) if a <= b else (b, a))

    @_equation("EQ-AD-GRAPH-001")
    def div(self, a: int, b: int) -> int:
        """Return the node of ``a / b``.

        Raises:
            ZeroDivisionError: If ``b`` is the constant zero.

        References:
            [EQ-AD-GRAPH-001]. The quotient is recorded.

        """
        x, y = self._rational(a), self._rational(b)
        if y == 0:
            raise ZeroDivisionError("division by the constant zero")
        if x == 0:
            return self.constant(0)
        if y == 1:
            return a
        if y == -1:
            return self.neg(a)
        if x is not None and y is not None:
            folded = self._fold(x / y)
            if folded is not None:
                return folded
        if self.names[a] == "neg":
            return self.neg(self.div(self.arguments[a][0], b))
        return self._node("div", (a, b))

    @_equation("EQ-AD-GRAPH-001")
    def power(self, a: int, exponent: int | float) -> int:
        """Return the node of ``a**exponent`` for a constant real exponent.

        References:
            [EQ-AD-GRAPH-001]. The power is recorded.

        """
        if isinstance(exponent, float) and exponent.is_integer():
            exponent = int(exponent)
        if exponent == 0:
            return self.constant(1)
        if exponent == 1:
            return a
        if exponent == 2:
            return self.mul(a, a)
        if exponent == -1:
            return self.div(self.constant(1), a)
        if exponent == 0.5:
            return self.unary("sqrt", a)
        x = self._rational(a)
        if x is not None and isinstance(exponent, int) and 0 < exponent <= 64:
            folded = self._fold(x**exponent)
            if folded is not None:
                return folded
        return self._node("pow", (a,), exponent)

    @_equation("EQ-AD-GRAPH-001")
    def unary(self, name: str, a: int) -> int:
        """Return the node of an elementary function, ``abs`` or ``sign``.

        References:
            [EQ-AD-GRAPH-001]. The function value is recorded.

        """
        x = self._rational(a)
        if x is not None:
            if name in ("sin", "tan", "asin", "atan", "sinh", "tanh", "erf", "expm1"):
                if x == 0:
                    return self.constant(0)
            elif name in ("exp", "cos", "cosh", "erfc") and x == 0:
                return self.constant(1)
            elif name in ("log", "log2", "log10") and x == 1:
                return self.constant(0)
            elif name == "log1p" and x == 0:
                return self.constant(0)
            elif name == "sqrt" and x >= 0:
                roots = math.isqrt(x.numerator), math.isqrt(x.denominator)
                if Fraction(*roots) ** 2 == x:
                    return self.constant(_as_number(Fraction(*roots)))
            elif name == "abs":
                return self.constant(_as_number(abs(x)))
            elif name == "sign":
                return self.constant((x > 0) - (x < 0))
        return self._node(name, (a,))

    @_equation("EQ-AD-GRAPH-001")
    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def _partials(self, node: int) -> tuple[int, ...]:
        """Return the nodes of the partial derivatives of one operation.

        Equation:
            [EQ-AD-GRAPH-001].

        References:
            [EQ-AD-GRAPH-001], [REF-GRIEWANK-WALTHER-2008].

        """
        name, arguments = self.names[node], self.arguments[node]
        one = self.constant(1)
        if name == "add":
            return one, one
        if name == "sub":
            return one, self.constant(-1)
        if name == "neg":
            return (self.constant(-1),)
        a = arguments[0]
        if name == "mul":
            return arguments[1], a
        if name == "sqr":
            return (self.mul(self.constant(2), a),)
        if name == "div":
            inverse = self.div(one, arguments[1])
            return inverse, self.neg(self.mul(node, inverse))
        if name == "atan2":
            y, x = arguments
            radius = self.add(self.mul(x, x), self.mul(y, y))
            return self.div(x, radius), self.neg(self.div(y, radius))
        return (self._slope(name, a, node),)

    @_equation("EQ-AD-GRAPH-001")
    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def _slope(self, name: str, a: int, node: int) -> int:
        """Return the derivative of a function of one argument.

        Args:
            name: Name of the function.
            a: Its argument.
            node: The node of its value, reused where the slope contains it.

        Equation:
            [EQ-AD-GRAPH-001].

        References:
            [EQ-AD-GRAPH-001], [REF-GRIEWANK-WALTHER-2008].

        """
        one = self.constant(1)
        square = self.mul(a, a)
        if name == "pow":
            r = self.data[node]
            return self.mul(self.constant(r), self.power(a, r - 1))
        if name == "sqrt":
            return self.div(self.constant(0.5), node)
        if name == "exp":
            return node
        if name == "expm1":
            return self.unary("exp", a)
        if name == "log":
            return self.div(one, a)
        if name == "log1p":
            return self.div(one, self.add(one, a))
        if name in ("log2", "log10"):
            base = self.constant(int(name[3:]))
            return self.div(one, self.mul(a, self.unary("log", base)))
        if name == "sin":
            return self.unary("cos", a)
        if name == "cos":
            return self.neg(self.unary("sin", a))
        if name == "tan":
            return self.add(one, self.mul(node, node))
        if name in ("asin", "acos"):
            root = self.div(one, self.unary("sqrt", self.sub(one, square)))
            return root if name == "asin" else self.neg(root)
        if name == "atan":
            return self.div(one, self.add(one, square))
        if name == "sinh":
            return self.unary("cosh", a)
        if name == "cosh":
            return self.unary("sinh", a)
        if name == "tanh":
            return self.sub(one, self.mul(node, node))
        if name in ("erf", "erfc"):
            # 2 / sqrt(pi) = sqrt(4 / pi) = 1 / sqrt(atan(1)).
            quarter_pi = self.unary("atan", one)
            bell = self.unary("exp", self.neg(square))
            slope = self.div(bell, self.unary("sqrt", quarter_pi))
            return slope if name == "erf" else self.neg(slope)
        if name == "abs":
            return self.unary("sign", a)
        return self.constant(0)  # sign

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def live(self, outputs: Iterable[int]) -> list[int]:
        """Return the nodes that the outputs need, in order of evaluation.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        needed: set[int] = set()
        waiting = list(outputs)
        while waiting:
            node = waiting.pop()
            if node not in needed:
                needed.add(node)
                waiting.extend(self.arguments[node])
        return sorted(needed)

    @_equation("EQ-AD-GRAPH-001")
    @_source("REF-GRIEWANK-WALTHER-2008", where="Section 3.1", relation="background")
    def tangents(
        self, outputs: Sequence[int], seeds: Mapping[int, Sequence[int]], width: int
    ) -> list[list[int]]:
        """Return the directional derivatives of the outputs as nodes.

        Args:
            outputs: Nodes to differentiate.
            seeds: For each input position, the nodes of its ``width`` tangents.
            width: Number of directions.

        Returns:
            One row of ``width`` nodes per output.

        Equation:
            [EQ-AD-GRAPH-001] (forward accumulation).

        References:
            [EQ-AD-GRAPH-001], [REF-GRIEWANK-WALTHER-2008, Section 3.1].

        """
        zero = self.constant(0)
        blank = [zero] * width
        rows: dict[int, Sequence[int]] = {}
        for node in self.live(outputs):
            if self.names[node] == "input":
                rows[node] = seeds.get(self.data[node], blank)
                continue
            arguments = self.arguments[node]
            if all(rows[a] is blank for a in arguments):
                rows[node] = blank
                continue
            partials = self._partials(node)
            row = blank
            for a, partial in zip(arguments, partials, strict=True):
                if rows[a] is not blank:
                    terms = [self.mul(partial, t) for t in rows[a]]
                    row = (
                        terms
                        if row is blank
                        else [self.add(u, v) for u, v in zip(row, terms, strict=True)]
                    )
            rows[node] = row
        return [list(rows[node]) for node in outputs]

    @_equation("EQ-AD-GRAPH-001")
    @_source("REF-GRIEWANK-WALTHER-2008", where="Section 3.2", relation="background")
    def adjoints(self, output: int, count: int) -> list[int]:
        """Return the gradient of one output with respect to all inputs.

        Args:
            output: Node to differentiate.
            count: Number of inputs.

        Returns:
            One node per input.

        Equation:
            [EQ-AD-GRAPH-001] (reverse accumulation).

        References:
            [EQ-AD-GRAPH-001], [REF-GRIEWANK-WALTHER-2008, Section 3.2].

        """
        bars: dict[int, int] = {output: self.constant(1)}
        gradient = [self.constant(0)] * count
        for node in reversed(self.live([output])):
            bar = bars.get(node)
            if bar is None:
                continue
            if self.names[node] == "input":
                gradient[self.data[node]] = bar
                continue
            arguments = self.arguments[node]
            if not arguments:
                continue
            for a, partial in zip(arguments, self._partials(node), strict=True):
                term = self.mul(bar, partial)
                bars[a] = term if a not in bars else self.add(bars[a], term)
        return gradient


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def _constant_operand(value: object) -> bool:
    """Tell whether an operand can enter a recording as a constant.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

    """
    if isinstance(value, bool | Dual | Expression):
        return False
    return isinstance(value, int | float | Fraction) or hasattr(value, "midpoint")


class Expression(_TapeOperand):
    """A recorded value: one node of a graph with the operators of a number.

    Attributes:
        graph: The graph that holds the operation.
        node: Its index.

    References:
        [EQ-AD-GRAPH-001], [REF-GRIEWANK-WALTHER-2008].

    """

    __slots__ = ("graph", "node")

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __init__(self, graph: ExpressionGraph, node: int) -> None:
        """Wrap a node.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        self.graph = graph
        self.node = node

    @property
    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def value(self) -> float:  # type: ignore[override]
        """Refuse to give a number; a recorded value has none.

        Raises:
            AutodiffUnsupportedError: Always.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        raise AutodiffUnsupportedError(
            "a recorded variable has no value: the recorded program must not "
            "branch on its variables, call float() or use math.* functions"
        )

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def _refuse(self, *_: object) -> Any:
        """Refuse a comparison or a conversion to a number.

        Raises:
            AutodiffUnsupportedError: Always.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        return self.value

    __float__ = __int__ = __index__ = __bool__ = _refuse
    __lt__ = __le__ = __gt__ = __ge__ = _refuse
    __hash__ = object.__hash__

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def _lift(self, other: object) -> int | None:
        """Return the node of the other operand, or ``None`` if unsupported.

        Raises:
            ValueError: If the operand was recorded in another graph.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        if isinstance(other, Expression):
            if other.graph is not self.graph:
                raise ValueError("operands belong to different recordings")
            return other.node
        return self.graph.constant(other) if _constant_operand(other) else None

    @_equation("EQ-AD-GRAPH-001")
    def _binary(self, name: str, other: object, reflected: bool) -> Expression:
        """Record a binary operation with the operands in the written order.

        References:
            [EQ-AD-GRAPH-001]. The operation is recorded.

        """
        node = self._lift(other)
        if node is None:
            return cast(Expression, NotImplemented)
        a, b = (node, self.node) if reflected else (self.node, node)
        return Expression(self.graph, getattr(self.graph, name)(a, b))

    @_equation("EQ-AD-GRAPH-001")
    def __add__(self, other: object) -> Expression:
        """Record ``self + other``.

        References:
            [EQ-AD-GRAPH-001]. The sum is recorded.

        """
        return self._binary("add", other, False)

    __radd__ = __add__

    @_equation("EQ-AD-GRAPH-001")
    def __sub__(self, other: object) -> Expression:
        """Record ``self - other``.

        References:
            [EQ-AD-GRAPH-001]. The difference is recorded.

        """
        return self._binary("sub", other, False)

    @_equation("EQ-AD-GRAPH-001")
    def __rsub__(self, other: object) -> Expression:
        """Record ``other - self``.

        References:
            [EQ-AD-GRAPH-001]. The difference is recorded.

        """
        return self._binary("sub", other, True)

    @_equation("EQ-AD-GRAPH-001")
    def __mul__(self, other: object) -> Expression:
        """Record ``self other``.

        References:
            [EQ-AD-GRAPH-001]. The product is recorded.

        """
        return self._binary("mul", other, False)

    __rmul__ = __mul__

    @_equation("EQ-AD-GRAPH-001")
    def __truediv__(self, other: object) -> Expression:
        """Record ``self / other``.

        References:
            [EQ-AD-GRAPH-001]. The quotient is recorded.

        """
        return self._binary("div", other, False)

    @_equation("EQ-AD-GRAPH-001")
    def __rtruediv__(self, other: object) -> Expression:
        """Record ``other / self``.

        References:
            [EQ-AD-GRAPH-001]. The quotient is recorded.

        """
        return self._binary("div", other, True)

    @_equation("EQ-AD-GRAPH-001")
    def __neg__(self) -> Expression:
        """Record ``-self``.

        References:
            [EQ-AD-GRAPH-001]. The negative is recorded.

        """
        return Expression(self.graph, self.graph.neg(self.node))

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __pos__(self) -> Expression:
        """Return the expression itself.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        return self

    @_equation("EQ-AD-GRAPH-001")
    def __abs__(self) -> Expression:
        """Record the absolute value.

        References:
            [EQ-AD-GRAPH-001]. The absolute value is recorded.

        """
        return Expression(self.graph, self.graph.unary("abs", self.node))

    @_equation("EQ-AD-GRAPH-001")
    def __pow__(self, exponent: object) -> Expression:
        """Record a power; a variable exponent becomes ``exp(b log a)``.

        References:
            [EQ-AD-GRAPH-001]. The power is recorded.

        """
        if isinstance(exponent, int | float) and not isinstance(exponent, bool):
            return Expression(self.graph, self.graph.power(self.node, exponent))
        node = self._lift(exponent)
        if node is None:
            return NotImplemented
        product = self.graph.mul(node, self.graph.unary("log", self.node))
        return Expression(self.graph, self.graph.unary("exp", product))

    @_equation("EQ-AD-GRAPH-001")
    def __rpow__(self, base: object) -> Expression:
        """Record ``base**self`` as ``exp(self log(base))``.

        References:
            [EQ-AD-GRAPH-001]. The power is recorded.

        """
        node = self._lift(base)
        if node is None:
            return NotImplemented
        product = self.graph.mul(self.node, self.graph.unary("log", node))
        return Expression(self.graph, self.graph.unary("exp", product))

    @_equation("EQ-AD-GRAPH-001")
    def _admath(self, name: str, arguments: tuple[object, ...]) -> Any:
        """Record ``admath.<name>(*arguments)``.

        Raises:
            AutodiffUnsupportedError: For a function without a rule
                (``lgamma``, ``digamma``, ``trigamma``).

        References:
            [EQ-AD-GRAPH-001]. The function value is recorded.

        """
        graph = self.graph
        nodes = []
        for argument in arguments:
            node = self._lift(argument)
            if node is None:
                raise AutodiffUnsupportedError(
                    f"admath.{name} cannot combine a recorded variable with "
                    f"{type(argument).__name__}"
                )
            nodes.append(node)
        if name in UNARY_FUNCTIONS:
            return Expression(graph, graph.unary(name, nodes[0]))
        if name == "fabs":
            return Expression(graph, graph.unary("abs", nodes[0]))
        if name == "atan2":
            return Expression(graph, graph._node("atan2", (nodes[0], nodes[1])))
        if name in ("fsum", "hypot"):
            total = graph.constant(0)
            for node in nodes:
                term = node if name == "fsum" else graph.mul(node, node)
                total = graph.add(total, term)
            if name == "hypot":
                total = graph.unary("sqrt", total)
            return Expression(graph, total)
        raise AutodiffUnsupportedError(f"admath.{name} cannot be recorded")


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def _midpoint(value: Any) -> Any:
    """Return an enclosure constant as its midpoint and a number as it is.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

    """
    return value.midpoint if hasattr(value, "midpoint") else value


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def _same(value: Any) -> Any:
    """Return a constant of a program as it is.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

    """
    return value


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def _sign(value: Any) -> Any:
    """Return the sign of an operand; an operand type may define its own.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

    """
    own = getattr(value, "sign", None)
    if own is not None:
        return own()
    return (value > 0) - (value < 0)


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def _square(value: Any) -> Any:
    """Return the square of an operand; an operand type may define its own.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

    """
    own = getattr(value, "square", None)
    return value * value if own is None else own()


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def _check_positions(wrt: Sequence[int] | None, size: int) -> None:
    """Refuse a position that is no input of a program.

    Raises:
        TypeError: If a position is not an integer.
        ValueError: If a position is outside of the inputs. The derivative would be a
            column of zeros.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No equation is evaluated.

    """
    for position in wrt or ():
        if integer_at_least(position, "wrt", 0) >= size:
            raise ValueError(f"wrt must be below the number of inputs, {size}")


@dataclass(frozen=True, slots=True)
class Program:
    """A recorded function of ``dimension`` variables.

    Attributes:
        graph: The operations.
        dimension: Number of inputs.
        outputs: Nodes of the results.
        scalar: Whether the recorded function returned a single value.

    References:
        [EQ-AD-GRAPH-001], [REF-GRIEWANK-WALTHER-2008].

    """

    graph: ExpressionGraph
    dimension: int
    outputs: tuple[int, ...]
    scalar: bool
    _tape: tuple[tuple[tuple[str, int, Any], ...], tuple[int, ...]] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def operation_count(self) -> int:
        """Return the number of operations, without inputs and constants.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        return sum(1 for i in self.graph.live(self.outputs) if self.graph.arguments[i])

    @_equation("EQ-AD-GRAPH-001")
    def evaluate(
        self,
        point: Sequence[Any],
        *,
        constant: Callable[[Any], Any] = _midpoint,
    ) -> tuple[Any, ...]:
        """Run the program on operands of any arithmetic.

        Args:
            point: One operand per input: floats, dual numbers, series,
                intervals or any other type with the operators and an
                ``admath`` rule.
            constant: Conversion of the constants of the program. By default
                an enclosure is replaced by its midpoint; interval arithmetic
                passes a function that keeps it.

        Returns:
            The outputs as a tuple, also for a scalar program.

        Raises:
            ValueError: If the number of operands differs from ``dimension``.

        References:
            [EQ-AD-GRAPH-001]. The recorded operations are performed.

        """
        if len(point) != self.dimension:
            raise ValueError(f"point must have length {self.dimension}")
        tape, places = self._tape if self._tape is not None else self._compiled()
        values: list[Any] = []
        put = values.append
        for name, a, b in tape:
            if name == "mul":
                put(values[a] * values[b])
            elif name == "add":
                put(values[a] + values[b])
            elif name == "sub":
                put(values[a] - values[b])
            elif name == "div":
                put(values[a] / values[b])
            elif name == "input":
                put(point[a])
            elif name == "constant":
                put(constant(b))
            elif name == "neg":
                put(-values[a])
            elif name == "sqr":
                put(_square(values[a]))
            elif name == "pow":
                put(values[a] ** b)
            elif name == "abs":
                put(abs(values[a]))
            elif name == "sign":
                put(_sign(values[a]))
            elif name == "atan2":
                put(admath.atan2(values[a], values[b]))
            else:
                put(getattr(admath, name)(values[a]))
        return tuple([values[i] for i in places])

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def _compiled(self) -> tuple[tuple[tuple[str, int, Any], ...], tuple[int, ...]]:
        """Return the needed operations with renumbered operands, kept for reuse.

        A recording only grows and never changes, so the list stays valid.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        graph = self.graph
        order = graph.live(self.outputs)
        place = {node: i for i, node in enumerate(order)}
        tape: list[tuple[str, int, Any]] = []
        for node in order:
            name, arguments = graph.names[node], graph.arguments[node]
            if name == "input":
                tape.append((name, graph.data[node], None))
            elif name == "constant":
                tape.append((name, 0, graph.data[node]))
            elif name == "pow":
                tape.append((name, place[arguments[0]], graph.data[node]))
            else:
                other = place[arguments[1]] if len(arguments) > 1 else None
                tape.append((name, place[arguments[0]], other))
        compiled = (tuple(tape), tuple(place[node] for node in self.outputs))
        object.__setattr__(self, "_tape", compiled)
        return compiled

    @_equation("EQ-AD-GRAPH-001")
    def __call__(self, point: Sequence[Any]) -> Any:
        """Return the value: one operand for a scalar program, else a tuple.

        References:
            [EQ-AD-GRAPH-001]. The recorded operations are performed.

        """
        values = self.evaluate(point)
        return values[0] if self.scalar else values

    @_equation("EQ-AD-GRAPH-001")
    def jacobian(self, wrt: Sequence[int] | None = None) -> Program:
        """Return the program of the Jacobian matrix, row after row.

        Args:
            wrt: Positions of the inputs to differentiate for; all by default.

        Returns:
            A program with ``len(outputs) * len(wrt)`` outputs.

        Raises:
            ValueError: If a number is missing.

        Equation:
            [EQ-AD-GRAPH-001].

        References:
            [EQ-AD-GRAPH-001].

        """
        _check_positions(wrt, self.dimension)
        positions = range(self.dimension) if wrt is None else wrt
        width = len(positions)
        zero, one = self.graph.constant(0), self.graph.constant(1)
        seeds = {
            p: [one if k == j else zero for k in range(width)]
            for j, p in enumerate(positions)
        }
        rows = self.graph.tangents(self.outputs, seeds, width)
        return Program(
            self.graph, self.dimension, tuple(v for row in rows for v in row), False
        )

    @_equation("EQ-AD-GRAPH-001")
    def gradient(self) -> Program:
        """Return the program of the gradient of a scalar program.

        Raises:
            ValueError: If the program has more than one output.

        Equation:
            [EQ-AD-GRAPH-001].

        References:
            [EQ-AD-GRAPH-001].

        """
        if len(self.outputs) != 1:
            raise ValueError("gradient needs a program with one output")
        nodes = self.graph.adjoints(self.outputs[0], self.dimension)
        return Program(self.graph, self.dimension, tuple(nodes), False)

    @_equation("EQ-AD-GRAPH-001")
    def hessian(self) -> Program:
        """Return the program of the Hessian of a scalar program, row by row.

        Raises:
            ValueError: If the program has more than one output.

        Equation:
            [EQ-AD-GRAPH-001].

        References:
            [EQ-AD-GRAPH-001].

        """
        return self.gradient().jacobian()

    @_equation("EQ-AD-GRAPH-001")
    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def variational(self, wrt: Sequence[int], width: int | None = None) -> Program:
        """Return the program of ``f`` and of ``Df V`` for a matrix ``V``.

        For an ordinary differential equation ``x' = f(x)`` these are the
        right-hand sides of the state and of its derivatives with respect to
        the initial state.

        Args:
            wrt: Positions of the inputs that ``V`` belongs to, one row each.
            width: Number of columns of ``V``; ``len(wrt)`` by default.

        Returns:
            A new recording. Its inputs are those of this program followed by
            the entries of ``V``, row after row; its outputs are ``f`` followed
            by ``Df V``, row after row.

        Raises:
            ValueError: If a number is missing.

        Equation:
            [EQ-AD-GRAPH-001].

        References:
            [EQ-AD-GRAPH-001], [REF-GRIEWANK-WALTHER-2008].

        """
        _check_positions(wrt, self.dimension)
        columns = len(wrt) if width is None else integer_at_least(width, "width")
        graph = ExpressionGraph()
        size = self.dimension + len(wrt) * columns
        inputs = [Expression(graph, graph.variable(i)) for i in range(size)]
        values = self.evaluate(inputs[: self.dimension], constant=_same)
        outputs = [
            v.node if isinstance(v, Expression) else graph.constant(v) for v in values
        ]
        seeds = {
            p: [self.dimension + i * columns + j for j in range(columns)]
            for i, p in enumerate(wrt)
        }
        nodes = {p: [inputs[k].node for k in row] for p, row in seeds.items()}
        rows = graph.tangents(outputs, nodes, columns)
        return Program(
            graph, size, (*outputs, *(v for row in rows for v in row)), False
        )

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def join(self, *others: Program) -> Program:
        """Return one program with the outputs of several of the same graph.

        Raises:
            ValueError: If a program was recorded separately.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        if any(other.graph is not self.graph for other in others):
            raise ValueError("programs belong to different recordings")
        outputs = self.outputs + tuple(v for other in others for v in other.outputs)
        return Program(self.graph, self.dimension, outputs, False)


@_equation("EQ-AD-GRAPH-001")
@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def trace_program(
    function: Callable[[tuple[Any, ...]], Any], dimension: int
) -> Program:
    """Record a function of ``dimension`` variables as a program.

    Args:
        function: Called once with a tuple of recorded variables. It returns
            one value or a sequence of values and is written with the
            arithmetic operators, ``abs`` and
            :class:`~uncertis.numerics.admath`.
        dimension: Number of variables, at least one.

    Returns:
        The recorded program.

    Raises:
        AutodiffUnsupportedError: If the function compares a variable,
            converts it to a number or calls a function without a rule.
        TypeError: If a result is neither a number nor a recorded value.

    Equation:
        [EQ-AD-GRAPH-001].

    References:
        [EQ-AD-GRAPH-001], [REF-GRIEWANK-WALTHER-2008].

    """
    size = integer_at_least(dimension, "dimension")
    graph = ExpressionGraph()
    variables = tuple(Expression(graph, graph.variable(i)) for i in range(size))
    result = function(variables)
    scalar = not isinstance(result, Sequence)
    outputs = []
    for value in (result,) if scalar else result:
        if isinstance(value, Expression):
            if value.graph is not graph:
                raise ValueError("a result belongs to another recording")
            outputs.append(value.node)
        elif _constant_operand(value):
            outputs.append(graph.constant(value))
        else:
            raise TypeError(
                f"function must return numbers or recorded values, got "
                f"{type(value).__name__}"
            )
    if not outputs:
        raise ValueError("function must return at least one value")
    return Program(graph, size, tuple(outputs), scalar)
