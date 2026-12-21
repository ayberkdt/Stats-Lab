"""Sparsity detection by propagating variable dependencies through a program.

The function is evaluated once on operands that carry, next to the ordinary
value, the *set of inputs the value may depend on*. An operation never looks
at a derivative value: the result of ``a * b`` depends on every input of
``a`` and of ``b`` even where ``b`` is ``0.0``, so an entry is never dropped
because it vanishes at the evaluation point [EQ-AD-SPARSITY-002].

Three propagations are provided.

``forward``
    Each operand holds the set of inputs it depends on (a bit set over the
    inputs). The sets of the outputs are the rows of the Jacobian pattern.
``reverse``
    The operations are recorded with their parents; the sets of outputs
    that depend on each node are then propagated from the outputs back to
    the inputs. The sets of the inputs are the columns of the pattern. The
    bit sets range over the outputs, which is cheaper for few outputs.
``second order``
    In addition to the forward sets, every nonlinear operation adds the
    pairs of inputs it can couple to one shared set of pairs
    [EQ-AD-SPARSITY-003]. The result is a superset of the Hessian pattern of
    every output, and of any weighted sum of the outputs.

Limits, stated because a pattern that is too small gives wrong derivatives
without any error:

* The pattern is that of the operations *executed*. A comparison of an
  operand (``if x > 0``) or a read of its value selects a branch from the
  evaluation point; the result is then marked ``value_dependent`` and holds
  for inputs that take the same branches only.
* Converting an operand to ``float`` or ``int`` is refused, because the
  dependency would be lost silently.
* The pattern is conservative: ``x - x`` is recorded as depending on ``x``.

Experimental (unreleased; ADR-0560).

References:
    [EQ-AD-SPARSITY-002], [EQ-AD-SPARSITY-003],
    [REF-GRIEWANK-WALTHER-2008].

"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.numerics.autodiff.forward import (
    AutodiffUnsupportedError,
    Dual,
    _point,
    _TapeOperand,
    admath,
)
from uncertis.numerics.autodiff.sparse.pattern import SparsityPattern

__all__ = [
    "DependencyTracer",
    "DetectedSparsity",
    "hessian_sparsity",
    "jacobian_sparsity",
]

_LINEAR_FUNCTIONS = frozenset({"fsum"})


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _bits(mask: int) -> Iterator[int]:
    """Yield the positions of the set bits of ``mask`` in increasing order.

    References:
        [REF-PYTHON-DATAMODEL]. No equation is evaluated.

    """
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


class _Trace:
    """Shared record of one traced evaluation.

    References:
        [EQ-AD-SPARSITY-002], [EQ-AD-SPARSITY-003].

    """

    __slots__ = (
        "comparisons",
        "interactions",
        "operations",
        "parents",
        "second_order",
        "value_reads",
    )

    @_equation("EQ-AD-SPARSITY-002")
    def __init__(self, *, reverse: bool, second_order: bool) -> None:
        """Start an empty record.

        References:
            [EQ-AD-SPARSITY-002].

        """
        self.comparisons = 0
        self.value_reads = 0
        self.operations = 0
        self.second_order = second_order
        self.interactions: dict[int, int] = {}
        self.parents: list[tuple[int, ...]] | None = [] if reverse else None

    @_equation("EQ-AD-SPARSITY-003")
    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def couple(self, first: int, second: int) -> None:
        """Record that the inputs of ``first`` may interact with ``second``.

        Adds the pairs ``first x second`` and ``second x first``.

        Equation:
            [EQ-AD-SPARSITY-003].

        References:
            [REF-GRIEWANK-WALTHER-2008].

        """
        if not self.second_order or not first or not second:
            return
        interactions = self.interactions
        for i in _bits(first):
            interactions[i] = interactions.get(i, 0) | second
        if first != second:
            for i in _bits(second):
                interactions[i] = interactions.get(i, 0) | first


@_equation("EQ-AD-SPARSITY-002")
def _refuse(what: str) -> AutodiffUnsupportedError:
    """Return the error for an operation that would hide a dependency.

    References:
        [EQ-AD-SPARSITY-002].

    """
    return AutodiffUnsupportedError(
        f"{what} of a dependency tracer would hide its dependencies; write the "
        "function with arithmetic operators and admath"
    )


class DependencyTracer(_TapeOperand):
    """A value together with the set of inputs it may depend on.

    Instances are created by :func:`jacobian_sparsity` and
    :func:`hessian_sparsity`; a function under analysis receives them in
    place of numbers.

    Equation:
        [EQ-AD-SPARSITY-002].

    References:
        [REF-GRIEWANK-WALTHER-2008].

    """

    __slots__ = ("_deps", "_node", "_primal_value", "_trace")

    @_equation("EQ-AD-SPARSITY-002")
    def __init__(
        self, value: float, deps: int, trace: _Trace, parents: tuple[int, ...]
    ) -> None:
        """Create an operand and, in reverse propagation, record its parents.

        References:
            [EQ-AD-SPARSITY-002].

        """
        self._primal_value = value
        self._deps = deps
        self._trace = trace
        trace.operations += 1
        if trace.parents is None:
            self._node = -1
        else:
            self._node = len(trace.parents)
            trace.parents.append(parents)

    @property
    @_equation("EQ-AD-SPARSITY-002")
    def value(self) -> float:
        """The ordinary value; reading it marks the pattern value dependent.

        References:
            [EQ-AD-SPARSITY-002].

        """
        self._trace.value_reads += 1
        return self._primal_value

    @value.setter
    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 Data Model, Section 3.3.2.2",
        review="locator_checked",
        relation="background",
    )
    def value(self, value: float) -> None:
        """Refuse assignment; an operand is immutable.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        raise AttributeError("a DependencyTracer is immutable")

    # -- construction of results ----------------------------------------

    @_equation("EQ-AD-SPARSITY-002")
    def _operand(self, other: object) -> tuple[float, int, tuple[int, ...]] | None:
        """Return value, dependency set and parents of the other operand.

        Returns ``None`` for a type this class does not combine with.

        References:
            [EQ-AD-SPARSITY-002].

        """
        if isinstance(other, DependencyTracer):
            if other._trace is not self._trace:
                raise ValueError("dependency tracers of two evaluations were mixed")
            parents = (other._node,) if other._node >= 0 else ()
            return other._primal_value, other._deps, parents
        if isinstance(other, Dual | _TapeOperand):
            raise TypeError(
                f"a DependencyTracer does not combine with {type(other).__name__}"
            )
        if isinstance(other, bool) or not isinstance(other, int | float):
            return None
        return float(other), 0, ()

    @_equation("EQ-AD-SPARSITY-002")
    def _result(
        self, value: float, deps: int, parents: tuple[int, ...]
    ) -> DependencyTracer:
        """Create the result of an operation of this evaluation.

        References:
            [EQ-AD-SPARSITY-002].

        """
        return DependencyTracer(value, deps, self._trace, parents)

    @_equation("EQ-AD-SPARSITY-002")
    def _own(self) -> tuple[int, ...]:
        """Return this operand as a parent list.

        References:
            [EQ-AD-SPARSITY-002].

        """
        return (self._node,) if self._node >= 0 else ()

    # -- conversions that would lose the dependency ----------------------

    @_equation("EQ-AD-SPARSITY-002")
    def __float__(self) -> float:
        """Refuse the conversion.

        References:
            [EQ-AD-SPARSITY-002].

        """
        raise _refuse("float()")

    @_equation("EQ-AD-SPARSITY-002")
    def __int__(self) -> int:
        """Refuse the conversion.

        References:
            [EQ-AD-SPARSITY-002].

        """
        raise _refuse("int()")

    @_equation("EQ-AD-SPARSITY-002")
    def __index__(self) -> int:
        """Refuse the conversion.

        References:
            [EQ-AD-SPARSITY-002].

        """
        raise _refuse("use as an index")

    # -- comparisons: follow the evaluation point and record it -----------

    @_equation("EQ-AD-SPARSITY-002")
    def _compared(self, other: object) -> float:
        """Record a comparison and return the other value.

        References:
            [EQ-AD-SPARSITY-002].

        """
        self._trace.comparisons += 1
        if isinstance(other, DependencyTracer):
            return other._primal_value
        return cast(float, other)

    @_equation("EQ-AD-SPARSITY-002")
    def __bool__(self) -> bool:
        """Truth of the value; recorded as a comparison.

        References:
            [EQ-AD-SPARSITY-002].

        """
        self._trace.comparisons += 1
        return bool(self._primal_value)

    @_equation("EQ-AD-SPARSITY-002")
    def __eq__(self, other: object) -> bool:
        """Compare values; recorded as a comparison.

        References:
            [EQ-AD-SPARSITY-002].

        """
        if not isinstance(other, DependencyTracer | int | float):
            return NotImplemented
        return self._primal_value == self._compared(other)

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model: object.__hash__",
        review="locator_checked",
        relation="background",
        note="Python special-method protocol for this definition.",
    )
    def __hash__(self) -> int:
        """Hash by identity; an operand is not interchangeable with its value.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return id(self)

    @_equation("EQ-AD-SPARSITY-002")
    def __lt__(self, other: float | DependencyTracer) -> bool:  # type: ignore[has-type, unused-ignore]
        """Compare values; recorded as a comparison.

        References:
            [EQ-AD-SPARSITY-002].

        """
        return self._primal_value < self._compared(other)

    @_equation("EQ-AD-SPARSITY-002")
    def __le__(self, other: float | DependencyTracer) -> bool:  # type: ignore[has-type, unused-ignore]
        """Compare values; recorded as a comparison.

        References:
            [EQ-AD-SPARSITY-002].

        """
        return self._primal_value <= self._compared(other)

    @_equation("EQ-AD-SPARSITY-002")
    def __gt__(self, other: float | DependencyTracer) -> bool:
        """Compare values; recorded as a comparison.

        References:
            [EQ-AD-SPARSITY-002].

        """
        return self._primal_value > self._compared(other)

    @_equation("EQ-AD-SPARSITY-002")
    def __ge__(self, other: float | DependencyTracer) -> bool:
        """Compare values; recorded as a comparison.

        References:
            [EQ-AD-SPARSITY-002].

        """
        return self._primal_value >= self._compared(other)

    # -- linear operations ----------------------------------------------

    @_equation("EQ-AD-SPARSITY-002")
    def __neg__(self) -> DependencyTracer:
        """Negation depends on the same inputs.

        References:
            [EQ-AD-SPARSITY-002].

        """
        return self._result(-self._primal_value, self._deps, self._own())

    @_equation("EQ-AD-SPARSITY-002")
    def __pos__(self) -> DependencyTracer:
        """Identity.

        References:
            [EQ-AD-SPARSITY-002].

        """
        return self

    @_equation("EQ-AD-SPARSITY-002")
    def __abs__(self) -> DependencyTracer:
        """Absolute value: piecewise linear, so no pair is coupled.

        References:
            [EQ-AD-SPARSITY-002].

        """
        return self._result(abs(self._primal_value), self._deps, self._own())

    @_equation("EQ-AD-SPARSITY-002")
    def _sum(self, other: object, sign: float, reflected: bool) -> DependencyTracer:
        """Return ``self + sign * other`` or its reflection.

        References:
            [EQ-AD-SPARSITY-002].

        """
        operand = self._operand(other)
        if operand is None:
            return cast(DependencyTracer, NotImplemented)
        value, deps, parents = operand
        if reflected:
            total = value + sign * self._primal_value
        else:
            total = self._primal_value + sign * value
        return self._result(total, self._deps | deps, self._own() + parents)

    @_equation("EQ-AD-SPARSITY-002")
    def __add__(self, other: object) -> DependencyTracer:
        """Sum: union of the dependency sets.

        References:
            [EQ-AD-SPARSITY-002].

        """
        return self._sum(other, 1.0, False)

    @_equation("EQ-AD-SPARSITY-002")
    def __radd__(self, other: object) -> DependencyTracer:
        """Reflected sum.

        References:
            [EQ-AD-SPARSITY-002].

        """
        return self._sum(other, 1.0, True)

    @_equation("EQ-AD-SPARSITY-002")
    def __sub__(self, other: object) -> DependencyTracer:
        """Difference: union of the dependency sets.

        References:
            [EQ-AD-SPARSITY-002].

        """
        return self._sum(other, -1.0, False)

    @_equation("EQ-AD-SPARSITY-002")
    def __rsub__(self, other: object) -> DependencyTracer:
        """Reflected difference.

        References:
            [EQ-AD-SPARSITY-002].

        """
        return self._sum(other, -1.0, True)

    # -- nonlinear operations -------------------------------------------

    @_equation("EQ-AD-SPARSITY-003")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 7.3, Eq. (7.19)",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived copy saved by hand.",
    )
    def __mul__(self, other: object) -> DependencyTracer:
        """Product: union of the sets; the two factors are coupled.

        Equation:
            [EQ-AD-SPARSITY-003].

        References:
            [REF-GRIEWANK-WALTHER-2008, Section 7.3, Eq. (7.19)].

        """
        operand = self._operand(other)
        if operand is None:
            return cast(DependencyTracer, NotImplemented)
        value, deps, parents = operand
        self._trace.couple(self._deps, deps)
        return self._result(
            self._primal_value * value, self._deps | deps, self._own() + parents
        )

    __rmul__ = __mul__

    @_equation("EQ-AD-SPARSITY-003")
    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __truediv__(self, other: object) -> DependencyTracer:
        """Quotient: the denominator is coupled with both operands.

        Equation:
            [EQ-AD-SPARSITY-003].

        References:
            [REF-GRIEWANK-WALTHER-2008].

        """
        operand = self._operand(other)
        if operand is None:
            return cast(DependencyTracer, NotImplemented)
        value, deps, parents = operand
        self._trace.couple(self._deps, deps)
        self._trace.couple(deps, deps)
        return self._result(
            self._primal_value / value, self._deps | deps, self._own() + parents
        )

    @_equation("EQ-AD-SPARSITY-003")
    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __rtruediv__(self, other: object) -> DependencyTracer:
        """Reflected quotient ``other / self``.

        Equation:
            [EQ-AD-SPARSITY-003].

        References:
            [REF-GRIEWANK-WALTHER-2008].

        """
        operand = self._operand(other)
        if operand is None:
            return cast(DependencyTracer, NotImplemented)
        value, deps, parents = operand
        self._trace.couple(self._deps, deps)
        self._trace.couple(self._deps, self._deps)
        return self._result(
            value / self._primal_value, self._deps | deps, parents + self._own()
        )

    @_equation("EQ-AD-SPARSITY-003")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 7.3, Eq. (7.18)",
        review="equation_read",
        relation="background",
        note="Locator read in the archived copy saved by hand.",
    )
    def __pow__(self, other: object) -> DependencyTracer:
        """Power: every input of base and exponent may couple with every other.

        A constant exponent equal to one keeps the operation linear.

        Equation:
            [EQ-AD-SPARSITY-003].

        References:
            [REF-GRIEWANK-WALTHER-2008, Section 7.3, Eq. (7.18)].

        """
        operand = self._operand(other)
        if operand is None:
            return cast(DependencyTracer, NotImplemented)
        value, deps, parents = operand
        union = self._deps | deps
        if deps or value != 1.0:
            self._trace.couple(union, union)
        return self._result(self._primal_value**value, union, self._own() + parents)

    @_equation("EQ-AD-SPARSITY-003")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 7.3, Eq. (7.18)",
        review="equation_read",
        relation="background",
        note="Locator read in the archived copy saved by hand.",
    )
    def __rpow__(self, other: object) -> DependencyTracer:
        """Reflected power ``other ** self``.

        Equation:
            [EQ-AD-SPARSITY-003].

        References:
            [REF-GRIEWANK-WALTHER-2008, Section 7.3, Eq. (7.18)].

        """
        operand = self._operand(other)
        if operand is None:
            return cast(DependencyTracer, NotImplemented)
        value, deps, parents = operand
        union = self._deps | deps
        self._trace.couple(union, union)
        return self._result(value**self._primal_value, union, parents + self._own())

    @_equation("EQ-AD-SPARSITY-003")
    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def _admath(self, name: str, arguments: tuple[object, ...]) -> float:
        """Evaluate ``admath.<name>`` on the values and merge the dependencies.

        Every argument may couple with every other one, except for
        ``fsum``, which is linear.

        Equation:
            [EQ-AD-SPARSITY-003].

        References:
            [REF-GRIEWANK-WALTHER-2008].

        """
        values: list[float] = []
        union = 0
        parents: tuple[int, ...] = ()
        for argument in arguments:
            operand = self._operand(argument)
            if operand is None:
                raise TypeError(
                    f"admath.{name} received {type(argument).__name__} next to a "
                    "DependencyTracer"
                )
            value, deps, nodes = operand
            values.append(value)
            union |= deps
            parents += nodes
        if name == "fsum":
            primal = admath.fsum(values)
        else:
            primal = getattr(admath, name)(*values)
        if name not in _LINEAR_FUNCTIONS:
            self._trace.couple(union, union)
        return cast(float, self._result(float(primal), union, parents))


@dataclass(frozen=True)
class DetectedSparsity:
    """A detected pattern and what the detection can vouch for.

    Attributes:
        pattern: The structural pattern (Jacobian: outputs by inputs;
            Hessian: inputs by inputs, symmetric).
        kind: ``"jacobian"`` or ``"hessian"``.
        mode: ``"forward"``, ``"reverse"`` or ``"second_order"``.
        value_dependent: ``True`` when the evaluation compared an operand or
            read its value. The pattern then belongs to the branches taken
            at this point and may differ at another point.
        comparisons: Number of comparisons of operands.
        value_reads: Number of reads of an operand's value from outside.
        operations: Number of operands created.

    References:
        [EQ-AD-SPARSITY-002], [EQ-AD-SPARSITY-003].

    """

    pattern: SparsityPattern
    kind: str
    mode: str
    value_dependent: bool
    comparisons: int
    value_reads: int
    operations: int


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _outputs(result: object, name: str) -> tuple[object, ...]:
    """Return the outputs of a vector function as a tuple.

    Raises:
        TypeError: If the function does not return a sequence.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if isinstance(result, str | bytes) or not isinstance(result, Sequence):
        raise TypeError(f"{name} must return a sequence")
    return tuple(result)


@_equation("EQ-AD-SPARSITY-002")
def _output_tracer(item: object, trace: _Trace) -> DependencyTracer | None:
    """Return an output as a tracer of this evaluation, or ``None`` if constant.

    Raises:
        TypeError: For an output that is neither a number nor a tracer.

    References:
        [EQ-AD-SPARSITY-002].

    """
    if isinstance(item, DependencyTracer):
        if item._trace is not trace:
            raise ValueError("function returned a tracer of another evaluation")
        return item
    if isinstance(item, bool) or not isinstance(item, int | float):
        raise TypeError(
            "function must return numbers or dependency tracers, got "
            f"{type(item).__name__}"
        )
    return None


@_equation("EQ-AD-SPARSITY-002")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Sections 7.1-7.2, pp. 147-153",
    review="locator_checked",
    relation="background",
    note=(
        "Gives structural dependency propagation for sparse first derivatives. "
        "The code's chosen pattern representation and cancellation policy are "
        "local."
    ),
)
@_scientific_method(
    "uncertis.jacobian_sparsity",
    operation="numerics.autodiff.jacobian_pattern_detection",
)
def jacobian_sparsity(
    function: Callable[[tuple[DependencyTracer, ...]], Sequence[object]],
    x: Sequence[float],
    *,
    mode: str = "forward",
) -> DetectedSparsity:
    """Detect the sparsity pattern of the Jacobian of a vector function.

    The function is evaluated once at ``x`` on dependency tracers. Entry
    ``(k, j)`` is in the pattern when output ``k`` was computed from input
    ``j`` through any chain of operations, whatever the derivative value.

    Args:
        function: Function of a tuple of operands returning a sequence,
            written with arithmetic operators and
            :class:`~uncertis.numerics.admath`.
        x: Finite evaluation point; it fixes the branches that are taken.
        mode: ``"forward"`` (sets of inputs carried forward) or
            ``"reverse"`` (sets of outputs carried backward over the
            recorded operations). Both give the same pattern.

    Returns:
        The pattern with the counts of comparisons and value reads.

    Raises:
        ValueError: For an unknown mode or an empty point.
        TypeError: If the function does not return a sequence of numbers or
            tracers.
        AutodiffUnsupportedError: If the function converts an operand to a
            plain number.

    Equation:
        [EQ-AD-SPARSITY-002].

    References:
        [REF-GRIEWANK-WALTHER-2008].

    """
    if mode not in ("forward", "reverse"):
        raise ValueError(f"mode must be 'forward' or 'reverse', got {mode!r}")
    point = _point(x)
    size = len(point)
    reverse = mode == "reverse"
    trace = _Trace(reverse=reverse, second_order=False)
    inputs = tuple(
        DependencyTracer(value, 0 if reverse else 1 << j, trace, ())
        for j, value in enumerate(point)
    )
    outputs = [
        _output_tracer(item, trace) for item in _outputs(function(inputs), "function")
    ]
    if reverse:
        rows = _reverse_rows(trace, outputs, size)
    else:
        rows = [
            tuple(_bits(item._deps)) if item is not None else () for item in outputs
        ]
    return DetectedSparsity(
        pattern=SparsityPattern((len(outputs), size), rows),
        kind="jacobian",
        mode=mode,
        value_dependent=bool(trace.comparisons or trace.value_reads),
        comparisons=trace.comparisons,
        value_reads=trace.value_reads,
        operations=trace.operations,
    )


@_equation("EQ-AD-SPARSITY-002")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 7.2, Table 7.2",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived copy saved by hand.",
)
def _reverse_rows(
    trace: _Trace, outputs: Sequence[DependencyTracer | None], size: int
) -> list[tuple[int, ...]]:
    """Propagate the sets of dependent outputs from the outputs to the inputs.

    Nodes are visited in reverse order of creation, so every node is final
    before its parents receive its set.

    Equation:
        [EQ-AD-SPARSITY-002].

    References:
        [REF-GRIEWANK-WALTHER-2008, Section 7.2, Table 7.2].

    """
    parents = cast(list[tuple[int, ...]], trace.parents)
    reach = [0] * len(parents)
    for k, item in enumerate(outputs):
        if item is not None:
            reach[item._node] |= 1 << k
    for node in range(len(parents) - 1, -1, -1):
        mask = reach[node]
        if mask:
            for parent in parents[node]:
                reach[parent] |= mask
    rows: list[list[int]] = [[] for _ in outputs]
    for j in range(size):
        for k in _bits(reach[j]):
            rows[k].append(j)
    return [tuple(row) for row in rows]


@_equation("EQ-AD-SPARSITY-003")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 7.3, Eqs. (7.17)-(7.19)",
    review="equation_read",
    relation="background",
    note=(
        "Gives conservative Hessian pattern propagation through prior patterns "
        "and products of first-order supports."
    ),
)
@_scientific_method(
    "uncertis.hessian_sparsity",
    operation="numerics.autodiff.hessian_sparsity_detection",
)
def hessian_sparsity(
    function: Callable[[tuple[DependencyTracer, ...]], object],
    x: Sequence[float],
) -> DetectedSparsity:
    """Detect a superset of the Hessian pattern of a scalar function.

    Every nonlinear operation couples the inputs of its arguments: a product
    couples the inputs of one factor with those of the other, a nonlinear
    function of one argument couples the inputs of that argument with each
    other, and sums couple nothing. The union of these pairs over the whole
    evaluation contains every pair ``(i, j)`` with a second derivative that
    can be nonzero. It also contains the pairs of intermediate results that
    do not reach the output, so it can be larger than necessary and is never
    smaller.

    A function returning a sequence is accepted; the pattern then covers
    the Hessian of every output, and so of any weighted sum of them (the
    Hessian of a Lagrangian).

    Args:
        function: Function of a tuple of operands returning a number, an
            operand, or a sequence of them.
        x: Finite evaluation point; it fixes the branches that are taken.

    Returns:
        The symmetric pattern with the counts of comparisons and value reads.

    Raises:
        TypeError: If the function returns something else.
        AutodiffUnsupportedError: If the function converts an operand to a
            plain number.

    Equation:
        [EQ-AD-SPARSITY-003].

    References:
        [REF-GRIEWANK-WALTHER-2008].

    """
    point = _point(x)
    size = len(point)
    trace = _Trace(reverse=False, second_order=True)
    inputs = tuple(
        DependencyTracer(value, 1 << j, trace, ()) for j, value in enumerate(point)
    )
    result = function(inputs)
    items = (
        tuple(result)
        if isinstance(result, Sequence) and not isinstance(result, str | bytes)
        else (result,)
    )
    for item in items:
        _output_tracer(item, trace)
    rows = [tuple(_bits(trace.interactions.get(i, 0))) for i in range(size)]
    return DetectedSparsity(
        pattern=SparsityPattern((size, size), rows),
        kind="hessian",
        mode="second_order",
        value_dependent=bool(trace.comparisons or trace.value_reads),
        comparisons=trace.comparisons,
        value_reads=trace.value_reads,
        operations=trace.operations,
    )
