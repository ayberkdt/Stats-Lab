"""Forward-mode automatic differentiation with (nested) dual numbers.

A :class:`Dual` carries a value ``a`` and a tangent vector ``b`` and stands
for the truncated Taylor expansion ``a + b . eps`` with ``eps_i eps_j = 0``.
Every arithmetic operation and every elementary function in :class:`admath`
propagates the tangent by the chain rule
``f(a + b eps) = f(a) + f'(a) b eps`` ([EQ-AD-DUAL-001]), so evaluating a
function once on the seeds ``x_i + e_i eps`` returns its value and its whole
gradient (vector-tangent mode, Griewank and Walther 2008, Chapter 3). The
derivatives are exact up to floating-point rounding: there is no step size.

Nesting a dual inside a dual (the value and tangent entries are themselves
duals) differentiates twice; :func:`hessian` uses this forward-over-forward
mode ([EQ-AD-HESSIAN-001]). Each nesting level has its own ``order``; an
operand of lower order is treated as a constant by a higher-order one.

A derivative may be taken inside a function that is itself differentiated.
Every call of this module gives its seeds an order that no earlier call had,
so the perturbation of the inner call is never confused with that of the outer
one: for ``x d/dy (x + y)`` the inner derivative is one, not two. The inner
evaluation point may be a dual of the outer call, and the inner result then is
one too.

A function may build its own duals, for example to supply the derivative of a
primitive: ``Dual(f(x.value), [slope * t for t in x.tangent])``. Such a dual
belongs to the differentiation that is running. Inside a nested derivative more
than one is running, and the constructor then asks for ``order=x.order``. The
same argument is needed in a thread that the function starts itself.

Status and limits (ADR-0065, experimental inside a stable package)
    * Only code written with ``+ - * / **``, comparisons, ``abs`` and the
      :class:`admath` functions propagates derivatives. ``math.exp(d)``,
      ``float(d)``, ``int(d)``, ``round(d)``, ``math.fsum`` and validators that
      call ``float`` raise :class:`AutodiffUnsupportedError` (a ``TypeError``)
      instead of silently dropping the tangent. Consumers such as the HMC/NUTS
      samplers catch it and fall back to finite differences, recording which
      method they used.
    * Comparisons and ``bool`` use the (innermost) value, so branches select
      a piece of a piecewise function and the derivative of that piece is
      returned. At a kink (``abs`` at 0, ``hypot`` at the origin) the
      derivative is defined as 0 (``strict_kinks`` makes those two raise
      ``NonDifferentiableError`` instead; ADR-0343); at a pole the float
      operation raises (``ZeroDivisionError``, ``ValueError``) as it does in
      :mod:`math`.
    * ``digamma`` of a dual needs ``trigamma``; ``trigamma`` of a dual (a third
      derivative of ``lgamma``) is not available and raises.
    * Cost: a vector-tangent evaluation costs about ``d`` times one float
      evaluation in this pure-Python implementation, but makes a *single* call
      of the user function. The Hessian costs about ``d^2`` times a float
      evaluation.

Reverse mode (ADR-0069)
    :mod:`uncertis.numerics.autodiff.reverse` records the same programs on a
    tape and returns the gradient from one backward sweep, at a cost that
    does not grow with ``d``. Its variables subclass :class:`_TapeOperand`,
    so every :class:`admath` function accepts them as well; the value-and-
    gradient oracle that chooses between the modes is
    :class:`~uncertis.numerics.GradientEvaluator`.
"""

from __future__ import annotations

import itertools
import math
import operator
from collections.abc import Callable, Iterable, Sequence
from contextvars import ContextVar
from numbers import Real
from typing import cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.validation import require_finite_real
from uncertis.numerics.autodiff._kink_policy import kink_refusal, strict_kinks_active
from uncertis.numerics.special.polygamma import digamma as _float_digamma
from uncertis.numerics.special.polygamma import trigamma as _float_trigamma

_TWO_OVER_SQRT_PI = 2.0 / math.sqrt(math.pi)
_LOG_TWO = math.log(2.0)
_LOG_TEN = math.log(10.0)
# Orders of the seeds, increasing from call to call. A call that starts inside
# another one gets the larger order, which makes the outer variable a constant
# for it. The first order is left to duals built by hand.
_ORDERS = itertools.count(2)
# The orders of the differentiations that are running, the outermost call first.
_RUNNING: ContextVar[tuple[tuple[int, ...], ...]] = ContextVar("_RUNNING", default=())


class AutodiffUnsupportedError(TypeError):
    """A dual number reached code that cannot propagate derivatives.

    Raised by ``float(dual)`` (and therefore by every :mod:`math` function,
    ``math.fsum`` and float-only validators), by ``int``/``round``/``//``/``%``
    on a dual, and by derivatives this module does not provide. It subclasses
    ``TypeError`` so code that already treats type errors as "unsupported
    input" keeps working.

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """


@_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
def _unsupported(operation: str) -> AutodiffUnsupportedError:
    """Return the error raised when a dual meets a float-only operation.

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

    """
    return AutodiffUnsupportedError(
        f"{operation} on a Dual number would discard its derivative. The "
        "differentiated function must use arithmetic operators and the "
        "uncertis.numerics.admath functions instead of math.* or float(); "
        "callers with gradient='auto' fall back to finite differences."
    )


class _TapeOperand:
    """Base class of operands that evaluate the :class:`admath` functions.

    :class:`~uncertis.numerics.ReverseVariable` (reverse mode, ADR-0069)
    subclasses it. Every :class:`admath` function hands such an operand to
    its ``_admath`` method instead of calling :mod:`math` (which would call
    ``float`` and discard the derivative); comparisons and the ``is*``
    predicates read the innermost value through ``value``. Defining the hook
    here keeps this module free of imports from the reverse-mode module.

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3], [REF-BAYDIN-ETAL-2018,
        Section 3.2].

    """

    __slots__ = ()

    value: float | Dual

    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def _admath(self, name: str, arguments: tuple[object, ...]) -> float | Dual:
        """Evaluate ``admath.<name>(*arguments)``; subclasses override this.

        Raises:
            AutodiffUnsupportedError: Always, for the base class.

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

        """
        raise _unsupported(f"admath.{name}")


@_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
def _tape_owner(arguments: Iterable[object]) -> _TapeOperand | None:
    """Return the first tape operand among ``arguments`` (``None`` if absent).

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

    """
    for argument in arguments:
        if isinstance(argument, _TapeOperand):
            return argument
    return None


@_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
def _primal(value: object) -> object:
    """Return the innermost real value of a possibly nested dual or tape operand.

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

    """
    while isinstance(value, Dual | _TapeOperand):
        value = value.value
    return value


@_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
def _new(value: float | Dual, tangent: tuple[float | Dual, ...], order: int) -> Dual:
    """Build a dual without validation (internal fast path).

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

    """
    result: Dual = object.__new__(Dual)
    result.value = value
    result.tangent = tangent
    result.order = order
    return result


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Chapter 3",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived copy saved by hand.",
)
def _scaled(
    tangent: tuple[float | Dual, ...], factor: float | Dual
) -> tuple[float | Dual, ...]:
    """Return ``factor * tangent`` elementwise.

    References:
        [EQ-AD-DUAL-001], [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """
    return tuple([factor * entry for entry in tangent])


@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.pow",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def _real_pow(base: float | Dual, exponent: float | Dual) -> float | Dual:
    """Return ``base ** exponent``, using ``math.pow`` for two plain reals.

    ``math.pow`` raises ``ValueError`` for a negative base with a non-integer
    exponent where the ``**`` operator would silently return a complex number.

    References:
        [REF-PYTHON-MATH]. No equation is evaluated.

    """
    if isinstance(base, Dual) or isinstance(exponent, Dual):
        return base**exponent
    return math.pow(base, exponent)


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _is_real(value: object) -> bool:
    """Return whether ``value`` is a plain real number usable as a constant.

    References:
        [REF-PYTHON-DATAMODEL]. No equation is evaluated.

    """
    return isinstance(value, Real)


class Dual:
    """A (possibly nested) dual number ``value + tangent . eps``.

    ``order`` names the differentiation the tangent belongs to. A dual built
    outside of any has order 1 when ``value`` and the tangent entries are real
    numbers and ``k + 1`` when they are duals of order ``k`` (entries may also
    be plain reals, meaning a constant at that level). Every call of
    :func:`derivative` and its siblings has an order of its own, and a dual
    built while one call is running belongs to it. Instances are treated as
    immutable.

    Args:
        value: Real number or dual of order ``k``.
        tangent: Tangent entries (reals, or duals of the same order as
            ``value``); the length is the number of seeded directions.
        order: The order, normally ``x.order`` of the dual ``x`` that this one
            is computed from. It has to be above the orders of ``value`` and of
            the entries, which may then differ. Needed only inside a nested
            derivative and in threads that a differentiated function starts.

    Raises:
        TypeError: If an entry is neither real nor a dual of the right order.
        ValueError: If ``order`` is not above the orders of the parts.
        AutodiffUnsupportedError: If ``order`` is missing inside a nested
            derivative, where it cannot be told which call the dual belongs to.

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """

    __slots__ = ("order", "tangent", "value")

    value: float | Dual
    tangent: tuple[float | Dual, ...]
    order: int

    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.1",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def __init__(
        self,
        value: float | Dual,
        tangent: Iterable[float | Dual] = (),
        *,
        order: int | None = None,
    ) -> None:
        """Validate and store the value and tangent.

        References:
            [REF-GRIEWANK-WALTHER-2008, Section 3.1]. No equation is evaluated.

        """
        if isinstance(value, Dual):
            inner = value.order
        elif _is_real(value) and not isinstance(value, bool):
            inner = 0
            value = float(value)
        else:
            raise TypeError("Dual value must be a real number or a Dual")
        entries: list[float | Dual] = []
        for entry in tangent:
            if isinstance(entry, Dual):
                if order is not None:
                    inner = max(inner, entry.order)
                elif entry.order != inner:
                    raise TypeError("tangent duals must have the value's order")
                entries.append(entry)
            elif _is_real(entry) and not isinstance(entry, bool):
                entries.append(float(entry))
            else:
                raise TypeError("Dual tangent entries must be real numbers or Duals")
        self.value = value
        self.tangent = tuple(entries)
        if order is None:
            order = _order_of_running_call(inner)
        elif isinstance(order, bool) or not isinstance(order, int):
            raise TypeError("order must be an integer")
        elif order <= inner:
            raise ValueError("order must be above the orders of value and tangent")
        self.order = order

    # -- conversions that would lose the derivative ---------------------------

    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def __float__(self) -> float:
        """Refuse conversion to ``float`` (it would drop the tangent).

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

        """
        raise _unsupported("float() or a math.* function")

    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def __int__(self) -> int:
        """Refuse conversion to ``int``.

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

        """
        raise _unsupported("int()")

    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def __index__(self) -> int:
        """Refuse use as an index.

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

        """
        raise _unsupported("use as an integer index")

    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def __complex__(self) -> complex:
        """Refuse conversion to ``complex``.

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

        """
        raise _unsupported("complex()")

    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def __round__(self, ndigits: int | None = None) -> float:
        """Refuse rounding (piecewise constant, derivative discarded).

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

        """
        raise _unsupported("round()")

    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 2.4",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def __trunc__(self) -> int:
        """Refuse truncation.

        References:
            [REF-GRIEWANK-WALTHER-2008, Section 2.4]. No equation is evaluated.

        """
        raise _unsupported("math.trunc()")

    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def __floor__(self) -> int:
        """Refuse ``math.floor``.

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

        """
        raise _unsupported("math.floor()")

    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def __ceil__(self) -> int:
        """Refuse ``math.ceil``.

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

        """
        raise _unsupported("math.ceil()")

    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def __floordiv__(self, other: object) -> Dual:
        """Refuse floor division.

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

        """
        raise _unsupported("floor division")

    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def __rfloordiv__(self, other: object) -> Dual:
        """Refuse floor division.

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

        """
        raise _unsupported("floor division")

    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def __mod__(self, other: object) -> Dual:
        """Refuse the modulo operation.

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

        """
        raise _unsupported("the % operator")

    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def __rmod__(self, other: object) -> Dual:
        """Refuse the modulo operation.

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

        """
        raise _unsupported("the % operator")

    # -- representation and comparisons on the value --------------------------

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model: object.__repr__",
        review="locator_checked",
        relation="background",
        note="Python special-method protocol for this definition.",
    )
    def __repr__(self) -> str:
        """Return ``Dual(value, tangent)``.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return f"Dual({self.value!r}, {self.tangent!r})"

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model: object.__bool__",
        review="locator_checked",
        relation="background",
        note="Python special-method protocol for this definition.",
    )
    def __bool__(self) -> bool:
        """Return whether the innermost value is non-zero.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return bool(_primal(self))

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model: object.__hash__",
        review="locator_checked",
        relation="background",
        note="Python special-method protocol for this definition.",
    )
    def __hash__(self) -> int:
        """Hash the innermost value (consistent with value equality).

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return hash(_primal(self))

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model: object.__eq__",
        review="locator_checked",
        relation="background",
        note="Python special-method protocol for this definition.",
    )
    def __eq__(self, other: object) -> bool:
        """Compare innermost values (tangents are ignored).

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        if not (isinstance(other, Dual) or _is_real(other)):
            return NotImplemented
        return bool(_primal(self) == _primal(other))

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model: object.__ne__",
        review="locator_checked",
        relation="background",
        note="Python special-method protocol for this definition.",
    )
    def __ne__(self, other: object) -> bool:
        """Compare innermost values (tangents are ignored).

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        if not (isinstance(other, Dual) or _is_real(other)):
            return NotImplemented
        return bool(_primal(self) != _primal(other))

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model, Section 3.3.1: object.__lt__",
        review="locator_checked",
        relation="background",
    )
    def __lt__(self, other: float | Dual) -> bool:  # type: ignore[has-type, unused-ignore]
        """Compare innermost values.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return cast(bool, _primal(self) < _primal(other))  # type: ignore[operator]

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model, Section 3.3.1: object.__le__",
        review="locator_checked",
        relation="background",
    )
    def __le__(self, other: float | Dual) -> bool:  # type: ignore[has-type, unused-ignore]
        """Compare innermost values.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return cast(bool, _primal(self) <= _primal(other))  # type: ignore[operator]

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model, Section 3.3.1: object.__gt__",
        review="locator_checked",
        relation="background",
    )
    def __gt__(self, other: float | Dual) -> bool:
        """Compare innermost values.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return cast(bool, _primal(self) > _primal(other))  # type: ignore[operator]

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model, Section 3.3.1: object.__ge__",
        review="locator_checked",
        relation="background",
    )
    def __ge__(self, other: float | Dual) -> bool:
        """Compare innermost values.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return cast(bool, _primal(self) >= _primal(other))  # type: ignore[operator]

    # -- arithmetic ------------------------------------------------------------

    @_equation("EQ-AD-DUAL-001")
    def __pos__(self) -> Dual:
        """Return the dual unchanged.

        References:
            [EQ-AD-DUAL-001]. No new equation is introduced.

        """
        return self

    @_equation("EQ-AD-DUAL-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.1",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def __neg__(self) -> Dual:
        """Return ``-a - b eps``.

        References:
            [EQ-AD-DUAL-001], [REF-GRIEWANK-WALTHER-2008, Section 3.1].

        """
        return _new(-self.value, tuple([-t for t in self.tangent]), self.order)

    @_equation("EQ-AD-DUAL-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 14.1",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived copy saved by hand.",
    )
    def __abs__(self) -> Dual:
        """Return ``|a| + sign(a) b eps`` (derivative 0 at ``a = 0``).

        References:
            [EQ-AD-DUAL-001], [REF-GRIEWANK-WALTHER-2008, Section 14.1].

        """
        primal = _primal(self)
        if primal > 0.0:  # type: ignore[operator]
            return self
        if primal < 0.0:  # type: ignore[operator]
            return -self
        if primal == 0.0 and strict_kinks_active():
            raise kink_refusal("abs", primal)
        zero = tuple([0.0 * t for t in self.tangent])
        magnitude = cast("float | Dual", abs(self.value))
        return _new(magnitude, zero, self.order)

    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def _constant_side(self, other: object) -> bool:
        """Return whether ``other`` is a constant relative to this dual.

        Unsupported operand types return ``False`` so that the caller can
        return ``NotImplemented``.

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

        """
        if isinstance(other, Dual):
            return other.order < self.order
        return _is_real(other)

    @_equation("EQ-AD-DUAL-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.1",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def __add__(self, other: float | Dual) -> Dual:
        """Return ``(a + c) + (b + d) eps``.

        References:
            [EQ-AD-DUAL-001], [REF-GRIEWANK-WALTHER-2008, Section 3.1].

        """
        if isinstance(other, Dual) and other.order == self.order:
            if len(other.tangent) != len(self.tangent):
                raise ValueError("Dual tangents have different lengths")
            return _new(
                self.value + other.value,
                tuple(map(operator.add, self.tangent, other.tangent)),
                self.order,
            )
        if self._constant_side(other):
            return _new(self.value + other, self.tangent, self.order)
        if isinstance(other, Dual):
            return other.__radd__(self)
        return NotImplemented

    @_equation("EQ-AD-DUAL-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.1",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def __radd__(self, other: float | Dual) -> Dual:
        """Return ``c + (a + b eps)`` for a constant ``c``.

        References:
            [EQ-AD-DUAL-001], [REF-GRIEWANK-WALTHER-2008, Section 3.1].

        """
        if self._constant_side(other):
            return _new(other + self.value, self.tangent, self.order)
        return NotImplemented

    @_equation("EQ-AD-DUAL-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.1",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def __sub__(self, other: float | Dual) -> Dual:
        """Return ``(a - c) + (b - d) eps``.

        References:
            [EQ-AD-DUAL-001], [REF-GRIEWANK-WALTHER-2008, Section 3.1].

        """
        if isinstance(other, Dual) and other.order == self.order:
            if len(other.tangent) != len(self.tangent):
                raise ValueError("Dual tangents have different lengths")
            return _new(
                self.value - other.value,
                tuple(map(operator.sub, self.tangent, other.tangent)),
                self.order,
            )
        if self._constant_side(other):
            return _new(self.value - other, self.tangent, self.order)
        if isinstance(other, Dual):
            return other.__rsub__(self)
        return NotImplemented

    @_equation("EQ-AD-DUAL-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.1",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def __rsub__(self, other: float | Dual) -> Dual:
        """Return ``c - (a + b eps)`` for a constant ``c``.

        References:
            [EQ-AD-DUAL-001], [REF-GRIEWANK-WALTHER-2008, Section 3.1].

        """
        if self._constant_side(other):
            return _new(
                other - self.value, tuple([-t for t in self.tangent]), self.order
            )
        return NotImplemented

    @_equation("EQ-AD-DUAL-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.1",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def __mul__(self, other: float | Dual) -> Dual:
        """Return ``a c + (b c + a d) eps``.

        References:
            [EQ-AD-DUAL-001], [REF-GRIEWANK-WALTHER-2008, Section 3.1].

        """
        if isinstance(other, Dual) and other.order == self.order:
            if len(other.tangent) != len(self.tangent):
                raise ValueError("Dual tangents have different lengths")
            a, c = self.value, other.value
            return _new(
                a * c,
                tuple(
                    [
                        b * c + a * d
                        for b, d in zip(self.tangent, other.tangent, strict=True)
                    ]
                ),
                self.order,
            )
        if self._constant_side(other):
            return _new(self.value * other, _scaled(self.tangent, other), self.order)
        if isinstance(other, Dual):
            return other.__rmul__(self)
        return NotImplemented

    @_equation("EQ-AD-DUAL-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.1",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def __rmul__(self, other: float | Dual) -> Dual:
        """Return ``c (a + b eps)`` for a constant ``c``.

        References:
            [EQ-AD-DUAL-001], [REF-GRIEWANK-WALTHER-2008, Section 3.1].

        """
        if self._constant_side(other):
            return _new(other * self.value, _scaled(self.tangent, other), self.order)
        return NotImplemented

    @_equation("EQ-AD-DUAL-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.1",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def __truediv__(self, other: float | Dual) -> Dual:
        """Return ``a / c + (b - (a / c) d) / c eps``.

        References:
            [EQ-AD-DUAL-001], [REF-GRIEWANK-WALTHER-2008, Section 3.1].

        """
        if isinstance(other, Dual) and other.order == self.order:
            if len(other.tangent) != len(self.tangent):
                raise ValueError("Dual tangents have different lengths")
            c = other.value
            quotient = self.value / c
            return _new(
                quotient,
                tuple(
                    [
                        (b - quotient * d) / c
                        for b, d in zip(self.tangent, other.tangent, strict=True)
                    ]
                ),
                self.order,
            )
        if self._constant_side(other):
            return _new(
                self.value / other,
                tuple([t / other for t in self.tangent]),
                self.order,
            )
        if isinstance(other, Dual):
            return other.__rtruediv__(self)
        return NotImplemented

    @_equation("EQ-AD-DUAL-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.1",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def __rtruediv__(self, other: float | Dual) -> Dual:
        """Return ``c / a - (c / a^2) b eps`` for a constant ``c``.

        References:
            [EQ-AD-DUAL-001], [REF-GRIEWANK-WALTHER-2008, Section 3.1].

        """
        if self._constant_side(other):
            quotient = other / self.value
            slope = -quotient / self.value
            return _new(quotient, _scaled(self.tangent, slope), self.order)
        return NotImplemented

    @_equation("EQ-AD-DUAL-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.1",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def __pow__(self, other: float | Dual) -> Dual:
        """Return ``a^c`` with the power rule, or ``exp(c log a)`` for a dual ``c``.

        A constant exponent uses ``c a^(c-1) b`` (valid for negative ``a`` and
        integer ``c``); a dual exponent of the same order needs ``a > 0``.

        References:
            [EQ-AD-DUAL-001], [REF-GRIEWANK-WALTHER-2008, Section 3.1].

        """
        if isinstance(other, Dual) and other.order == self.order:
            if len(other.tangent) != len(self.tangent):
                raise ValueError("Dual tangents have different lengths")
            a, c = self.value, other.value
            power = _real_pow(a, c)
            log_a = _log(a)
            ratio = c / a
            return _new(
                power,
                tuple(
                    [
                        power * (d * log_a + ratio * b)
                        for b, d in zip(self.tangent, other.tangent, strict=True)
                    ]
                ),
                self.order,
            )
        if self._constant_side(other):
            if _primal(other) == 0.0:
                zero = tuple([0.0 * t for t in self.tangent])
                return _new(_real_pow(self.value, 0.0), zero, self.order)
            slope = other * _real_pow(self.value, other - 1.0)
            power = _real_pow(self.value, other)
            return _new(power, _scaled(self.tangent, slope), self.order)
        if isinstance(other, Dual):
            return other.__rpow__(self)
        return NotImplemented

    @_equation("EQ-AD-DUAL-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.1",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def __rpow__(self, other: float | Dual) -> Dual:
        """Return ``c^(a + b eps) = c^a + c^a log(c) b eps`` for a constant ``c``.

        ``c = 0`` gives ``0`` with derivative ``0`` (for ``a > 0``).

        References:
            [EQ-AD-DUAL-001], [REF-GRIEWANK-WALTHER-2008, Section 3.1].

        """
        if self._constant_side(other):
            power = _real_pow(other, self.value)
            if _primal(other) == 0.0:
                zero = tuple([0.0 * t for t in self.tangent])
                return _new(power, zero, self.order)
            return _new(power, _scaled(self.tangent, power * _log(other)), self.order)
        return NotImplemented


# ---------------------------------------------------------------------------
# Elementary functions on floats and duals
# ---------------------------------------------------------------------------


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.1",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived copy saved by hand. Earlier locator: Chapter 3.",
)
def _unary(
    x: Dual,
    function: Callable[[float | Dual], float | Dual],
    derivative: Callable[[float | Dual], float | Dual],
) -> Dual:
    """Apply ``f`` to a dual by the chain rule ``f(a) + f'(a) b eps``.

    References:
        [EQ-AD-DUAL-001], [REF-GRIEWANK-WALTHER-2008, Section 3.1].

    """
    return _new(function(x.value), _scaled(x.tangent, derivative(x.value)), x.order)


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.1",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived copy saved by hand. Earlier locator: Chapter 3.",
)
def _exp(x: float | Dual) -> float | Dual:
    """Return ``exp(x)``; the derivative is the value itself.

    References:
        [EQ-AD-DUAL-001], [REF-GRIEWANK-WALTHER-2008, Section 3.1].

    """
    if isinstance(x, Dual):
        value = _exp(x.value)
        return _new(value, _scaled(x.tangent, value), x.order)
    if isinstance(x, _TapeOperand):
        return x._admath("exp", (x,))
    return math.exp(x)


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.expm1",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def _expm1(x: float | Dual) -> float | Dual:
    """Return ``exp(x) - 1`` accurately; derivative ``exp(x)``.

    References:
        [EQ-AD-DUAL-001], [REF-PYTHON-MATH].

    """
    if isinstance(x, Dual):
        return _unary(x, _expm1, _exp)
    if isinstance(x, _TapeOperand):
        return x._admath("expm1", (x,))
    return math.expm1(x)


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.log",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def _log(x: float | Dual, base: float | Dual | None = None) -> float | Dual:
    """Return ``log(x)`` (natural, or to ``base``); derivative ``1/x``.

    References:
        [EQ-AD-DUAL-001], [REF-PYTHON-MATH].

    """
    if base is not None:
        return _log(x) / _log(base)
    if isinstance(x, Dual):
        return _unary(x, _log, lambda v: 1.0 / v)
    if isinstance(x, _TapeOperand):
        return x._admath("log", (x,))
    return math.log(x)


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.log1p",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def _log1p(x: float | Dual) -> float | Dual:
    """Return ``log(1 + x)`` accurately; derivative ``1/(1 + x)``.

    References:
        [EQ-AD-DUAL-001], [REF-PYTHON-MATH].

    """
    if isinstance(x, Dual):
        return _unary(x, _log1p, lambda v: 1.0 / (1.0 + v))
    if isinstance(x, _TapeOperand):
        return x._admath("log1p", (x,))
    return math.log1p(x)


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.log2",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def _log2(x: float | Dual) -> float | Dual:
    """Return ``log2(x)``; derivative ``1/(x log 2)``.

    References:
        [EQ-AD-DUAL-001], [REF-PYTHON-MATH].

    """
    if isinstance(x, Dual):
        return _unary(x, _log2, lambda v: 1.0 / (v * _LOG_TWO))
    if isinstance(x, _TapeOperand):
        return x._admath("log2", (x,))
    return math.log2(x)


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.log10",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def _log10(x: float | Dual) -> float | Dual:
    """Return ``log10(x)``; derivative ``1/(x log 10)``.

    References:
        [EQ-AD-DUAL-001], [REF-PYTHON-MATH].

    """
    if isinstance(x, Dual):
        return _unary(x, _log10, lambda v: 1.0 / (v * _LOG_TEN))
    if isinstance(x, _TapeOperand):
        return x._admath("log10", (x,))
    return math.log10(x)


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.sqrt",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def _sqrt(x: float | Dual) -> float | Dual:
    """Return ``sqrt(x)``; derivative ``1/(2 sqrt(x))`` (raises at 0).

    References:
        [EQ-AD-DUAL-001], [REF-PYTHON-MATH].

    """
    if isinstance(x, Dual):
        root = _sqrt(x.value)
        return _new(root, _scaled(x.tangent, 0.5 / root), x.order)
    if isinstance(x, _TapeOperand):
        return x._admath("sqrt", (x,))
    return math.sqrt(x)


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.sin",
    review="locator_checked",
    relation="background",
)
def _sin(x: float | Dual) -> float | Dual:
    """Return ``sin(x)``; derivative ``cos(x)``.

    References:
        [EQ-AD-DUAL-001], [REF-PYTHON-MATH].

    """
    if isinstance(x, Dual):
        return _unary(x, _sin, _cos)
    if isinstance(x, _TapeOperand):
        return x._admath("sin", (x,))
    return math.sin(x)


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.cos",
    review="locator_checked",
    relation="background",
)
def _cos(x: float | Dual) -> float | Dual:
    """Return ``cos(x)``; derivative ``-sin(x)``.

    References:
        [EQ-AD-DUAL-001], [REF-PYTHON-MATH].

    """
    if isinstance(x, Dual):
        return _unary(x, _cos, lambda v: -_sin(v))
    if isinstance(x, _TapeOperand):
        return x._admath("cos", (x,))
    return math.cos(x)


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.tan",
    review="locator_checked",
    relation="background",
)
def _tan(x: float | Dual) -> float | Dual:
    """Return ``tan(x)``; derivative ``1 + tan(x)^2``.

    References:
        [EQ-AD-DUAL-001], [REF-PYTHON-MATH].

    """
    if isinstance(x, Dual):
        value = _tan(x.value)
        return _new(value, _scaled(x.tangent, 1.0 + value * value), x.order)
    if isinstance(x, _TapeOperand):
        return x._admath("tan", (x,))
    return math.tan(x)


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.asin",
    review="locator_checked",
    relation="background",
)
def _asin(x: float | Dual) -> float | Dual:
    """Return ``asin(x)``; derivative ``1/sqrt(1 - x^2)``.

    References:
        [EQ-AD-DUAL-001], [REF-PYTHON-MATH].

    """
    if isinstance(x, Dual):
        return _unary(x, _asin, lambda v: 1.0 / _sqrt(1.0 - v * v))
    if isinstance(x, _TapeOperand):
        return x._admath("asin", (x,))
    return math.asin(x)


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.acos",
    review="locator_checked",
    relation="background",
)
def _acos(x: float | Dual) -> float | Dual:
    """Return ``acos(x)``; derivative ``-1/sqrt(1 - x^2)``.

    References:
        [EQ-AD-DUAL-001], [REF-PYTHON-MATH].

    """
    if isinstance(x, Dual):
        return _unary(x, _acos, lambda v: -1.0 / _sqrt(1.0 - v * v))
    if isinstance(x, _TapeOperand):
        return x._admath("acos", (x,))
    return math.acos(x)


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.atan",
    review="locator_checked",
    relation="background",
)
def _atan(x: float | Dual) -> float | Dual:
    """Return ``atan(x)``; derivative ``1/(1 + x^2)``.

    References:
        [EQ-AD-DUAL-001], [REF-PYTHON-MATH].

    """
    if isinstance(x, Dual):
        return _unary(x, _atan, lambda v: 1.0 / (1.0 + v * v))
    if isinstance(x, _TapeOperand):
        return x._admath("atan", (x,))
    return math.atan(x)


@_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
def _order(value: object) -> int:
    """Return the dual order of a value (0 for a plain real).

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

    """
    return value.order if isinstance(value, Dual) else 0


@_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
def _split(
    value: float | Dual, order: int
) -> tuple[float | Dual, tuple[float | Dual, ...] | None]:
    """Return ``(value, tangent)`` at a given order (``None`` for a constant).

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

    """
    if isinstance(value, Dual) and value.order == order:
        return value.value, value.tangent
    return value, None


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.atan2",
    review="locator_checked",
    relation="background",
)
def _atan2_slopes(
    y: float | Dual, x: float | Dual
) -> tuple[float | Dual, float | Dual]:
    """Return ``(x / r^2, -y / r^2)``, the partials of ``atan2(y, x)``.

    The squared radius ``x^2 + y^2`` underflows below about ``1e-154`` and
    overflows above about ``1e154``. Inside ``(1e-280, 1e280)`` it is
    formed directly; outside, the quotients are ``(x / r) / r`` with
    ``r = hypot(x, y)``, which has no such limit.

    Raises:
        ZeroDivisionError: At the origin.

    References:
        [EQ-AD-DUAL-001], [REF-PYTHON-MATH].

    """
    squared = x * x + y * y
    if 1e-280 < abs(cast(float, _primal(squared))) < 1e280:
        return x / squared, -y / squared
    radius = _hypot(x, y)
    return (x / radius) / radius, (-y / radius) / radius


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.atan2",
    review="locator_checked",
    relation="background",
)
def _atan2(y: float | Dual, x: float | Dual) -> float | Dual:
    """Return ``atan2(y, x)``; gradient ``(x, -y) / (x^2 + y^2)``.

    References:
        [EQ-AD-DUAL-001], [REF-PYTHON-MATH].

    """
    owner = _tape_owner((y, x))
    if owner is not None:
        return owner._admath("atan2", (y, x))
    order = max(_order(y), _order(x))
    if order == 0:
        return math.atan2(cast(float, y), cast(float, x))
    y_value, y_tangent = _split(y, order)
    x_value, x_tangent = _split(x, order)
    value = _atan2(y_value, x_value)
    d_y, d_x = _atan2_slopes(y_value, x_value)
    template = y_tangent if y_tangent is not None else x_tangent
    assert template is not None
    tangent = [0.0 * t for t in template]
    if y_tangent is not None:
        tangent = [s + d_y * t for s, t in zip(tangent, y_tangent, strict=True)]
    if x_tangent is not None:
        tangent = [s + d_x * t for s, t in zip(tangent, x_tangent, strict=True)]
    return _new(value, tuple(tangent), order)


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.sinh",
    review="locator_checked",
    relation="background",
)
def _sinh(x: float | Dual) -> float | Dual:
    """Return ``sinh(x)``; derivative ``cosh(x)``.

    References:
        [EQ-AD-DUAL-001], [REF-PYTHON-MATH].

    """
    if isinstance(x, Dual):
        return _unary(x, _sinh, _cosh)
    if isinstance(x, _TapeOperand):
        return x._admath("sinh", (x,))
    return math.sinh(x)


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.cosh",
    review="locator_checked",
    relation="background",
)
def _cosh(x: float | Dual) -> float | Dual:
    """Return ``cosh(x)``; derivative ``sinh(x)``.

    References:
        [EQ-AD-DUAL-001], [REF-PYTHON-MATH].

    """
    if isinstance(x, Dual):
        return _unary(x, _cosh, _sinh)
    if isinstance(x, _TapeOperand):
        return x._admath("cosh", (x,))
    return math.cosh(x)


@_equation("EQ-AD-DUAL-001")
@_source("REF-PYTHON-MATH", where=None, relation="background")
def _sech_squared(x: float | Dual) -> float | Dual:
    """Return ``sech(x)^2 = 1 - tanh(x)^2`` without cancellation or overflow.

    For ``|x| > 1`` ``sech(x)^2 = 4 e / (1 + e)^2`` with ``e = exp(-2 |x|)``
    keeps full relative precision (``1 - tanh(x)^2`` loses all of it as
    ``tanh(x)`` approaches one); for ``|x| <= 1`` the difference loses less
    than two bits and is kept. Both work on duals, so higher derivatives
    are propagated.

    References:
        [EQ-AD-DUAL-001], [REF-PYTHON-MATH].

    """
    if abs(cast(float, _primal(x))) <= 1.0:
        value = _tanh(x)
        return 1.0 - value * value
    magnitude = x if x > 0 else -x
    e = _exp(-2.0 * magnitude)
    return 4.0 * e / ((1.0 + e) * (1.0 + e))


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.tanh",
    review="locator_checked",
    relation="background",
)
def _tanh(x: float | Dual) -> float | Dual:
    """Return ``tanh(x)``; derivative ``sech(x)^2``.

    References:
        [EQ-AD-DUAL-001], [REF-PYTHON-MATH].

    """
    if isinstance(x, Dual):
        value = _tanh(x.value)
        return _new(value, _scaled(x.tangent, _sech_squared(x.value)), x.order)
    if isinstance(x, _TapeOperand):
        return x._admath("tanh", (x,))
    return math.tanh(x)


@_equation("EQ-AD-DUAL-001")
@_source("REF-NIST-DLMF", where="Section 7.10", relation="background")
def _erf(x: float | Dual) -> float | Dual:
    """Return ``erf(x)``; derivative ``2 exp(-x^2) / sqrt(pi)``.

    References:
        [EQ-AD-DUAL-001], [REF-NIST-DLMF, Section 7.10].

    """
    if isinstance(x, Dual):
        return _unary(x, _erf, lambda v: _TWO_OVER_SQRT_PI * _exp(-v * v))
    if isinstance(x, _TapeOperand):
        return x._admath("erf", (x,))
    return math.erf(x)


@_equation("EQ-AD-DUAL-001")
@_source("REF-NIST-DLMF", where="Section 7.10", relation="background")
def _erfc(x: float | Dual) -> float | Dual:
    """Return ``erfc(x)``; derivative ``-2 exp(-x^2) / sqrt(pi)``.

    References:
        [EQ-AD-DUAL-001], [REF-NIST-DLMF, Section 7.10].

    """
    if isinstance(x, Dual):
        return _unary(x, _erfc, lambda v: -_TWO_OVER_SQRT_PI * _exp(-v * v))
    if isinstance(x, _TapeOperand):
        return x._admath("erfc", (x,))
    return math.erfc(x)


@_equation("EQ-AD-DUAL-001")
@_equation("EQ-NUM-DIGAMMA-001")
@_source(
    "REF-NIST-DLMF-GAMMA",
    where="DLMF 5.2.2",
    review="equation_read",
    relation="background",
    note="Derivative of log gamma on the positive real axis.",
)
def _lgamma(x: float | Dual) -> float | Dual:
    """Return ``log |Gamma(x)|``; derivative ``digamma(x)`` (needs ``x > 0``).

    References:
        [EQ-AD-DUAL-001], [EQ-NUM-DIGAMMA-001], [REF-NIST-DLMF-GAMMA, DLMF 5.2.2].

    """
    if isinstance(x, Dual):
        return _unary(x, _lgamma, _digamma)
    if isinstance(x, _TapeOperand):
        return x._admath("lgamma", (x,))
    return math.lgamma(x)


@_equation("EQ-AD-DUAL-001")
@_equation("EQ-NUM-DIGAMMA-001")
@_source(
    "REF-NIST-DLMF-GAMMA",
    where="DLMF 5.2.2 and Section 5.15",
    review="equation_read",
    relation="background",
    note="Digamma and its trigamma derivative.",
)
def _digamma(x: float | Dual) -> float | Dual:
    """Return ``psi(x)`` for ``x > 0``; derivative ``trigamma(x)``.

    References:
        [EQ-AD-DUAL-001], [EQ-NUM-DIGAMMA-001], [REF-NIST-DLMF-GAMMA, Section 5.15].

    """
    if isinstance(x, Dual):
        return _unary(x, _digamma, _trigamma)
    if isinstance(x, _TapeOperand):
        return x._admath("digamma", (x,))
    return _float_digamma(x)


@_equation("EQ-NUM-DIGAMMA-001")
@_source(
    "REF-NIST-DLMF-GAMMA",
    where="DLMF Section 5.15 and 5.15.1",
    review="equation_read",
    relation="background",
    note="Definition of trigamma.",
)
def _trigamma(x: float | Dual) -> float | Dual:
    """Return ``psi'(x)`` for ``x > 0`` (floats only; duals raise).

    Raises:
        AutodiffUnsupportedError: For a dual argument (a third derivative of
            ``lgamma`` would be required).

    References:
        [EQ-NUM-DIGAMMA-001], [REF-NIST-DLMF-GAMMA, Section 5.15].

    """
    if isinstance(x, Dual):
        raise AutodiffUnsupportedError(
            "trigamma of a Dual (third derivative of lgamma) is not implemented"
        )
    if isinstance(x, _TapeOperand):
        return x._admath("trigamma", (x,))
    return _float_trigamma(x)


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.hypot",
    review="locator_checked",
    relation="background",
)
def _hypot(*coordinates: float | Dual) -> float | Dual:
    """Return the Euclidean norm; gradient ``x_i / hypot`` (0 at the origin).

    References:
        [EQ-AD-DUAL-001], [REF-PYTHON-MATH].

    """
    owner = _tape_owner(coordinates)
    if owner is not None:
        return owner._admath("hypot", coordinates)
    order = max((_order(c) for c in coordinates), default=0)
    if order == 0:
        return math.hypot(*cast(tuple[float, ...], coordinates))
    parts = [_split(c, order) for c in coordinates]
    value = _hypot(*(v for v, _ in parts))
    template = next(t for _, t in parts if t is not None)
    tangent: list[float | Dual] = [0.0 * t for t in template]
    if _primal(value) == 0.0:
        if strict_kinks_active():
            raise kink_refusal("hypot", _primal(value))
    else:
        for coordinate_value, coordinate_tangent in parts:
            if coordinate_tangent is None:
                continue
            factor = coordinate_value / value
            tangent = [
                s + factor * t for s, t in zip(tangent, coordinate_tangent, strict=True)
            ]
    return _new(value, tuple(tangent), order)


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.fsum",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def _fsum(values: Iterable[float | Dual]) -> float | Dual:
    """Return an accurately rounded sum; duals are summed level by level.

    The values (and each tangent component) of the top-order duals are summed
    with ``math.fsum`` recursively; lower-order entries count as constants.

    References:
        [EQ-AD-DUAL-001], [REF-PYTHON-MATH].

    """
    items = list(values)
    owner = _tape_owner(items)
    if owner is not None:
        return owner._admath("fsum", tuple(items))
    order = max((_order(v) for v in items), default=0)
    if order == 0:
        return math.fsum(cast(list[float], items))
    parts = [_split(v, order) for v in items]
    tangents = [t for _, t in parts if t is not None]
    length = len(tangents[0])
    if any(len(t) != length for t in tangents):
        raise ValueError("Dual tangents have different lengths")
    value = _fsum(v for v, _ in parts)
    tangent = tuple(_fsum(t[i] for t in tangents) for i in range(length))
    return _new(value, tangent, order)


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.pow",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def _pow(x: float | Dual, y: float | Dual) -> float | Dual:
    """Return ``x ** y`` (``math.pow`` for plain floats).

    References:
        [EQ-AD-DUAL-001], [REF-PYTHON-MATH].

    """
    if isinstance(x, Dual | _TapeOperand) or isinstance(y, Dual | _TapeOperand):
        return x**y
    return math.pow(x, y)


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.fabs",
    review="locator_checked",
    relation="background",
)
def _fabs(x: float | Dual) -> float | Dual:
    """Return ``|x|`` (derivative ``sign(x)``, 0 at 0).

    References:
        [EQ-AD-DUAL-001], [REF-PYTHON-MATH].

    """
    if isinstance(x, Dual | _TapeOperand):
        return abs(x)
    return math.fabs(x)


@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.isfinite",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def _isfinite(x: float | Dual) -> bool:
    """Return whether the innermost value is finite.

    References:
        [REF-PYTHON-MATH]. No equation is evaluated.

    """
    return math.isfinite(cast(float, _primal(x)))


@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.isnan",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def _isnan(x: float | Dual) -> bool:
    """Return whether the innermost value is NaN.

    References:
        [REF-PYTHON-MATH]. No equation is evaluated.

    """
    return math.isnan(cast(float, _primal(x)))


@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.isinf",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def _isinf(x: float | Dual) -> bool:
    """Return whether the innermost value is infinite.

    References:
        [REF-PYTHON-MATH]. No equation is evaluated.

    """
    return math.isinf(cast(float, _primal(x)))


class admath:
    """Drop-in replacements for :mod:`math` that also accept :class:`Dual`.

    ``admath.f(x)`` returns ``math.f(x)`` for a plain float and the dual
    ``f(a) + f'(a) b eps`` for a dual, so a log-density written with
    ``admath`` instead of ``math`` is differentiated exactly by
    :func:`gradient` and :func:`hessian`. Available: ``exp``, ``expm1``,
    ``log`` (optional base), ``log1p``, ``log2``, ``log10``, ``sqrt``,
    ``pow``, ``sin``, ``cos``, ``tan``, ``asin``, ``acos``, ``atan``,
    ``atan2``, ``sinh``, ``cosh``, ``tanh``, ``erf``, ``erfc``, ``lgamma``,
    ``digamma``, ``trigamma`` (floats only), ``hypot``, ``fabs``, ``fsum``,
    ``isfinite``, ``isnan``, ``isinf`` and the constants ``pi``, ``e``,
    ``tau``, ``inf``, ``nan``. The class is a namespace and is never
    instantiated.

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3], [REF-PYTHON-MATH].

    """

    pi = math.pi
    e = math.e
    tau = math.tau
    inf = math.inf
    nan = math.nan
    exp = staticmethod(_exp)
    expm1 = staticmethod(_expm1)
    log = staticmethod(_log)
    log1p = staticmethod(_log1p)
    log2 = staticmethod(_log2)
    log10 = staticmethod(_log10)
    sqrt = staticmethod(_sqrt)
    pow = staticmethod(_pow)
    sin = staticmethod(_sin)
    cos = staticmethod(_cos)
    tan = staticmethod(_tan)
    asin = staticmethod(_asin)
    acos = staticmethod(_acos)
    atan = staticmethod(_atan)
    atan2 = staticmethod(_atan2)
    sinh = staticmethod(_sinh)
    cosh = staticmethod(_cosh)
    tanh = staticmethod(_tanh)
    erf = staticmethod(_erf)
    erfc = staticmethod(_erfc)
    lgamma = staticmethod(_lgamma)
    digamma = staticmethod(_digamma)
    trigamma = staticmethod(_trigamma)
    hypot = staticmethod(_hypot)
    fabs = staticmethod(_fabs)
    fsum = staticmethod(_fsum)
    isfinite = staticmethod(_isfinite)
    isnan = staticmethod(_isnan)
    isinf = staticmethod(_isinf)

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model, Section 3.3.1: object.__init__",
        review="locator_checked",
        relation="background",
    )
    def __init__(self) -> None:
        """Refuse instantiation; use the class attributes directly.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        raise TypeError("admath is a namespace; call admath.exp(...) directly")


# ---------------------------------------------------------------------------
# Derivative drivers
# ---------------------------------------------------------------------------


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _coordinate(value: object, name: str) -> float:
    """Validate one finite coordinate; a dual of an enclosing call is kept.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if isinstance(value, Dual):
        require_finite_real(cast(float, _primal(value)), name=name)
        return cast(float, value)
    return require_finite_real(cast(float, value), name=name)


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _point(x: Sequence[float], name: str = "x") -> tuple[float, ...]:
    """Validate a non-empty finite evaluation point.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if isinstance(x, str | bytes) or not isinstance(x, Sequence):
        raise TypeError(f"{name} must be a sequence of real numbers")
    point = tuple(_coordinate(v, f"{name}[{i}]") for i, v in enumerate(x))
    if not point:
        raise ValueError(f"{name} must be non-empty")
    return point


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.1",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived copy saved by hand.",
)
def _seeds(point: tuple[float, ...]) -> tuple[Dual, ...]:
    """Return the seeds ``x_i + e_i eps`` of a new differentiation.

    They share an ``order`` above that of every seed made before.

    References:
        [EQ-AD-DUAL-001], [REF-GRIEWANK-WALTHER-2008, Section 3.1].

    """
    zeros = [0.0] * len(point)
    units = []
    for i in range(len(point)):
        zeros[i] = 1.0
        units.append(tuple(zeros))
        zeros[i] = 0.0
    return _directional_seeds(point, units)


class _differentiation:
    """Mark the seeds of ``orders`` as those of the running call.

    Duals that the differentiated function builds itself are given one of
    them. A class, because entering a generator costs more than a short
    function that is differentiated.

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

    """

    __slots__ = ("_orders", "_token")

    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def __init__(self, *orders: int) -> None:
        """Store the orders.

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

        """
        self._orders = orders

    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def __enter__(self) -> None:
        """Add the call to the running ones.

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

        """
        self._token = _RUNNING.set((*_RUNNING.get(), self._orders))

    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def __exit__(self, *_: object) -> None:
        """Remove it again, also after an exception.

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

        """
        _RUNNING.reset(self._token)


@_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
def _order_of_running_call(inner: int) -> int:
    """Return the order of a dual whose parts have order ``inner``.

    It is the next order above ``inner`` among those of the running call. With
    several calls that qualify the choice is the caller's.

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

    """
    running = _RUNNING.get()
    if not running:
        return inner + 1
    above = [
        min(k for k in orders if k > inner)
        for orders in running
        if max(orders) > inner
    ]
    if len(above) > 1:
        raise AutodiffUnsupportedError(
            "a Dual built inside nested derivatives needs its level: pass "
            "order=x.order with the Dual x that it is computed from"
        )
    return above[0] if above else next(_ORDERS)


@_equation("EQ-AD-DUAL-001")
@_source("REF-GRIEWANK-WALTHER-2008", where="Section 3.1", relation="background")
def _directional_seeds(
    point: Sequence[float], tangents: Sequence[Sequence[float]]
) -> tuple[Dual, ...]:
    """Return the seeds ``x_i + t_i eps`` of a new differentiation.

    References:
        [EQ-AD-DUAL-001], [REF-GRIEWANK-WALTHER-2008, Section 3.1].

    """
    order = next(_ORDERS)
    return tuple(
        _new(value, tuple(tangent), order)
        for value, tangent in zip(point, tangents, strict=True)
    )


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def _row_at(value: object, row: tuple[float, ...]) -> tuple[float, ...]:
    """Return a row of derivatives, or NaN where the value itself is not finite.

    A function that fails often returns NaN or an infinite number, which depends on no
    input. Derivatives of zero would show a stationary point there.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No equation is evaluated.

    """
    if isinstance(value, float) and not math.isfinite(value):
        return (math.nan,) * len(row)
    return row


@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.1",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived copy saved by hand.",
)
def _first_order(
    output: object, size: int, order: int
) -> tuple[float, tuple[float, ...]]:
    """Read value and gradient from the output of an evaluation at ``order``.

    A dual of lower order belongs to an enclosing differentiation: it is the
    value, and the gradient at this order is zero.

    Raises:
        TypeError: If the output is neither real nor a dual of at most ``order``.
        ValueError: If the tangent length differs from the dimension.

    References:
        [REF-GRIEWANK-WALTHER-2008, Section 3.1]. No equation is evaluated.

    """
    if isinstance(output, Dual):
        # Order one is never that of an enclosing call: such a dual was built
        # by hand where the running call was not known.
        if output.order > order or output.order == 1 != order:
            raise TypeError("function returned a Dual of unexpected order")
        if output.order < order:
            return cast(float, output), (0.0,) * size
        if len(output.tangent) != size:
            raise ValueError("function returned a Dual with a wrong tangent length")
        value = cast(float, output.value)
        return value, _row_at(value, cast(tuple[float, ...], output.tangent))
    if _is_real(output) and not isinstance(output, bool):
        value = float(cast(float, output))
        return value, _row_at(value, (0.0,) * size)
    raise TypeError(
        f"function must return a real number or a Dual, got {type(output).__name__}"
    )


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.1, Table 3.4 and p. 36",
    review="equation_read",
    relation="background",
    note=(
        "Gives evaluation of primal values and vector tangents together, using "
        "coordinates as gradient seeds."
    ),
)
@_scientific_method(
    "uncertis.value_and_gradient", operation="numerics.autodiff.exact_partials"
)
def value_and_gradient(
    function: Callable[[tuple[Dual, ...]], float | Dual], x: Sequence[float]
) -> tuple[float, tuple[float, ...]]:
    """Return ``f(x)`` and ``grad f(x)`` from one vector-tangent evaluation.

    ``f`` is called once with the seeds ``x_i + e_i eps``; the value of the
    result is ``f(x)`` and its tangent is the gradient, exact up to rounding.

    Args:
        function: Scalar function of a tuple of numbers written with
            arithmetic operators and :class:`admath`.
        x: Finite evaluation point.

    Returns:
        ``(f(x), grad f(x))``. A real (non-dual) result means ``f`` does not
        depend on ``x``; its gradient is zero.

    Raises:
        AutodiffUnsupportedError: If ``f`` converts a dual to ``float`` (for
            example through ``math.exp``).
        TypeError: If ``f`` returns something other than a number or a dual.

    Equation:
        [EQ-AD-DUAL-001].

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """
    point = _point(x)
    seeds = _seeds(point)
    with _differentiation(seeds[0].order):
        output = function(seeds)
    return _first_order(output, len(point), seeds[0].order)


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.1, Table 3.4 and pp. 35-37",
    review="equation_read",
    relation="background",
    note=(
        "Gives tangent propagation with coordinate seeds for the scalar-output "
        "gradient."
    ),
)
@_scientific_method("uncertis.gradient", operation="numerics.autodiff.exact_partials")
def gradient(
    function: Callable[[tuple[Dual, ...]], float | Dual], x: Sequence[float]
) -> tuple[float, ...]:
    """Return the exact gradient of a scalar function by forward mode.

    Args:
        function: Scalar function written with operators and :class:`admath`.
        x: Finite evaluation point.

    Returns:
        ``grad f(x)``.

    Raises:
        AutodiffUnsupportedError: If ``f`` does not support duals.

    Equation:
        [EQ-AD-DUAL-001].

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """
    return value_and_gradient(function, x)[1]


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.1, Table 3.4, p. 35",
    review="equation_read",
    relation="background",
    note=(
        "Propagates a scalar unit tangent through the statements to obtain the "
        "derivative."
    ),
)
@_scientific_method(
    "uncertis.derivative", operation="numerics.autodiff.univariate_sensitivity"
)
def derivative(function: Callable[[Dual], float | Dual], x: float) -> float:
    """Return ``f'(x)`` of a scalar function of one variable.

    Args:
        function: Function of one number.
        x: Finite evaluation point.

    Returns:
        Exact derivative up to rounding. When the call is made inside a
        function that is being differentiated and the result depends on that
        function's variable, it is a :class:`Dual` of the enclosing call.

    Raises:
        AutodiffUnsupportedError: If ``f`` does not support duals.

    Equation:
        [EQ-AD-DUAL-001].

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """
    (seed,) = _seeds((_coordinate(x, "x"),))
    with _differentiation(seed.order):
        output = function(seed)
    return _first_order(output, 1, seed.order)[1][0]


@_equation("EQ-AD-DUAL-001")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.1, Table 3.4 and pp. 35-37",
    review="equation_read",
    relation="background",
    note=(
        "Gives vector forward propagation with coordinate seeds to obtain the "
        "Jacobian columns."
    ),
)
@_scientific_method("uncertis.jacobian", operation="numerics.autodiff.vector_partials")
def jacobian(
    function: Callable[[tuple[Dual, ...]], Sequence[float | Dual]], x: Sequence[float]
) -> tuple[tuple[float, ...], ...]:
    """Return the Jacobian ``J_ij = d f_i / d x_j`` of a vector function.

    One vector-tangent evaluation gives every row.

    Args:
        function: Function returning a sequence of numbers or duals.
        x: Finite evaluation point.

    Returns:
        ``m x d`` Jacobian as a tuple of rows.

    Raises:
        AutodiffUnsupportedError: If ``f`` does not support duals.
        TypeError: If the output is not a sequence.

    Equation:
        [EQ-AD-DUAL-001].

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """
    point = _point(x)
    seeds = _seeds(point)
    with _differentiation(seeds[0].order):
        outputs = function(seeds)
    if isinstance(outputs, str | bytes) or not isinstance(outputs, Sequence):
        raise TypeError("function must return a sequence")
    return tuple(_first_order(item, len(point), seeds[0].order)[1] for item in outputs)


@_equation("EQ-AD-HESSIAN-001")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 13.1",
    review="locator_checked",
    relation="background",
    note=(
        "Locator read in the archived copy saved by hand. Earlier locator: Chapter 13."
    ),
)
def _second_order_seeds(point: tuple[float, ...]) -> tuple[Dual, ...]:
    """Return seeds ``(x_i + e_i eps1) + (e_i + 0 eps1) eps2`` for Hessians.

    References:
        [EQ-AD-HESSIAN-001], [REF-GRIEWANK-WALTHER-2008, Section 13.1].

    """
    size = len(point)
    zeros = (0.0,) * size
    values = _seeds(point)
    inner = values[0].order
    return _directional_seeds(
        cast("Sequence[float]", values),
        cast(
            "Sequence[Sequence[float]]",
            [
                tuple(_new(1.0 if j == i else 0.0, zeros, inner) for j in range(size))
                for i in range(size)
            ],
        ),
    )


@_equation("EQ-AD-HESSIAN-001")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.1, Table 3.4",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the forward tangent building block. Packaging the primal, "
        "gradient and nested-dual Hessian together is local."
    ),
)
@_scientific_method(
    "uncertis.value_gradient_and_hessian",
    operation="numerics.autodiff.value_gradient_hessian",
)
def value_gradient_and_hessian(
    function: Callable[[tuple[Dual, ...]], float | Dual], x: Sequence[float]
) -> tuple[float, tuple[float, ...], tuple[tuple[float, ...], ...]]:
    """Return ``f(x)``, its gradient and its Hessian by nested forward mode.

    ``f`` is evaluated once on second-order duals; the outer tangent of the
    result holds ``d f / d x_j`` as first-order duals whose tangents are the
    Hessian columns. The returned Hessian is symmetrized,
    ``(H + H') / 2``, which only removes rounding asymmetry.

    Args:
        function: Scalar function written with operators and :class:`admath`
            (twice differentiable at ``x``).
        x: Finite evaluation point.

    Returns:
        ``(f(x), grad f(x), Hessian)``.

    Raises:
        AutodiffUnsupportedError: If ``f`` does not support duals or needs a
            derivative this module lacks (``trigamma`` of a dual).
        TypeError: If ``f`` returns an unexpected object.

    Equation:
        [EQ-AD-HESSIAN-001].

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapters 3 and 13].

    """
    point = _point(x)
    size = len(point)
    seeds = _second_order_seeds(point)
    outer, inner = seeds[0].order, cast(Dual, seeds[0].value).order
    with _differentiation(inner, outer):
        output = function(seeds)
    zero_row = (0.0,) * size
    if not isinstance(output, Dual) or output.order < inner:
        value, row = _first_order(output, size, inner)
        return value, row, tuple(row for _ in range(size))
    if output.order != outer or len(output.tangent) != size:
        raise TypeError("function returned a Dual of unexpected shape")
    value, grad = _first_order(output.value, size, inner)
    columns: list[tuple[float, ...]] = []
    for entry in output.tangent:
        if isinstance(entry, Dual) and entry.order == inner:
            columns.append(cast(tuple[float, ...], entry.tangent))
        else:
            columns.append(zero_row)
    hessian_matrix = tuple(
        tuple(0.5 * (columns[j][i] + columns[i][j]) for j in range(size))
        for i in range(size)
    )
    return value, grad, tuple(_row_at(value, row) for row in hessian_matrix)


@_equation("EQ-AD-HESSIAN-001")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.1, Table 3.4",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the tangent recursion used at each level of forward "
        "differentiation. The nested-dual Hessian representation is "
        "implementation-specific."
    ),
)
@_scientific_method(
    "uncertis.hessian", operation="numerics.autodiff.exact_second_partials"
)
def hessian(
    function: Callable[[tuple[Dual, ...]], float | Dual], x: Sequence[float]
) -> tuple[tuple[float, ...], ...]:
    """Return the exact Hessian of a scalar function (forward over forward).

    Args:
        function: Scalar function written with operators and :class:`admath`.
        x: Finite evaluation point.

    Returns:
        Symmetric ``d x d`` Hessian.

    Raises:
        AutodiffUnsupportedError: If ``f`` does not support duals.

    Equation:
        [EQ-AD-HESSIAN-001].

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapters 3 and 13].

    """
    return value_gradient_and_hessian(function, x)[2]
