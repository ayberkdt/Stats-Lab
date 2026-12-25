"""Reverse-mode (adjoint) automatic differentiation on an operation tape.

Evaluating a function on :class:`ReverseVariable` inputs records every
elementary operation ``v_i = phi_i(v_j, j < i)`` on a tape together with its
local partial derivatives ``c_ij = d phi_i / d v_j``. One backward sweep over
the tape in reverse order then accumulates the adjoints
``vbar_j += vbar_i c_ij`` from ``ybar = 1`` ([EQ-AD-REVERSE-001]); the
adjoints of the inputs are the gradient. The derivatives are exact up to
floating-point rounding, and the work of the sweep is a small constant
multiple of the work of the recorded evaluation, independent of the number of
inputs (Griewank and Walther 2008, Chapters 3 and 4; Baydin et al. 2018,
Section 3.2). Forward mode (:mod:`uncertis.numerics.autodiff.forward`) costs about
``d`` times one evaluation for a gradient in ``R^d``; reverse mode is the
cheaper of the two once ``d`` is more than a few.

Drivers
    :func:`reverse_value_and_gradient`, :func:`reverse_gradient`,
    :func:`vector_jacobian_product` (seed ``ybar = w``, result ``w' J``) and
    :func:`reverse_jacobian` (one recording, one sweep per output).
    :func:`reverse_hessian`, :func:`reverse_value_gradient_and_hessian` and
    :func:`hessian_vector_product` differentiate the sweep itself by forward
    mode: the tape is recorded on first-order :class:`~uncertis.numerics.Dual`
    values, so each input adjoint is a dual whose tangent is a Hessian row
    (forward over reverse, [EQ-AD-FOR-001]).

Programs and errors
    The same programs as forward mode are supported: arithmetic operators,
    comparisons, ``abs`` and every :class:`~uncertis.numerics.admath`
    function. ``float(v)``, ``int``, ``round``, ``//``, ``%``, the
    :mod:`math` functions and float-only validators raise
    :class:`~uncertis.numerics.AutodiffUnsupportedError` (a ``TypeError``),
    so callers that offer a fallback can switch to finite differences.
    Points where the derivative is unbounded or undefined (``sqrt`` at 0,
    ``asin``/``acos`` at +-1, ``0 ** c`` with ``0 < c < 1``, ``atan2`` at the
    origin, a variable exponent of a non-positive base) raise
    :class:`NonDifferentiableError` (a ``ValueError``, which the samplers read
    as "outside the support"). Kinks with bounded one-sided derivatives use
    the forward-mode convention: derivative 0 at ``abs(0)`` and at
    ``hypot(0, ..., 0)`` (an element of the subdifferential); inside
    :func:`~uncertis.numerics.strict_kinks` those two raise
    :class:`NonDifferentiableError` instead (ADR-0343).

Implementation notes
    Nodes store parent *indices*, never references to other variables, and
    the backward sweep is a plain loop, so tapes of millions of operations
    neither reach the recursion limit nor build deep reference chains.
    Variables of different tapes cannot be combined (nested reverse mode is
    not supported), and a :class:`~uncertis.numerics.Dual` operand is
    rejected rather than treated as a constant.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from numbers import Real
from typing import cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.validation import require_finite_real
from uncertis.numerics.autodiff._kink_policy import (
    NonDifferentiableError as NonDifferentiableError,
)
from uncertis.numerics.autodiff._kink_policy import kink_refusal, strict_kinks_active
from uncertis.numerics.autodiff.forward import (
    _LOG_TEN,
    _LOG_TWO,
    _TWO_OVER_SQRT_PI,
    AutodiffUnsupportedError,
    Dual,
    _acos,
    _asin,
    _atan,
    _atan2,
    _atan2_slopes,
    _cos,
    _cosh,
    _differentiation,
    _digamma,
    _directional_seeds,
    _erf,
    _erfc,
    _exp,
    _expm1,
    _fsum,
    _hypot,
    _lgamma,
    _log,
    _log1p,
    _log2,
    _log10,
    _point,
    _primal,
    _real_pow,
    _row_at,
    _sech_squared,
    _seeds,
    _sin,
    _sinh,
    _sqrt,
    _tan,
    _tanh,
    _TapeOperand,
    _trigamma,
    _unsupported,
)

Scalar = float | Dual
_allocate = object.__new__
_ONE: tuple[Scalar, ...] = (1.0,)
_MINUS_ONE: tuple[Scalar, ...] = (-1.0,)
_ONE_ONE: tuple[Scalar, ...] = (1.0, 1.0)
_ONE_MINUS_ONE: tuple[Scalar, ...] = (1.0, -1.0)


@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Chapter 14",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived copy saved by hand.",
)
def _not_differentiable(operation: str, point: object) -> NonDifferentiableError:
    """Return the error for an operation without a bounded derivative.

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 14]. No equation is evaluated.

    """
    return NonDifferentiableError(
        f"{operation} is not differentiable at {_primal(point)!r} "
        "(unbounded or undefined derivative)"
    )


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _is_constant(value: object) -> bool:
    """Return whether ``value`` is a plain real number (a tape constant).

    References:
        [REF-PYTHON-DATAMODEL]. No equation is evaluated.

    """
    kind = value.__class__
    return kind is float or kind is int or isinstance(value, Real)


@_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
def _foreign(other: object) -> object:
    """Reject a dual operand; return ``NotImplemented`` for other types.

    Raises:
        AutodiffUnsupportedError: If ``other`` is a dual number.

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

    """
    if isinstance(other, Dual):
        raise AutodiffUnsupportedError(
            "a ReverseVariable cannot be combined with a Dual; use "
            "reverse_hessian or hessian_vector_product for second derivatives"
        )
    return NotImplemented


class _Tape:
    """Append-only record of operations: parent indices and local partials.

    Node ``i`` stores the indices of the nodes it was computed from and the
    partial derivatives ``c_ij`` with respect to each of them; inputs have no
    parents. Partials are floats, or first-order duals when the tape is
    recorded for forward-over-reverse second derivatives.

    References:
        [EQ-AD-REVERSE-001], [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """

    __slots__ = ("nodes",)

    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def __init__(self) -> None:
        """Create an empty tape.

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

        """
        self.nodes: list[tuple[tuple[int, ...], tuple[Scalar, ...]]] = []

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model: object.__len__",
        review="locator_checked",
        relation="background",
        note="Python special-method protocol for this definition.",
    )
    def __len__(self) -> int:
        """Return the number of recorded nodes.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return len(self.nodes)

    @_equation("EQ-AD-REVERSE-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.2, Eq. (3.12)",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def push(
        self,
        value: Scalar,
        parents: tuple[int, ...],
        partials: tuple[Scalar, ...],
    ) -> ReverseVariable:
        """Append one node and return the variable that refers to it.

        References:
            [EQ-AD-REVERSE-001], [REF-GRIEWANK-WALTHER-2008, Section 3.2, Eq. (3.12)].

        """
        nodes = self.nodes
        result: ReverseVariable = _allocate(ReverseVariable)
        result.value = value
        result.index = len(nodes)
        result.tape = self
        nodes.append((parents, partials))
        return result

    @_equation("EQ-AD-REVERSE-001")
    @_source("REF-BAYDIN-ETAL-2018", where="Section 3.2", relation="background")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.2, Eq. (3.12)",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def sweep(self, seeds: dict[int, Scalar]) -> list[Scalar]:
        """Run the backward sweep from the seeded adjoints.

        The loop visits nodes from the highest seeded index down to 0 and
        adds ``vbar_i c_ij`` to the adjoint of every parent ``j``; adjoints
        that are exactly the float zero are skipped. No recursion is used.

        Args:
            seeds: Initial adjoints by node index (``{output: 1.0}`` for a
                gradient, ``{y_k: w_k}`` for a vector-Jacobian product).

        Returns:
            Adjoints of nodes ``0..max(seeds)``.

        Equation:
            [EQ-AD-REVERSE-001].

        References:
            [REF-GRIEWANK-WALTHER-2008, Section 3.2, Eq. (3.12)], [REF-BAYDIN-ETAL-2018,
            Section 3.2].

        """
        if not seeds:
            return []
        top = max(seeds)
        adjoints: list[Scalar] = [0.0] * (top + 1)
        for index, seed in seeds.items():
            adjoints[index] = adjoints[index] + seed
        nodes = self.nodes
        for i in range(top, -1, -1):
            adjoint = adjoints[i]
            if adjoint.__class__ is float and adjoint == 0.0:
                continue
            parents, partials = nodes[i]
            for parent, partial in zip(parents, partials):  # noqa: B905
                adjoints[parent] = adjoints[parent] + adjoint * partial
        return adjoints


class ReverseVariable(_TapeOperand):
    """A scalar recorded on a reverse-mode tape.

    Instances are created by the drivers of this module (the inputs) and by
    arithmetic on other instances; they are immutable. ``value`` is the
    numerical value of the node (a float, or a first-order dual while a
    second-derivative driver runs) and ``index`` its position on the tape.

    Raises:
        TypeError: If constructed directly.

    References:
        [EQ-AD-REVERSE-001], [REF-GRIEWANK-WALTHER-2008, Chapter 3],
        [REF-BAYDIN-ETAL-2018, Section 3.2].

    """

    __slots__ = ("index", "tape", "value")

    value: Scalar
    index: int
    tape: _Tape

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model, Section 3.3.1: object.__init__",
        review="locator_checked",
        relation="background",
    )
    def __init__(self) -> None:
        """Refuse direct construction; use the reverse-mode drivers.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        raise TypeError(
            "ReverseVariable instances are created by reverse_gradient and the "
            "other reverse-mode drivers"
        )

    # -- helpers ---------------------------------------------------------------

    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def _tape_of(self, other: ReverseVariable) -> _Tape:
        """Return the shared tape of two variables.

        Raises:
            AutodiffUnsupportedError: If the variables belong to different
                tapes (nested reverse mode).

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

        """
        if other.tape is not self.tape:
            raise AutodiffUnsupportedError(
                "ReverseVariables from different tapes cannot be combined "
                "(nested reverse mode is not supported)"
            )
        return self.tape

    @_equation("EQ-AD-REVERSE-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.2, Eq. (3.12)",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def _unary(self, value: Scalar, partial: Scalar) -> ReverseVariable:
        """Record ``v = phi(self)`` with local derivative ``partial``.

        References:
            [EQ-AD-REVERSE-001], [REF-GRIEWANK-WALTHER-2008, Section 3.2, Eq. (3.12)].

        """
        return self.tape.push(value, (self.index,), (partial,))

    @_equation("EQ-AD-REVERSE-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.2, Eq. (3.12)",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def _admath(self, name: str, arguments: tuple[object, ...]) -> Scalar:
        """Evaluate ``admath.<name>(*arguments)`` on the tape.

        Raises:
            AutodiffUnsupportedError: For a function without a reverse rule.

        References:
            [EQ-AD-REVERSE-001], [REF-GRIEWANK-WALTHER-2008, Section 3.2, Eq. (3.12)].

        """
        if name == "atan2":
            return cast(Scalar, _record_atan2(arguments[0], arguments[1]))
        if name == "hypot":
            return cast(Scalar, _record_hypot(arguments))
        if name == "fsum":
            return cast(Scalar, _record_fsum(arguments))
        rule = _UNARY_RULES.get(name)
        if rule is None:
            raise _unsupported(f"admath.{name} in reverse mode")
        return cast(Scalar, rule(self))

    # -- conversions that would lose the derivative ---------------------------

    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def __float__(self) -> float:
        """Refuse conversion to ``float`` (it would drop the derivative).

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
    def __round__(self, ndigits: int | None = None) -> float:
        """Refuse rounding (piecewise constant, derivative discarded).

        References:
            [REF-GRIEWANK-WALTHER-2008, Section 2.4]. No equation is evaluated.

        """
        raise _unsupported("round()")

    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def __trunc__(self) -> int:
        """Refuse truncation.

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

        """
        raise _unsupported("math.trunc()")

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
    def __floor__(self) -> int:
        """Refuse ``math.floor``.

        References:
            [REF-GRIEWANK-WALTHER-2008, Section 2.4]. No equation is evaluated.

        """
        raise _unsupported("math.floor()")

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
    def __ceil__(self) -> int:
        """Refuse ``math.ceil``.

        References:
            [REF-GRIEWANK-WALTHER-2008, Section 2.4]. No equation is evaluated.

        """
        raise _unsupported("math.ceil()")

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
    def __floordiv__(self, other: object) -> ReverseVariable:
        """Refuse floor division.

        References:
            [REF-GRIEWANK-WALTHER-2008, Section 2.4]. No equation is evaluated.

        """
        raise _unsupported("floor division")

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
    def __rfloordiv__(self, other: object) -> ReverseVariable:
        """Refuse floor division.

        References:
            [REF-GRIEWANK-WALTHER-2008, Section 2.4]. No equation is evaluated.

        """
        raise _unsupported("floor division")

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
    def __mod__(self, other: object) -> ReverseVariable:
        """Refuse the modulo operation.

        References:
            [REF-GRIEWANK-WALTHER-2008, Section 2.4]. No equation is evaluated.

        """
        raise _unsupported("the % operator")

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
    def __rmod__(self, other: object) -> ReverseVariable:
        """Refuse the modulo operation.

        References:
            [REF-GRIEWANK-WALTHER-2008, Section 2.4]. No equation is evaluated.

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
        """Return ``ReverseVariable(value, index=i)``.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return f"ReverseVariable({self.value!r}, index={self.index})"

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
        """Compare innermost values (derivatives are ignored).

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        if not (isinstance(other, ReverseVariable | Dual) or _is_constant(other)):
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
        """Compare innermost values (derivatives are ignored).

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        if not (isinstance(other, ReverseVariable | Dual) or _is_constant(other)):
            return NotImplemented
        return bool(_primal(self) != _primal(other))

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model, Section 3.3.1: object.__lt__",
        review="locator_checked",
        relation="background",
    )
    def __lt__(self, other: float | ReverseVariable) -> bool:  # type: ignore[has-type, unused-ignore]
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
    def __le__(self, other: float | ReverseVariable) -> bool:  # type: ignore[has-type, unused-ignore]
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
    def __gt__(self, other: float | ReverseVariable) -> bool:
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
    def __ge__(self, other: float | ReverseVariable) -> bool:
        """Compare innermost values.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return cast(bool, _primal(self) >= _primal(other))  # type: ignore[operator]

    # -- arithmetic ------------------------------------------------------------

    @_equation("EQ-AD-REVERSE-001")
    def __pos__(self) -> ReverseVariable:
        """Return the variable unchanged.

        References:
            [EQ-AD-REVERSE-001]. No new equation is introduced.

        """
        return self

    @_equation("EQ-AD-REVERSE-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.2",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def __neg__(self) -> ReverseVariable:
        """Record ``-a`` (partial ``-1``).

        References:
            [EQ-AD-REVERSE-001], [REF-GRIEWANK-WALTHER-2008, Section 3.2].

        """
        return self.tape.push(-self.value, (self.index,), _MINUS_ONE)

    @_equation("EQ-AD-REVERSE-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Chapter 14",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived copy saved by hand.",
    )
    def __abs__(self) -> ReverseVariable:
        """Record ``|a|`` (partial ``sign(a)``, 0 at ``a = 0``).

        References:
            [EQ-AD-REVERSE-001], [REF-GRIEWANK-WALTHER-2008, Chapter 14].

        """
        primal = cast(float, _primal(self))
        if primal > 0.0:
            return self
        if primal < 0.0:
            return -self
        if primal == 0.0 and strict_kinks_active():
            raise kink_refusal("abs", primal)
        return self._unary(cast(Scalar, abs(self.value)), 0.0)

    @_equation("EQ-AD-REVERSE-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.2",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def __add__(self, other: float | ReverseVariable) -> ReverseVariable:
        """Record ``a + c`` (partials ``1, 1``).

        References:
            [EQ-AD-REVERSE-001], [REF-GRIEWANK-WALTHER-2008, Section 3.2].

        """
        if isinstance(other, ReverseVariable):
            tape = self._tape_of(other)
            return tape.push(
                self.value + other.value, (self.index, other.index), _ONE_ONE
            )
        if _is_constant(other):
            return self.tape.push(self.value + other, (self.index,), _ONE)
        return cast(ReverseVariable, _foreign(other))

    @_equation("EQ-AD-REVERSE-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.2",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def __radd__(self, other: float) -> ReverseVariable:
        """Record ``c + a`` for a constant ``c``.

        References:
            [EQ-AD-REVERSE-001], [REF-GRIEWANK-WALTHER-2008, Section 3.2].

        """
        if _is_constant(other):
            return self.tape.push(other + self.value, (self.index,), _ONE)
        return cast(ReverseVariable, _foreign(other))

    @_equation("EQ-AD-REVERSE-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.2, Eq. (3.12)",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def __sub__(self, other: float | ReverseVariable) -> ReverseVariable:
        """Record ``a - c`` (partials ``1, -1``).

        References:
            [EQ-AD-REVERSE-001], [REF-GRIEWANK-WALTHER-2008, Section 3.2, Eq. (3.12)].

        """
        if isinstance(other, ReverseVariable):
            tape = self._tape_of(other)
            return tape.push(
                self.value - other.value, (self.index, other.index), _ONE_MINUS_ONE
            )
        if _is_constant(other):
            return self.tape.push(self.value - other, (self.index,), _ONE)
        return cast(ReverseVariable, _foreign(other))

    @_equation("EQ-AD-REVERSE-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.2",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def __rsub__(self, other: float) -> ReverseVariable:
        """Record ``c - a`` for a constant ``c``.

        References:
            [EQ-AD-REVERSE-001], [REF-GRIEWANK-WALTHER-2008, Section 3.2].

        """
        if _is_constant(other):
            return self.tape.push(other - self.value, (self.index,), _MINUS_ONE)
        return cast(ReverseVariable, _foreign(other))

    @_equation("EQ-AD-REVERSE-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.2",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def __mul__(self, other: float | ReverseVariable) -> ReverseVariable:
        """Record ``a c`` (partials ``c, a``).

        References:
            [EQ-AD-REVERSE-001], [REF-GRIEWANK-WALTHER-2008, Section 3.2].

        """
        if isinstance(other, ReverseVariable):
            tape = self._tape_of(other)
            a, c = self.value, other.value
            return tape.push(a * c, (self.index, other.index), (c, a))
        if _is_constant(other):
            return self.tape.push(self.value * other, (self.index,), (other,))
        return cast(ReverseVariable, _foreign(other))

    @_equation("EQ-AD-REVERSE-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.2",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def __rmul__(self, other: float) -> ReverseVariable:
        """Record ``c a`` for a constant ``c``.

        References:
            [EQ-AD-REVERSE-001], [REF-GRIEWANK-WALTHER-2008, Section 3.2].

        """
        if _is_constant(other):
            return self.tape.push(other * self.value, (self.index,), (other,))
        return cast(ReverseVariable, _foreign(other))

    @_equation("EQ-AD-REVERSE-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.2, Eq. (3.12)",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def __truediv__(self, other: float | ReverseVariable) -> ReverseVariable:
        """Record ``q = a / c`` (partials ``1/c, -q/c``).

        References:
            [EQ-AD-REVERSE-001], [REF-GRIEWANK-WALTHER-2008, Section 3.2, Eq. (3.12)].

        """
        if isinstance(other, ReverseVariable):
            tape = self._tape_of(other)
            c = other.value
            quotient = self.value / c
            inverse = 1.0 / c
            return tape.push(
                quotient, (self.index, other.index), (inverse, -quotient * inverse)
            )
        if _is_constant(other):
            return self.tape.push(self.value / other, (self.index,), (1.0 / other,))
        return cast(ReverseVariable, _foreign(other))

    @_equation("EQ-AD-REVERSE-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.2",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def __rtruediv__(self, other: float) -> ReverseVariable:
        """Record ``q = c / a`` for a constant ``c`` (partial ``-q/a``).

        References:
            [EQ-AD-REVERSE-001], [REF-GRIEWANK-WALTHER-2008, Section 3.2].

        """
        if _is_constant(other):
            quotient = other / self.value
            return self._unary(quotient, -quotient / self.value)
        return cast(ReverseVariable, _foreign(other))

    @_equation("EQ-AD-REVERSE-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.2",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def __pow__(self, other: float | ReverseVariable) -> ReverseVariable:
        """Record ``a ** c`` by the power rule (constant ``c``) or ``exp(c log a)``.

        A constant exponent has partial ``c a^(c-1)`` (valid for negative
        ``a`` and integer ``c``; ``c = 0`` gives partial 0). A variable
        exponent has partials ``c a^(c-1)`` and ``a^c log a`` and needs
        ``a > 0``.

        Raises:
            NonDifferentiableError: For ``a = 0`` with ``0 < c < 1`` or
                ``c < 0``, and for a variable exponent with ``a <= 0``.

        References:
            [EQ-AD-REVERSE-001], [REF-GRIEWANK-WALTHER-2008, Section 3.2].

        """
        if isinstance(other, ReverseVariable):
            tape = self._tape_of(other)
            a, c = self.value, other.value
            if not cast(float, _primal(a)) > 0.0:
                raise _not_differentiable("x ** y with a variable exponent", a)
            power = _real_pow(a, c)
            return tape.push(
                power,
                (self.index, other.index),
                (c * _real_pow(a, c - 1.0), power * _log(a)),
            )
        if other.__class__ is float or other.__class__ is int:
            a = self.value
            if a.__class__ is float:
                # Fast path for a float value and a float or int exponent.
                if other == 2:
                    return self.tape.push(a * a, (self.index,), (2.0 * a,))
                if other != 0 and not (a == 0.0 and other < 1):
                    return self.tape.push(
                        math.pow(a, other),
                        (self.index,),
                        (other * math.pow(a, other - 1.0),),
                    )
        if _is_constant(other):
            exponent = other
            if exponent == 0.0:
                return self._unary(_real_pow(self.value, 0.0), 0.0)
            if _primal(self) == 0.0 and exponent < 1.0:
                raise _not_differentiable(f"x ** {exponent!r}", self)
            return self._unary(
                _real_pow(self.value, exponent),
                exponent * _real_pow(self.value, exponent - 1.0),
            )
        return cast(ReverseVariable, _foreign(other))

    @_equation("EQ-AD-REVERSE-001")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.2",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def __rpow__(self, other: float) -> ReverseVariable:
        """Record ``c ** a`` for a constant ``c`` (partial ``c^a log c``).

        ``c = 0`` gives partial 0 (for ``a > 0``, as in forward mode).

        Raises:
            NonDifferentiableError: For a negative base ``c``.

        References:
            [EQ-AD-REVERSE-001], [REF-GRIEWANK-WALTHER-2008, Section 3.2].

        """
        if _is_constant(other):
            base = other
            if base < 0.0:
                raise _not_differentiable("c ** x with a negative base c", self)
            power = _real_pow(base, self.value)
            if base == 0.0:
                return self._unary(power, 0.0)
            return self._unary(power, power * math.log(base))
        return cast(ReverseVariable, _foreign(other))


# ---------------------------------------------------------------------------
# Elementary-function rules (value and local partial on floats or duals)
# ---------------------------------------------------------------------------


@_equation("EQ-AD-REVERSE-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.exp",
    review="locator_checked",
    relation="background",
)
def _rule_exp(x: ReverseVariable) -> ReverseVariable:
    """Record ``exp(x)``; partial ``exp(x)``.

    References:
        [EQ-AD-REVERSE-001], [REF-PYTHON-MATH].

    """
    value = _exp(x.value)
    return x._unary(value, value)


@_equation("EQ-AD-REVERSE-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.expm1",
    review="locator_checked",
    relation="background",
)
def _rule_expm1(x: ReverseVariable) -> ReverseVariable:
    """Record ``exp(x) - 1``; partial ``exp(x)``.

    References:
        [EQ-AD-REVERSE-001], [REF-PYTHON-MATH].

    """
    return x._unary(_expm1(x.value), _exp(x.value))


@_equation("EQ-AD-REVERSE-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.log",
    review="locator_checked",
    relation="background",
)
def _rule_log(x: ReverseVariable) -> ReverseVariable:
    """Record ``log(x)``; partial ``1/x``.

    References:
        [EQ-AD-REVERSE-001], [REF-PYTHON-MATH].

    """
    return x._unary(_log(x.value), 1.0 / x.value)


@_equation("EQ-AD-REVERSE-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.log1p",
    review="locator_checked",
    relation="background",
)
def _rule_log1p(x: ReverseVariable) -> ReverseVariable:
    """Record ``log(1 + x)``; partial ``1/(1 + x)``.

    References:
        [EQ-AD-REVERSE-001], [REF-PYTHON-MATH].

    """
    return x._unary(_log1p(x.value), 1.0 / (1.0 + x.value))


@_equation("EQ-AD-REVERSE-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.log2",
    review="locator_checked",
    relation="background",
)
def _rule_log2(x: ReverseVariable) -> ReverseVariable:
    """Record ``log2(x)``; partial ``1/(x log 2)``.

    References:
        [EQ-AD-REVERSE-001], [REF-PYTHON-MATH].

    """
    return x._unary(_log2(x.value), 1.0 / (x.value * _LOG_TWO))


@_equation("EQ-AD-REVERSE-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.log10",
    review="locator_checked",
    relation="background",
)
def _rule_log10(x: ReverseVariable) -> ReverseVariable:
    """Record ``log10(x)``; partial ``1/(x log 10)``.

    References:
        [EQ-AD-REVERSE-001], [REF-PYTHON-MATH].

    """
    return x._unary(_log10(x.value), 1.0 / (x.value * _LOG_TEN))


@_equation("EQ-AD-REVERSE-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.sqrt",
    review="locator_checked",
    relation="background",
)
def _rule_sqrt(x: ReverseVariable) -> ReverseVariable:
    """Record ``sqrt(x)``; partial ``1/(2 sqrt(x))``.

    Raises:
        NonDifferentiableError: At ``x = 0``.

    References:
        [EQ-AD-REVERSE-001], [REF-PYTHON-MATH].

    """
    root = _sqrt(x.value)
    if _primal(root) == 0.0:
        raise _not_differentiable("sqrt", x)
    return x._unary(root, 0.5 / root)


@_equation("EQ-AD-REVERSE-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.sin",
    review="locator_checked",
    relation="background",
)
def _rule_sin(x: ReverseVariable) -> ReverseVariable:
    """Record ``sin(x)``; partial ``cos(x)``.

    References:
        [EQ-AD-REVERSE-001], [REF-PYTHON-MATH].

    """
    return x._unary(_sin(x.value), _cos(x.value))


@_equation("EQ-AD-REVERSE-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.cos",
    review="locator_checked",
    relation="background",
)
def _rule_cos(x: ReverseVariable) -> ReverseVariable:
    """Record ``cos(x)``; partial ``-sin(x)``.

    References:
        [EQ-AD-REVERSE-001], [REF-PYTHON-MATH].

    """
    return x._unary(_cos(x.value), -_sin(x.value))


@_equation("EQ-AD-REVERSE-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.tan",
    review="locator_checked",
    relation="background",
)
def _rule_tan(x: ReverseVariable) -> ReverseVariable:
    """Record ``tan(x)``; partial ``1 + tan(x)^2``.

    References:
        [EQ-AD-REVERSE-001], [REF-PYTHON-MATH].

    """
    value = _tan(x.value)
    return x._unary(value, 1.0 + value * value)


@_equation("EQ-AD-REVERSE-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.asin",
    review="locator_checked",
    relation="background",
)
def _rule_asin(x: ReverseVariable) -> ReverseVariable:
    """Record ``asin(x)``; partial ``1/sqrt(1 - x^2)``.

    Raises:
        NonDifferentiableError: At ``x = +-1``.

    References:
        [EQ-AD-REVERSE-001], [REF-PYTHON-MATH].

    """
    value = _asin(x.value)
    if abs(cast(float, _primal(x))) == 1.0:
        raise _not_differentiable("asin", x)
    return x._unary(value, 1.0 / _sqrt(1.0 - x.value * x.value))


@_equation("EQ-AD-REVERSE-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.acos",
    review="locator_checked",
    relation="background",
)
def _rule_acos(x: ReverseVariable) -> ReverseVariable:
    """Record ``acos(x)``; partial ``-1/sqrt(1 - x^2)``.

    Raises:
        NonDifferentiableError: At ``x = +-1``.

    References:
        [EQ-AD-REVERSE-001], [REF-PYTHON-MATH].

    """
    value = _acos(x.value)
    if abs(cast(float, _primal(x))) == 1.0:
        raise _not_differentiable("acos", x)
    return x._unary(value, -1.0 / _sqrt(1.0 - x.value * x.value))


@_equation("EQ-AD-REVERSE-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.atan",
    review="locator_checked",
    relation="background",
)
def _rule_atan(x: ReverseVariable) -> ReverseVariable:
    """Record ``atan(x)``; partial ``1/(1 + x^2)``.

    References:
        [EQ-AD-REVERSE-001], [REF-PYTHON-MATH].

    """
    return x._unary(_atan(x.value), 1.0 / (1.0 + x.value * x.value))


@_equation("EQ-AD-REVERSE-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.sinh",
    review="locator_checked",
    relation="background",
)
def _rule_sinh(x: ReverseVariable) -> ReverseVariable:
    """Record ``sinh(x)``; partial ``cosh(x)``.

    References:
        [EQ-AD-REVERSE-001], [REF-PYTHON-MATH].

    """
    return x._unary(_sinh(x.value), _cosh(x.value))


@_equation("EQ-AD-REVERSE-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.cosh",
    review="locator_checked",
    relation="background",
)
def _rule_cosh(x: ReverseVariable) -> ReverseVariable:
    """Record ``cosh(x)``; partial ``sinh(x)``.

    References:
        [EQ-AD-REVERSE-001], [REF-PYTHON-MATH].

    """
    return x._unary(_cosh(x.value), _sinh(x.value))


@_equation("EQ-AD-REVERSE-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.tanh",
    review="locator_checked",
    relation="background",
)
def _rule_tanh(x: ReverseVariable) -> ReverseVariable:
    """Record ``tanh(x)``; partial ``sech(x)^2``.

    References:
        [EQ-AD-REVERSE-001], [REF-PYTHON-MATH].

    """
    value = _tanh(x.value)
    return x._unary(value, _sech_squared(x.value))


@_equation("EQ-AD-REVERSE-001")
@_source("REF-NIST-DLMF", where="Section 7.10", relation="background")
def _rule_erf(x: ReverseVariable) -> ReverseVariable:
    """Record ``erf(x)``; partial ``2 exp(-x^2) / sqrt(pi)``.

    References:
        [EQ-AD-REVERSE-001], [REF-NIST-DLMF, Section 7.10].

    """
    a = x.value
    return x._unary(_erf(a), _TWO_OVER_SQRT_PI * _exp(-a * a))


@_equation("EQ-AD-REVERSE-001")
@_source("REF-NIST-DLMF", where="Section 7.10", relation="background")
def _rule_erfc(x: ReverseVariable) -> ReverseVariable:
    """Record ``erfc(x)``; partial ``-2 exp(-x^2) / sqrt(pi)``.

    References:
        [EQ-AD-REVERSE-001], [REF-NIST-DLMF, Section 7.10].

    """
    a = x.value
    return x._unary(_erfc(a), -_TWO_OVER_SQRT_PI * _exp(-a * a))


@_equation("EQ-AD-REVERSE-001")
@_equation("EQ-NUM-DIGAMMA-001")
@_source(
    "REF-NIST-DLMF-GAMMA",
    where="DLMF 5.2.2",
    review="equation_read",
    relation="background",
    note="Derivative of log gamma on the positive real axis.",
)
def _rule_lgamma(x: ReverseVariable) -> ReverseVariable:
    """Record ``log |Gamma(x)|``; partial ``digamma(x)`` (needs ``x > 0``).

    References:
        [EQ-AD-REVERSE-001], [EQ-NUM-DIGAMMA-001],
        [REF-NIST-DLMF-GAMMA, DLMF 5.2.2].

    """
    return x._unary(_lgamma(x.value), _digamma(x.value))


@_equation("EQ-AD-REVERSE-001")
@_equation("EQ-NUM-DIGAMMA-001")
@_source(
    "REF-NIST-DLMF-GAMMA",
    where="DLMF 5.2.2 and Section 5.15",
    review="equation_read",
    relation="background",
    note="Digamma and its trigamma derivative.",
)
def _rule_digamma(x: ReverseVariable) -> ReverseVariable:
    """Record ``psi(x)``; partial ``trigamma(x)`` (needs ``x > 0``).

    The forward-over-reverse Hessian of ``digamma`` would need a dual
    ``trigamma`` and raises :class:`AutodiffUnsupportedError`.

    References:
        [EQ-AD-REVERSE-001], [EQ-NUM-DIGAMMA-001],
        [REF-NIST-DLMF-GAMMA, Section 5.15].

    """
    return x._unary(_digamma(x.value), _trigamma(x.value))


@_equation("EQ-NUM-DIGAMMA-001")
@_source(
    "REF-NIST-DLMF-GAMMA",
    where="DLMF Section 5.15",
    review="equation_read",
    relation="background",
    note="Trigamma and its derivatives.",
)
def _rule_trigamma(x: ReverseVariable) -> ReverseVariable:
    """Refuse ``trigamma`` of a variable (its derivative is not available).

    Raises:
        AutodiffUnsupportedError: Always.

    References:
        [EQ-NUM-DIGAMMA-001], [REF-NIST-DLMF-GAMMA, Section 5.15].

    """
    raise AutodiffUnsupportedError(
        "trigamma of a ReverseVariable (its derivative psi'' is not implemented)"
    )


_UNARY_RULES: dict[str, Callable[[ReverseVariable], ReverseVariable]] = {
    "exp": _rule_exp,
    "expm1": _rule_expm1,
    "log": _rule_log,
    "log1p": _rule_log1p,
    "log2": _rule_log2,
    "log10": _rule_log10,
    "sqrt": _rule_sqrt,
    "sin": _rule_sin,
    "cos": _rule_cos,
    "tan": _rule_tan,
    "asin": _rule_asin,
    "acos": _rule_acos,
    "atan": _rule_atan,
    "sinh": _rule_sinh,
    "cosh": _rule_cosh,
    "tanh": _rule_tanh,
    "erf": _rule_erf,
    "erfc": _rule_erfc,
    "lgamma": _rule_lgamma,
    "digamma": _rule_digamma,
    "trigamma": _rule_trigamma,
}


@_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
def _split_operands(
    arguments: Sequence[object],
) -> tuple[_Tape, list[Scalar], list[tuple[int, int]]]:
    """Return the tape, the values, and ``(position, tape index)`` of variables.

    Raises:
        AutodiffUnsupportedError: For variables of different tapes or a dual.
        TypeError: For a non-numeric argument.

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

    """
    tape: _Tape | None = None
    values: list[Scalar] = []
    variables: list[tuple[int, int]] = []
    for position, argument in enumerate(arguments):
        if isinstance(argument, ReverseVariable):
            if tape is None:
                tape = argument.tape
            elif argument.tape is not tape:
                raise AutodiffUnsupportedError(
                    "ReverseVariables from different tapes cannot be combined"
                )
            values.append(argument.value)
            variables.append((position, argument.index))
        elif isinstance(argument, Dual):
            _foreign(argument)
        elif _is_constant(argument):
            values.append(float(cast(float, argument)))
        else:
            raise TypeError(
                f"admath arguments must be numbers, got {type(argument).__name__}"
            )
    assert tape is not None
    return tape, values, variables


@_equation("EQ-AD-REVERSE-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.atan2",
    review="locator_checked",
    relation="background",
)
def _record_atan2(y: object, x: object) -> ReverseVariable:
    """Record ``atan2(y, x)``; partials ``x/r^2`` and ``-y/r^2``.

    Raises:
        NonDifferentiableError: At the origin.

    References:
        [EQ-AD-REVERSE-001], [REF-PYTHON-MATH].

    """
    tape, (y_value, x_value), variables = _split_operands((y, x))
    radius = _hypot(x_value, y_value)
    if _primal(radius) == 0.0:
        raise _not_differentiable("atan2", radius)
    slopes = _atan2_slopes(y_value, x_value)
    parents = tuple(index for _, index in variables)
    partials = tuple(slopes[position] for position, _ in variables)
    return tape.push(_atan2(y_value, x_value), parents, partials)


@_equation("EQ-AD-REVERSE-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.hypot",
    review="locator_checked",
    relation="background",
)
def _record_hypot(coordinates: Sequence[object]) -> ReverseVariable:
    """Record the Euclidean norm; partials ``x_i / hypot`` (0 at the origin).

    References:
        [EQ-AD-REVERSE-001], [REF-PYTHON-MATH].

    """
    tape, values, variables = _split_operands(coordinates)
    value = _hypot(*values)
    parents = tuple(index for _, index in variables)
    if _primal(value) == 0.0:
        if strict_kinks_active():
            raise kink_refusal("hypot", _primal(value))
        zero: tuple[Scalar, ...] = tuple(0.0 for _ in variables)
        return tape.push(value, parents, zero)
    partials = tuple(values[position] / value for position, _ in variables)
    return tape.push(value, parents, partials)


@_equation("EQ-AD-REVERSE-001")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.fsum",
    review="locator_checked",
    relation="background",
)
def _record_fsum(items: Sequence[object]) -> ReverseVariable:
    """Record an accurately rounded sum as one node with unit partials.

    References:
        [EQ-AD-REVERSE-001], [REF-PYTHON-MATH].

    """
    tape, values, variables = _split_operands(items)
    parents = tuple(index for _, index in variables)
    return tape.push(_fsum(values), parents, tuple(1.0 for _ in variables))


# ---------------------------------------------------------------------------
# Drivers
# ---------------------------------------------------------------------------

ScalarFunction = Callable[[tuple[ReverseVariable, ...]], object]
VectorFunction = Callable[[tuple[ReverseVariable, ...]], Sequence[object]]


@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.2, Eq. (3.5)",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived copy saved by hand. Earlier locator: Chapter 3.",
)
def _record(
    function: Callable[[tuple[ReverseVariable, ...]], object],
    values: Sequence[Scalar],
) -> tuple[_Tape, object]:
    """Create a tape with one input per value and run ``function`` on it.

    References:
        [REF-GRIEWANK-WALTHER-2008, Section 3.2, Eq. (3.5)]. No equation is evaluated.

    """
    tape = _Tape()
    inputs = tuple(tape.push(value, (), ()) for value in values)
    return tape, function(inputs)


@_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
def _output(output: object, tape: _Tape) -> tuple[Scalar, int | None]:
    """Return the value of a recorded output and its tape index.

    A plain real output (the function does not depend on its inputs) has
    index ``None``.

    Raises:
        TypeError: For an output that is neither real nor a variable of
            ``tape`` (for example a dual).

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No equation is evaluated.

    """
    if isinstance(output, ReverseVariable):
        if output.tape is not tape:
            raise TypeError("function returned a ReverseVariable of another tape")
        return output.value, output.index
    if _is_constant(output) and not isinstance(output, bool):
        return float(cast(float, output)), None
    raise TypeError(
        "function must return a real number or a ReverseVariable, got "
        f"{type(output).__name__}"
    )


@_equation("EQ-AD-REVERSE-001")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.2, Eq. (3.3)",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived copy saved by hand. Earlier locator: Chapter 3.",
)
def _record_scalar(
    function: ScalarFunction, point: tuple[float, ...]
) -> tuple[float, _Tape, int | None]:
    """Record a scalar function at a float point.

    Returns:
        ``(f(x), tape, output index)``.

    References:
        [EQ-AD-REVERSE-001], [REF-GRIEWANK-WALTHER-2008, Section 3.2, Eq. (3.3)].

    """
    tape, output = _record(function, point)
    value, index = _output(output, tape)
    return cast(float, value), tape, index


@_equation("EQ-AD-REVERSE-001")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.2, Eq. (3.3)",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived copy saved by hand. Earlier locator: Chapter 3.",
)
def _input_adjoints(
    tape: _Tape, index: int | None, size: int, value: object
) -> tuple[float, ...]:
    """Return the input adjoints of a scalar output with a value.

    They are zero for a constant, and NaN if the value is infinite or missing.

    References:
        [EQ-AD-REVERSE-001], [REF-GRIEWANK-WALTHER-2008, Section 3.2, Eq. (3.3)].

    """
    if index is None or isinstance(value, float) and not math.isfinite(value):
        return _row_at(value, (0.0,) * size)
    adjoints = tape.sweep({index: 1.0})
    return tuple(
        float(cast(float, adjoints[i])) if i < len(adjoints) else 0.0
        for i in range(size)
    )


@_equation("EQ-AD-REVERSE-001")
@_source("REF-BAYDIN-ETAL-2018", where="Section 3.2", relation="background")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.2, Eqs. (3.3), (3.12), pp. 38-41",
    review="equation_read",
    relation="background",
    note=(
        "Gives primal evaluation followed by reverse propagation of the scalar "
        "output gradient."
    ),
)
@_scientific_method(
    "uncertis.reverse_value_and_gradient", operation="numerics.autodiff.exact_partials"
)
def reverse_value_and_gradient(
    function: ScalarFunction, x: Sequence[float]
) -> tuple[float, tuple[float, ...]]:
    """Return ``f(x)`` and ``grad f(x)`` from one recording and one sweep.

    ``f`` is called once with :class:`ReverseVariable` inputs; the backward
    sweep from ``ybar = 1`` returns every partial derivative, exact up to
    rounding, at a cost independent of ``d``.

    Args:
        function: Scalar function of a tuple of numbers written with
            arithmetic operators and :class:`~uncertis.numerics.admath`.
        x: Finite evaluation point.

    Returns:
        ``(f(x), grad f(x))``. A real (non-variable) result means ``f`` does
        not depend on ``x``; its gradient is zero.

    Raises:
        AutodiffUnsupportedError: If ``f`` converts a variable to ``float``
            (for example through ``math.exp``).
        NonDifferentiableError: At a point with an unbounded derivative.
        TypeError: If ``f`` returns something other than a number or a
            variable of its tape.

    Equation:
        [EQ-AD-REVERSE-001].

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3], [REF-BAYDIN-ETAL-2018,
        Section 3.2].

    """
    point = _point(x)
    value, tape, index = _record_scalar(function, point)
    return value, _input_adjoints(tape, index, len(point), value)


@_equation("EQ-AD-REVERSE-001")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.2, Eqs. (3.3), (3.12), pp. 38-41",
    review="equation_read",
    relation="background",
    note=(
        "Gives scalar-output reverse gradient propagation using a unit output "
        "seed."
    ),
)
@_scientific_method(
    "uncertis.reverse_gradient", operation="numerics.autodiff.exact_partials"
)
def reverse_gradient(function: ScalarFunction, x: Sequence[float]) -> tuple[float, ...]:
    """Return the exact gradient of a scalar function by reverse mode.

    Args:
        function: Scalar function written with operators and
            :class:`~uncertis.numerics.admath`.
        x: Finite evaluation point.

    Returns:
        ``grad f(x)``.

    Raises:
        AutodiffUnsupportedError: If ``f`` does not support reverse-mode
            variables.
        NonDifferentiableError: At a point with an unbounded derivative.

    Equation:
        [EQ-AD-REVERSE-001].

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """
    return reverse_value_and_gradient(function, x)[1]


@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.2, Eq. (3.5)",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived copy saved by hand. Earlier locator: Chapter 3.",
)
def _vector_outputs(
    function: VectorFunction, point: tuple[float, ...]
) -> tuple[_Tape, list[tuple[Scalar, int | None]]]:
    """Record a vector function and return its output values and indices.

    Raises:
        TypeError: If the function does not return a sequence.

    References:
        [REF-GRIEWANK-WALTHER-2008, Section 3.2, Eq. (3.5)]. No equation is evaluated.

    """
    tape, outputs = _record(function, point)
    if isinstance(outputs, str | bytes) or not isinstance(outputs, Sequence):
        raise TypeError("function must return a sequence")
    return tape, [_output(item, tape) for item in outputs]


@_equation("EQ-AD-REVERSE-001")
@_source("REF-BAYDIN-ETAL-2018", where="Section 3.2", relation="background")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.2, Eqs. (3.3), (3.12), pp. 38-41",
    review="equation_read",
    relation="background",
    note=(
        "Gives the reverse product of a fixed output weight vector with the "
        "Jacobian."
    ),
)
@_scientific_method(
    "uncertis.vector_jacobian_product", operation="numerics.autodiff.derivative_product"
)
def vector_jacobian_product(
    function: VectorFunction, x: Sequence[float], cotangent: Sequence[float]
) -> tuple[float, ...]:
    """Return ``w' J(x)`` of a vector function from one sweep.

    The adjoint of output ``k`` is seeded with ``w_k``; one backward sweep
    returns ``sum_k w_k grad f_k(x)`` without forming ``J``.

    Args:
        function: Function returning a sequence of numbers or variables.
        x: Finite evaluation point of dimension ``d``.
        cotangent: Weights ``w``, one per output.

    Returns:
        The product ``w' J`` (length ``d``).

    Raises:
        ValueError: If ``cotangent`` does not match the number of outputs or
            is not finite.
        AutodiffUnsupportedError: If ``f`` does not support reverse-mode
            variables.

    Equation:
        [EQ-AD-REVERSE-001].

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3], [REF-BAYDIN-ETAL-2018,
        Section 3.2].

    """
    point = _point(x)
    if isinstance(cotangent, str | bytes) or not isinstance(cotangent, Sequence):
        raise TypeError("cotangent must be a sequence of real numbers")
    weights = tuple(
        require_finite_real(w, name=f"cotangent[{i}]") for i, w in enumerate(cotangent)
    )
    tape, outputs = _vector_outputs(function, point)
    if len(weights) != len(outputs):
        raise ValueError(
            f"cotangent has length {len(weights)}, function returned "
            f"{len(outputs)} outputs"
        )
    seeds: dict[int, Scalar] = {}
    for (value, index), weight in zip(outputs, weights, strict=True):
        if weight and not math.isfinite(cast(float, _primal(value))):
            return (math.nan,) * len(point)
        if index is not None:
            seeds[index] = seeds.get(index, 0.0) + weight
    adjoints = tape.sweep(seeds)
    return tuple(
        float(cast(float, adjoints[i])) if i < len(adjoints) else 0.0
        for i in range(len(point))
    )


@_equation("EQ-AD-REVERSE-001")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.2, Eqs. (3.3), (3.12), pp. 38-43",
    review="equation_read",
    relation="background",
    note=(
        "Gives seeded reverse products. Coordinate output seeds recover the "
        "corresponding Jacobian rows."
    ),
)
@_scientific_method(
    "uncertis.reverse_jacobian", operation="numerics.autodiff.vector_partials"
)
def reverse_jacobian(
    function: VectorFunction, x: Sequence[float]
) -> tuple[tuple[float, ...], ...]:
    """Return the Jacobian ``J_ij = d f_i / d x_j`` from one recording.

    The function is evaluated once; each row is one backward sweep seeded at
    one output (``m`` sweeps for ``m`` outputs).

    Args:
        function: Function returning a sequence of numbers or variables.
        x: Finite evaluation point.

    Returns:
        ``m x d`` Jacobian as a tuple of rows.

    Raises:
        AutodiffUnsupportedError: If ``f`` does not support reverse-mode
            variables.
        TypeError: If the output is not a sequence.

    Equation:
        [EQ-AD-REVERSE-001].

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """
    point = _point(x)
    tape, outputs = _vector_outputs(function, point)
    return tuple(_input_adjoints(tape, i, len(point), v) for v, i in outputs)


@_equation("EQ-AD-FOR-001")
@_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 5", relation="background")
def _second_order(
    function: ScalarFunction, inputs: Sequence[Dual], size: int
) -> tuple[Scalar, list[Scalar]]:
    """Record on dual values and return the output value and input adjoints.

    References:
        [EQ-AD-FOR-001], [REF-GRIEWANK-WALTHER-2008, Chapter 5].

    """
    tape, output = _record(function, inputs)
    value, index = _output(output, tape)
    if index is None or not math.isfinite(cast(float, _primal(value))):
        return value, list(_row_at(_primal(value), (0.0,) * size))
    adjoints = tape.sweep({index: 1.0})
    adjoints.extend([0.0] * max(0, size - len(adjoints)))
    return value, adjoints[:size]


@_equation("EQ-AD-FOR-001")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 5.3, Table 5.6 and Eq. (5.12)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives combined tangent and adjoint propagation for second derivatives. "
        "Packaging a full Hessian with primal and gradient is local."
    ),
)
@_source("REF-PEARLMUTTER-1994", where=None, relation="background")
def reverse_value_gradient_and_hessian(
    function: ScalarFunction, x: Sequence[float]
) -> tuple[float, tuple[float, ...], tuple[tuple[float, ...], ...]]:
    """Return ``f(x)``, its gradient and its Hessian by forward over reverse.

    The tape is recorded on the first-order seeds ``x_i + e_i eps`` and swept
    once; the adjoint of input ``i`` is the dual
    ``d f / d x_i + sum_j H_ij eps_j``, so its tangent is row ``i`` of the
    Hessian. The result is symmetrized, ``(H + H')/2``, which only removes
    rounding asymmetry. The cost is about ``d`` times one gradient.

    Args:
        function: Scalar function written with operators and
            :class:`~uncertis.numerics.admath` (twice differentiable at ``x``).
        x: Finite evaluation point.

    Returns:
        ``(f(x), grad f(x), Hessian)``.

    Raises:
        AutodiffUnsupportedError: If ``f`` does not support reverse-mode
            variables or needs a derivative that is not available (the
            Hessian of ``digamma``).
        NonDifferentiableError: At a point with an unbounded derivative.

    Equation:
        [EQ-AD-FOR-001].

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 5], [REF-PEARLMUTTER-1994].

    """
    point = _point(x)
    size = len(point)
    inputs = _seeds(point)
    with _differentiation(inputs[0].order):
        value, adjoints = _second_order(function, inputs, size)
    zero_row = (0.0,) * size
    rows: list[tuple[float, ...]] = []
    grad: list[float] = []
    for adjoint in adjoints:
        if isinstance(adjoint, Dual):
            grad.append(cast(float, adjoint.value))
            rows.append(cast(tuple[float, ...], adjoint.tangent))
        else:
            grad.append(float(adjoint))
            rows.append(_row_at(grad[-1], zero_row))
    hessian_matrix = tuple(
        tuple(0.5 * (rows[i][j] + rows[j][i]) for j in range(size))
        for i in range(size)
    )
    return cast(float, _primal(value)), tuple(grad), hessian_matrix


@_equation("EQ-AD-FOR-001")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 5.3, Table 5.6 and Eq. (5.12)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives second-order adjoint-vector evaluations; applying them to "
        "coordinate directions yields Hessian columns."
    ),
)
@_scientific_method(
    "uncertis.reverse_hessian", operation="numerics.autodiff.exact_second_partials"
)
def reverse_hessian(
    function: ScalarFunction, x: Sequence[float]
) -> tuple[tuple[float, ...], ...]:
    """Return the exact Hessian of a scalar function (forward over reverse).

    Args:
        function: Scalar function written with operators and
            :class:`~uncertis.numerics.admath`.
        x: Finite evaluation point.

    Returns:
        Symmetric ``d x d`` Hessian.

    Raises:
        AutodiffUnsupportedError: If ``f`` does not support reverse-mode
            variables.

    Equation:
        [EQ-AD-FOR-001].

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 5].

    """
    return reverse_value_gradient_and_hessian(function, x)[2]


@_equation("EQ-AD-FOR-001")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 5.3, Table 5.6 and Eq. (5.12)",
    review="equation_read",
    relation="background",
    note=(
        "Gives a second-order adjoint evaluation as forward differentiation of "
        "reverse propagation."
    ),
)
@_source("REF-PEARLMUTTER-1994", where=None, relation="background")
@_scientific_method(
    "uncertis.hessian_vector_product", operation="numerics.autodiff.derivative_product"
)
def hessian_vector_product(
    function: ScalarFunction, x: Sequence[float], direction: Sequence[float]
) -> tuple[float, ...]:
    """Return ``H(x) v`` from one forward-over-reverse sweep.

    The inputs carry the single tangent ``x_i + v_i eps``; the tangents of
    the input adjoints are ``(H v)_i``. The cost is a small multiple of one
    gradient, independent of ``d``, and ``H`` is never formed.

    Args:
        function: Scalar function written with operators and
            :class:`~uncertis.numerics.admath`.
        x: Finite evaluation point.
        direction: Vector ``v`` of the same length as ``x``.

    Returns:
        The product ``H v``.

    Raises:
        ValueError: If ``direction`` has the wrong length or is not finite.
        AutodiffUnsupportedError: If ``f`` does not support reverse-mode
            variables.

    Equation:
        [EQ-AD-FOR-001].

    References:
        [REF-PEARLMUTTER-1994], [REF-GRIEWANK-WALTHER-2008, Chapter 5].

    """
    point = _point(x)
    vector = _point(direction, "direction")
    if len(vector) != len(point):
        raise ValueError("direction must have the same length as x")
    inputs = _directional_seeds(point, [(v,) for v in vector])
    with _differentiation(inputs[0].order):
        _, adjoints = _second_order(function, inputs, len(point))
    return tuple(
        cast(float, adjoint.tangent[0]) if isinstance(adjoint, Dual) else 0.0 * adjoint
        for adjoint in adjoints
    )
